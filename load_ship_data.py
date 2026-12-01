"""Match ship recordings to AIS, update source TOMLs, and write overview reports."""

from __future__ import annotations

import argparse
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import soundfile as sf
import tomli

from data_processing import read_ais


DEVICE_DATE_PATTERN = re.compile(r"(?P<device_id>\d+)\.(?P<date>\d{6})")


@dataclass
class ShipRecording:
    """One ship recording, its complete TOML metadata, and WAV header data."""

    device_id: str
    recording_date: date
    ship_dir: Path
    wav_path: Path
    toml_path: Path
    metadata: dict[str, Any]
    sample_rate: int
    channels: int
    frames: int

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate

    def read_audio(
        self, start_frame: int = 0, stop_frame: int | None = None
    ) -> tuple[np.ndarray, int]:
        """Read float32 samples as (frames, channels); stop_frame is exclusive."""
        end = self.frames if stop_frame is None else stop_frame
        if not 0 <= start_frame <= end <= self.frames:
            raise ValueError(
                f"Invalid frame range [{start_frame}, {end}) for {self.frames} frames."
            )
        return sf.read(
            str(self.wav_path),
            start=start_frame,
            stop=end,
            dtype="float32",
            always_2d=True,
        )


@dataclass
class LoadedInputs:
    """Input data retained for subsequent processing without matching vessels yet."""

    ais_files: list[Path]
    ais_data: pd.DataFrame
    ship_recordings: list[ShipRecording]
    wav_files: list[Path] | None = None


def _require_directory(folder: str | Path) -> Path:
    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {path}")
    return path


def load_ais_folder(
    ais_folder: str | Path, *, progress: Callable[[str], None] | None = None,
) -> tuple[list[Path], pd.DataFrame]:
    """Read CSVs directly inside the AIS folder, preserving every input row."""
    folder = _require_directory(ais_folder)
    csv_paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    )
    if not csv_paths:
        raise FileNotFoundError(f"No AIS CSV files found in: {folder}")

    frames = []
    if progress:
        progress(f"[1/3 AIS] Found {len(csv_paths)} CSV files in {folder}")
    for number, csv_path in enumerate(csv_paths, start=1):
        if progress:
            progress(f"[1/3 AIS] Reading {number}/{len(csv_paths)}: {csv_path.name}")
        try:
            frame = read_ais(str(csv_path))
            required_columns = {"mmsi", "dt_pos_utc", "latitude", "longitude"}
            missing = required_columns - set(frame.columns)
            if missing:
                raise ValueError(f"Missing AIS columns: {', '.join(sorted(missing))}")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            raise ValueError(f"Failed to read AIS CSV {csv_path}: {exc}") from exc
        frame["source_csv"] = str(csv_path)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    if progress:
        progress(f"[1/3 AIS] Complete: {len(csv_paths)} files, {len(combined):,} rows")
    return csv_paths, combined


def _load_ship_recording(
    toml_path: Path, device_id: str, recording_date: date
) -> ShipRecording:
    try:
        # utf-8-sig also accepts metadata saved with a UTF-8 BOM on Windows.
        metadata = tomli.loads(toml_path.read_text(encoding="utf-8-sig"))
        source_info = metadata.get("source_info", {})
        wav_name = source_info.get("cut_source_name", toml_path.with_suffix(".wav").name)
        if (
            not isinstance(wav_name, str)
            or Path(wav_name).name != wav_name
            or Path(wav_name).suffix.lower() != ".wav"
        ):
            raise ValueError("source_info.cut_source_name must be a WAV filename")
        wav_path = toml_path.parent / wav_name
        if not wav_path.is_file():
            fallback = toml_path.with_suffix(".wav")
            if not fallback.is_file():
                files = [path for path in toml_path.parent.iterdir() if path.is_file()]
                wav_files = [path for path in files if path.suffix.lower() == ".wav"]
                toml_files = [path for path in files if path.suffix.lower() == ".toml"]
                if len(wav_files) == 1 and len(toml_files) == 1:
                    fallback = wav_files[0]
            if fallback.is_file():
                warnings.warn(
                    f"WAV filename mismatch in {toml_path}: {wav_name!r} does not exist; "
                    f"using {fallback.name!r}.",
                    stacklevel=2,
                )
                wav_path = fallback
        if not wav_path.is_file():
            raise FileNotFoundError(f"Paired WAV file does not exist: {wav_path}")
        info = sf.info(str(wav_path))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Failed to load ship metadata/WAV {toml_path}: {exc}") from exc
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"Failed to load ship metadata/WAV {toml_path}: {exc}") from exc

    return ShipRecording(
        device_id=device_id,
        recording_date=recording_date,
        ship_dir=toml_path.parent,
        wav_path=wav_path,
        toml_path=toml_path,
        metadata=metadata,
        sample_rate=info.samplerate,
        channels=info.channels,
        frames=info.frames,
    )


def load_ship_recordings(
    ship_wav_folder: str | Path, *, skip_errors: bool = False,
    progress: Callable[[str], None] | None = None,
) -> list[ShipRecording]:
    """Load WAV/TOML pairs, warning and skipping missing files by default."""
    folder = _require_directory(ship_wav_folder)
    recordings = []
    if progress:
        progress(f"[2/3 WAV/TOML] Scanning device/date folders in {folder}")
    device_dirs = sorted(
        path for path in folder.iterdir()
        if path.is_dir() and DEVICE_DATE_PATTERN.fullmatch(path.name)
    )
    for date_number, device_dir in enumerate(device_dirs, start=1):
        match = DEVICE_DATE_PATTERN.fullmatch(device_dir.name)
        if match is None:
            continue
        try:
            recording_date = datetime.strptime(match["date"], "%y%m%d").date()
        except ValueError as exc:
            raise ValueError(f"Invalid recording date in directory: {device_dir}") from exc

        ship_dirs = sorted(
            path for path in device_dir.iterdir()
            if path.is_dir() and path.name.startswith("ship_")
        )
        if progress:
            progress(f"[2/3 WAV/TOML] Date {date_number}/{len(device_dirs)}: {device_dir.name} ({len(ship_dirs)} ship folders)")
        for ship_number, ship_dir in enumerate(ship_dirs, start=1):
            if progress:
                progress(f"[2/3 WAV/TOML] Reading {ship_number}/{len(ship_dirs)}: {device_dir.name}/{ship_dir.name}")
            toml_paths = sorted(
                path for path in ship_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".toml"
            )
            if not toml_paths:
                message = f"No metadata TOML found in ship directory: {ship_dir}"
                warnings.warn(f"Skipping ship directory: {message}", stacklevel=2)
                continue
            if not any(path.is_file() and path.suffix.lower() == ".wav" for path in ship_dir.iterdir()):
                warnings.warn(f"Skipping ship directory: No WAV files found in: {ship_dir}", stacklevel=2)
                continue
            for toml_path in toml_paths:
                if progress:
                    progress(f"[2/3 WAV/TOML] Metadata: {toml_path.name}")
                try:
                    recording = _load_ship_recording(
                        toml_path, match["device_id"], recording_date
                    )
                except FileNotFoundError as exc:
                    warnings.warn(f"Skipping ship recording: {exc}", stacklevel=2)
                    continue
                except (OSError, ValueError) as exc:
                    if not skip_errors:
                        raise
                    warnings.warn(f"Skipping ship recording: {exc}", stacklevel=2)
                    continue
                recordings.append(recording)

    if not recordings:
        warnings.warn(
            f"No ship WAV/TOML pairs found under <device ID>.<YYMMDD>/ship_* in: {folder}",
            stacklevel=2,
        )
    if progress:
        progress(f"[2/3 WAV/TOML] Complete: {len(recordings)} recordings loaded")
    return recordings


def find_ship_wav_files(ship_wav_folder: str | Path) -> list[Path]:
    """Find WAVs in dated ship folders, including those with no readable TOML."""
    folder = _require_directory(ship_wav_folder)
    paths = set()
    for device_dir in folder.iterdir():
        if not device_dir.is_dir() or not DEVICE_DATE_PATTERN.fullmatch(device_dir.name):
            continue
        for ship_dir in device_dir.iterdir():
            if not ship_dir.is_dir() or not ship_dir.name.startswith("ship_"):
                continue
            paths.update(
                path.resolve() for path in ship_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".wav"
            )
    return sorted(paths)


def load_inputs(
    ais_folder: str | Path, ship_wav_folder: str | Path, *, skip_errors: bool = False,
    progress: Callable[[str], None] | None = None,
) -> LoadedInputs:
    """Load both input folders; waveforms can then be read per recording."""
    ais_folder = _require_directory(ais_folder)
    ship_wav_folder = _require_directory(ship_wav_folder)
    ais_files, ais_data = load_ais_folder(ais_folder, progress=progress)
    if progress:
        progress("[2/3 WAV/TOML] Counting WAV files, including folders without metadata")
    wav_files = find_ship_wav_files(ship_wav_folder)
    if progress:
        progress(f"[2/3 WAV/TOML] Total WAV files: {len(wav_files)}")
    return LoadedInputs(
        ais_files, ais_data,
        load_ship_recordings(ship_wav_folder, skip_errors=skip_errors, progress=progress),
        wav_files=wav_files,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-a", "--ais-folder", required=True, type=Path,
        help="Folder containing AIS CSV files (direct children).",
    )
    parser.add_argument(
        "-s", "--ship-root", "--ship-wav-folder", dest="ship_wav_folder", required=True, type=Path,
        help="Parent folder containing multiple device ID.YYMMDD/ship_* directories.",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("ais_matched_metadata"),
        help="Destination for CSV/TXT/PNG reports; source TOMLs are updated in place.",
    )
    parser.add_argument(
        "--max-interpolation-gap-seconds", type=float, default=300.0,
        help="Maximum gap between AIS fixes to interpolate (default: 300 seconds).",
    )
    parser.add_argument(
        "--skip-errors", action="store_true",
        help="Also skip malformed or unreadable ship recordings; missing files are always skipped.",
    )
    args = parser.parse_args(argv)

    def report_progress(message: str) -> None:
        print(message, flush=True)

    try:
        from ship_ais_matching import annotate_recordings

        inputs = load_inputs(
            args.ais_folder, args.ship_wav_folder, skip_errors=args.skip_errors,
            progress=report_progress,
        )
        summary = annotate_recordings(
            inputs, args.output_dir,
            max_gap_seconds=args.max_interpolation_gap_seconds,
            skip_errors=args.skip_errors,
            progress=report_progress,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"AIS CSV files: {len(inputs.ais_files)}")
    print(f"AIS rows: {len(inputs.ais_data):,}")
    print(f"Ship recordings: {len(inputs.ship_recordings)}")
    updated = summary["toml_updated"].fillna(False).astype(bool)
    print(f"Device/date folders: {len({r.ship_dir.parent for r in inputs.ship_recordings})}")
    overview = summary.attrs["overview"]
    print(f"Total WAV files: {overview['total_wav_files']}")
    print(f"Updated TOML files: {int(updated.sum())}")
    print(f"AIS-matched WAV files: {overview['matched_wav_files']}")
    print(f"Matched WAV files within 1 km: {overview['within_1km_wav_files']}")
    print(f"Unmatched or skipped WAV files: {overview['total_wav_files'] - overview['matched_wav_files']}")
    print(f"Output directory: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
