"""Find the closest AIS vessel during each annotated ship audio interval."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import os
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import tomli
import tomli_w

from audio_processing import update_vessel_metadata

if TYPE_CHECKING:
    from load_ship_data import LoadedInputs, ShipRecording


@dataclass
class ClipInterval:
    start: pd.Timestamp
    end: pd.Timestamp
    latitude: float
    longitude: float
    depth_m: float
    sample_rate: float


def _sample_count(value: object, field: str) -> int:
    """Accept sample counts, including the sample annotations used by main.py."""
    match = re.fullmatch(r"(\d+)(?:\s+samples(?:\s+\(.*\))?)?", str(value).strip())
    if match is None:
        raise ValueError(f"{field} must be a nonnegative integer sample count: {value!r}")
    return int(match[1])


def _mother_start_time(metadata: dict) -> pd.Timestamp:
    """Read the mother WAV start time with its recording timezone."""
    source = metadata["source_info"]
    observation = metadata["observation_info"]
    mother_time = source["mother_source_start_time"]
    if isinstance(mother_time, str) and re.fullmatch(r"\d{8}_\d{6}", mother_time):
        mother_time = datetime.strptime(mother_time, "%Y%m%d_%H%M%S")
    mother_start = pd.Timestamp(mother_time)
    if pd.isna(mother_start):
        raise ValueError("mother_source_start_time is missing or invalid")
    if mother_start.tzinfo is None:
        zone = observation.get("date_info", {}).get("time_zone")
        if not zone:
            raise ValueError("time_zone is required for a timezone-naive mother_source_start_time")
        zone = {"JST": "Asia/Tokyo", "UTC": "UTC", "GMT": "UTC"}.get(zone, zone)
        mother_start = mother_start.tz_localize(ZoneInfo(zone))
    return mother_start


def recording_interval(recording: ShipRecording) -> ClipInterval:
    """Derive UTC boundaries from source_info, using the TOML sample rate."""
    metadata = recording.metadata
    source = metadata["source_info"]
    observation = metadata["observation_info"]
    sample_rate = float(observation.get("record_info", {}).get("fs", recording.sample_rate))
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("observation_info.record_info.fs must be positive")
    mother_start = _mother_start_time(metadata).tz_convert("UTC")
    offset = _sample_count(source["cut_source_start_time_in_mother_source"], "cut_source_start_time_in_mother_source")
    duration = _sample_count(source["duration"], "duration")
    if duration == 0:
        raise ValueError("source_info.duration must be greater than zero")
    start = mother_start + pd.Timedelta(seconds=offset / sample_rate)
    end = start + pd.Timedelta(seconds=duration / sample_rate)
    location = observation["location_info"]
    latitude, longitude = map(float, location["position"])
    depth = float(location.get("installation_depth", 0.0))
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid recording latitude/longitude")
    if not np.isfinite(depth) or depth < 0:
        raise ValueError("installation_depth must be finite and nonnegative")
    return ClipInterval(start, end, latitude, longitude, depth, sample_rate)


def organize_ais(ais_data: pd.DataFrame) -> pd.DataFrame:
    """Validate observations, convert UTC times, and sort by vessel and time."""
    required = {"mmsi", "dt_pos_utc", "latitude", "longitude"}
    missing = required - set(ais_data.columns)
    if missing:
        raise ValueError(f"Missing AIS columns: {', '.join(sorted(missing))}")
    data = ais_data.copy()
    for name in ("mmsi", "latitude", "longitude"):
        data[name] = pd.to_numeric(data[name], errors="coerce")
    data["dt_pos_utc"] = pd.to_datetime(data["dt_pos_utc"], utc=True, errors="coerce", format="mixed")
    valid = (
        data["mmsi"].between(1, 999999999)
        & data["mmsi"].mod(1).eq(0)
        & data["latitude"].between(-90, 90)
        & data["longitude"].between(-180, 180)
        & data["dt_pos_utc"].notna()
    )
    data = data.loc[valid].copy()
    data["mmsi"] = data["mmsi"].astype("int64")
    return (
        data.sort_values(["mmsi", "dt_pos_utc"], kind="stable")
        .drop_duplicates(["mmsi", "dt_pos_utc"], keep="first")
        .reset_index(drop=True)
    )


def _surface_distances(latitude, longitude, interval: ClipInterval):
    """Haversine horizontal distances in meters."""
    lat = np.radians(latitude)
    lat0 = np.radians(interval.latitude)
    dlat = lat - lat0
    dlon = np.radians(np.asarray(longitude) - interval.longitude)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin(dlon / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class AisTrackIndex:
    """Vessel tracks that can be queried without expanding them to every second."""

    def __init__(self, ais_data: pd.DataFrame):
        self.data = organize_ais(ais_data)
        self.tracks = []
        for _, group in self.data.groupby("mmsi", sort=True):
            rows = group.reset_index(drop=True)
            self.tracks.append((
                rows,
                rows["dt_pos_utc"].array.asi8,
                rows["latitude"].to_numpy(dtype=float),
                rows["longitude"].to_numpy(dtype=float),
            ))

    def match(self, interval: ClipInterval, max_gap_seconds: float = 300.0) -> dict:
        """Select the closest vessel, using fixes and short interpolated segments.

        Only fixes inside the clip and segments bracketing a clip time qualify.
        Segments longer than max_gap_seconds are never interpolated or extrapolated.
        """
        if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be finite and positive")
        result = {
            "matched": False,
            "selection_method": "closest_vessel_during_clip",
            "clip_start_time_utc": interval.start.isoformat(),
            "clip_end_time_utc": interval.end.isoformat(),
            "source_sample_rate_hz": interval.sample_rate,
            "recording_latitude": interval.latitude,
            "recording_longitude": interval.longitude,
            "recording_depth_m": interval.depth_m,
            "max_interpolation_gap_seconds": max_gap_seconds,
        }
        best = None
        start_ns, end_ns = interval.start.value, interval.end.value
        for rows, times, track_lats, track_lons in self.tracks:
            if times[-1] < start_ns or times[0] > end_ns:
                continue
            first = int(np.searchsorted(times, start_ns, side="left"))
            last = int(np.searchsorted(times, end_ns, side="right"))
            lo, hi = max(0, first - 1), min(len(times), last + 1)
            if hi <= lo:
                continue
            local_times = times[lo:hi]
            lats = track_lats[lo:hi]
            lons = track_lons[lo:hi]
            # Candidates carry a distance, time, position, source row, and provenance.
            candidates = []
            inside = np.flatnonzero((local_times >= start_ns) & (local_times <= end_ns))
            if len(inside):
                distances = _surface_distances(lats[inside], lons[inside], interval)
                k = int(inside[np.argmin(distances)])
                candidates.append((float(np.min(distances)), int(local_times[k]),
                                   float(lats[k]), float(lons[k]), lo + k, "observed",
                                   int(local_times[k]), int(local_times[k])))
            for k in range(len(local_times) - 1):
                t0, t1 = int(local_times[k]), int(local_times[k + 1])
                gap = t1 - t0
                if gap <= 0 or gap / 1e9 > max_gap_seconds or t1 < start_ns or t0 > end_ns:
                    continue
                lower = max(0.0, (start_ns - t0) / gap)
                upper = min(1.0, (end_ns - t0) / gap)
                # A local plane locates closest approach on each linear AIS segment.
                lon0 = (lons[k] - interval.longitude + 180) % 360 - 180
                dlon = (lons[k + 1] - lons[k] + 180) % 360 - 180
                x0 = lon0 * np.cos(np.radians(interval.latitude))
                y0 = lats[k] - interval.latitude
                dx = dlon * np.cos(np.radians(interval.latitude))
                dy = lats[k + 1] - lats[k]
                norm = dx * dx + dy * dy
                fraction = float(np.clip(-(x0 * dx + y0 * dy) / norm, lower, upper)) if norm else lower
                latitude = float(lats[k] + fraction * dy)
                longitude = float((lons[k] + fraction * dlon + 180) % 360 - 180)
                when = t0 + round(fraction * gap)
                row_index = lo + k + int(fraction > 0.5)
                candidates.append((float(_surface_distances(latitude, longitude, interval)),
                                   when, latitude, longitude, row_index, "interpolated", t0, t1))
            if candidates:
                candidate = min(candidates, key=lambda item: (item[0], item[1]))
                if best is None or candidate[:2] < best[0][:2]:
                    best = (candidate, rows)
        if best is None:
            result["reason"] = "no_ais_positions_in_clip_or_short_bracketing_segments"
            return result

        candidate, rows = best
        distance, when, latitude, longitude, row_index, method, t0, t1 = candidate
        row = rows.iloc[row_index]
        result.update({
            "matched": True,
            "mmsi": int(row["mmsi"]),
            "closest_time_utc": pd.Timestamp(when, tz="UTC").isoformat(),
            "vessel_latitude": latitude,
            "vessel_longitude": longitude,
            "horizontal_distance_m": distance,
            "distance_m": float(np.hypot(distance, interval.depth_m)),
            "position_method": method,
            "ais_time_utc": row["dt_pos_utc"].isoformat(),
            "ais_time_difference_seconds": abs(when - row["dt_pos_utc"].value) / 1e9,
            "support_start_time_utc": pd.Timestamp(t0, tz="UTC").isoformat(),
            "support_end_time_utc": pd.Timestamp(t1, tz="UTC").isoformat(),
        })
        for name in ("vessel_name", "vessel_type", "imo", "callsign", "length", "width",
                     "draught", "speed", "heading", "destination", "source_csv"):
            value = row.get(name)
            if value is not None and pd.notna(value):
                result[name] = value.item() if isinstance(value, np.generic) else value
        return result


def update_metadata_file(recording: ShipRecording, match: dict) -> Path:
    """Atomically update the source TOML using the existing vessel format."""
    target = recording.toml_path.resolve()
    if not match["matched"]:
        return target
    original = recording.toml_path.read_bytes()
    metadata = tomli.loads(original.decode("utf-8-sig"))
    payload = original
    if match["matched"]:
        closest_time = pd.Timestamp(match["closest_time_utc"]).tz_convert(
            _mother_start_time(metadata).tzinfo
        )
        distance = pd.Series({
            "mmsi": match["mmsi"],
            "vessel_type": match.get("vessel_type"),
            "vessel_name": match.get("vessel_name"),
            "length": match.get("length"),
            "width": match.get("width"),
            "min_distance [m]": match["distance_m"],
            "min_distance_time": closest_time,
        })
        update_vessel_metadata(metadata, distance)
        metadata["source_info"]["cut_source_name"] = recording.wav_path.name
        payload = tomli_w.dumps(metadata).encode("utf-8")
    tomli.loads(payload.decode("utf-8-sig"))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        shutil.copymode(target, temporary)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def annotate_recordings(
    inputs: LoadedInputs, output_root: str | Path, *, max_gap_seconds: float = 300.0,
    skip_errors: bool = False, progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Update matched source TOMLs and write CSV/TXT/PNG overview reports."""
    import warnings

    if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be finite and positive")
    if progress:
        progress(f"[3/3 MATCH] Organizing {len(inputs.ais_data):,} AIS rows by vessel/time")
    index = AisTrackIndex(inputs.ais_data)
    total = len(inputs.ship_recordings)
    if progress:
        progress(f"[3/3 MATCH] Ready: {len(index.tracks)} vessel tracks, {total} recordings")
    results = []
    for number, recording in enumerate(inputs.ship_recordings, start=1):
        if progress:
            progress(f"[3/3 MATCH] Processing {number}/{total}: {recording.toml_path}")
        try:
            interval = recording_interval(recording)
            match = index.match(interval, max_gap_seconds)
            match["source_toml"] = str(recording.toml_path)
            match["wav_path"] = str(recording.wav_path)
            output = update_metadata_file(recording, match)
            results.append({"toml_file": str(recording.toml_path), "output_file": str(output),
                            "toml_updated": bool(match["matched"]), **match})
            if progress:
                status = (
                    f"matched MMSI={match['mmsi']}, distance={match['distance_m']:.2f}m"
                    if match["matched"] else "unmatched (no suitable AIS positions)"
                )
                action = "Updated" if match["matched"] else "Unchanged"
                progress(f"[3/3 MATCH] {action} {number}/{total} ({number / total:.1%}): {output.name}; {status}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            message = f"Failed to annotate {recording.toml_path}: {exc}"
            if not skip_errors:
                raise ValueError(message) from exc
            warnings.warn(message, stacklevel=2)
            results.append({"toml_file": str(recording.toml_path), "output_file": None,
                            "wav_path": str(recording.wav_path), "toml_updated": False,
                            "matched": False, "error": str(exc)})
            if progress:
                progress(f"[3/3 MATCH] Skipped {number}/{total} ({number / total:.1%}): {recording.toml_path}")
    summary = (
        pd.DataFrame(results) if results else
        pd.DataFrame(columns=["toml_file", "output_file", "wav_path", "matched", "toml_updated", "reason"])
    )
    Path(output_root).mkdir(parents=True, exist_ok=True)
    from ship_ais_routes import write_route_plots

    tracks = {int(rows["mmsi"].iloc[0]): rows for rows, _, _, _ in index.tracks}
    summary["route_plot_file"] = write_route_plots(
        summary, tracks, output_root, max_gap_seconds=max_gap_seconds, progress=progress,
    )
    summary.to_csv(Path(output_root) / "ais_match_summary.csv", index=False, encoding="utf-8-sig")
    if progress:
        progress("[3/3 MATCH] Writing WAV counts and distance violin plot")
    from ship_ais_summary import write_overview_reports

    wav_files = inputs.wav_files
    if wav_files is None:
        wav_files = [recording.wav_path for recording in inputs.ship_recordings]
    overview = write_overview_reports(summary, wav_files, output_root)
    summary.attrs["overview"] = overview
    if progress:
        progress(f"[3/3 MATCH] Complete: summary saved to {Path(output_root) / 'ais_match_summary.csv'}")
        progress(
            f"[3/3 MATCH] WAVs: {overview['total_wav_files']}, "
            f"matched: {overview['matched_wav_files']}, "
            f"within 1 km: {overview['within_1km_wav_files']}"
        )
    return summary
