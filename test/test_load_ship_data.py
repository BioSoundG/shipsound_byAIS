"""Input discovery, metadata pairing, and deferred waveform loading tests."""

import contextlib
import io
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from load_ship_data import load_ais_folder, load_inputs, load_ship_recordings, main


class TestLoadShipData(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.ais_dir = self.root / "ais"
        self.ship_root = self.root / "ship_wav"
        self.ais_dir.mkdir()
        self.ship_root.mkdir()

    def write_ais(self, name="ais.csv", alternate_headers=False):
        columns = (
            ["MMSI", "MESSAGE TIMESTAMP", "LATITUDE", "LONGITUDE"]
            if alternate_headers else ["mmsi", "dt_pos_utc", "latitude", "longitude"]
        )
        frame = pd.DataFrame([[431000001, "2024-09-06 07:00:00", 34.69, 139.03]], columns=columns)
        frame.to_csv(self.ais_dir / name, index=False)

    def write_ship(self, device_date="8782.240906", ship="ship_1", wav_name=None):
        folder = self.ship_root / device_date / ship
        folder.mkdir(parents=True)
        wav_name = wav_name or f"{ship}.wav"
        sf.write(str(folder / wav_name), np.zeros((80, 2)), 8000)
        toml_path = folder / f"{ship}.toml"
        toml_path.write_text(
            '[observation_info.date_info]\n'
            'time_zone = "JST"\n'
            'start_date = 2024-09-05T17:00:00\n'
            '[observation_info.location_info]\n'
            'position = [34.6917, 139.0389]\n'
            '[observation_info.record_info]\n'
            'fs = 192000\n'
            '[source_info]\n'
            f'cut_source_name = "{wav_name}"\n'
            'mother_source_start_time = 2024-09-06T07:00:00\n'
            'cut_source_start_time_in_mother_source = 68762925\n'
            'duration = 90129375\n'
            'appendix = "船舶音"\n',
            encoding="utf-8-sig",
        )
        return toml_path

    def test_two_inputs_preserve_ais_rows_and_complete_metadata(self):
        self.write_ais()
        self.write_ais("other.CSV", alternate_headers=True)
        self.write_ship()
        self.write_ship("8669.240907", "ship_2")
        # Unrelated directories must not be interpreted as dated recordings.
        (self.ship_root / "notes").mkdir()
        (self.ship_root / "8782.240906" / "figures").mkdir()

        loaded = load_inputs(self.ais_dir, self.ship_root)

        self.assertEqual(len(loaded.ais_files), 2)
        self.assertEqual(len(loaded.ais_data), 2)  # Duplicates are retained.
        self.assertEqual(loaded.ais_data["source_csv"].nunique(), 2)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded.ais_data["dt_pos_utc"]))
        self.assertEqual(len(loaded.ship_recordings), 2)
        recording = next(r for r in loaded.ship_recordings if r.device_id == "8782")
        self.assertEqual(recording.recording_date, date(2024, 9, 6))
        self.assertEqual(recording.metadata["source_info"]["appendix"], "船舶音")
        self.assertEqual(recording.metadata["source_info"]["mother_source_start_time"],
                         datetime(2024, 9, 6, 7))
        self.assertEqual(recording.frames, 80)
        self.assertEqual(recording.channels, 2)
        self.assertAlmostEqual(recording.duration_seconds, 0.01)

    def test_waveform_can_be_read_in_frame_ranges(self):
        self.write_ship(wav_name="different_name.wav")
        recording = load_ship_recordings(self.ship_root)[0]
        samples, sample_rate = recording.read_audio(10, 25)
        self.assertEqual(samples.shape, (15, 2))
        self.assertEqual(samples.dtype, np.dtype("float32"))
        self.assertEqual(sample_rate, 8000)
        with self.assertRaises(ValueError):
            recording.read_audio(-1)
        with self.assertRaises(ValueError):
            recording.read_audio(0, 81)

    def test_wav_filename_falls_back_to_toml_stem(self):
        path = self.write_ship()
        path.write_text('[source_info]\nappendix = "ship"\n', encoding="utf-8")
        self.assertEqual(load_ship_recordings(self.ship_root)[0].wav_path.name, "ship_1.wav")

    def test_missing_wav_reports_metadata_path(self):
        path = self.write_ship()
        path.with_suffix(".wav").unlink()
        self.write_ship(ship="ship_2")
        with self.assertWarnsRegex(UserWarning, "No WAV files found") as caught:
            recordings = load_ship_recordings(self.ship_root)
        self.assertIn(str(path.parent), str(caught.warning))
        self.assertEqual([r.ship_dir.name for r in recordings], ["ship_2"])

    def test_missing_declared_wav_uses_same_stem_with_warning(self):
        path = self.write_ship()
        path.write_text(
            '[source_info]\ncut_source_name = "ship_183.wav"\n', encoding="utf-8"
        )
        with self.assertWarnsRegex(UserWarning, "WAV filename mismatch"):
            recording = load_ship_recordings(self.ship_root)[0]
        self.assertEqual(recording.wav_path.name, "ship_1.wav")
        self.assertEqual(recording.metadata["source_info"]["cut_source_name"], "ship_183.wav")

    def test_unique_wav_with_typo_is_used_with_warning(self):
        path = self.write_ship()
        path.with_suffix(".wav").rename(path.parent / "shio_1.wav")
        with self.assertWarnsRegex(UserWarning, "WAV filename mismatch"):
            recording = load_ship_recordings(self.ship_root)[0]
        self.assertEqual(recording.wav_path.name, "shio_1.wav")

    def test_ambiguous_wav_pair_is_reported(self):
        path = self.write_ship()
        path.with_suffix(".wav").rename(path.parent / "first.wav")
        sf.write(str(path.parent / "second.wav"), np.zeros(80), 8000)
        self.write_ship(ship="ship_2")
        with self.assertWarnsRegex(UserWarning, "Paired WAV") as caught:
            recordings = load_ship_recordings(self.ship_root)
        self.assertIn(str(path), str(caught.warning))
        self.assertEqual([r.ship_dir.name for r in recordings], ["ship_2"])

    def test_skip_errors_keeps_valid_ship_and_reports_missing_wav(self):
        self.write_ais()
        path = self.write_ship()
        path.with_suffix(".wav").unlink()
        self.write_ship(ship="ship_2")
        with self.assertWarnsRegex(UserWarning, "Skipping ship directory"):
            loaded = load_inputs(self.ais_dir, self.ship_root, skip_errors=True)
        self.assertEqual(len(loaded.ship_recordings), 1)
        self.assertEqual(loaded.ship_recordings[0].ship_dir.name, "ship_2")

    def test_invalid_toml_and_corrupt_wav_are_reported(self):
        path = self.write_ship()
        original = path.read_bytes()
        path.write_text("[broken", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            load_ship_recordings(self.ship_root)
        self.assertIn(str(path), str(caught.exception))
        path.write_bytes(original)
        path.with_suffix(".wav").write_bytes(b"invalid audio")
        with self.assertRaises(ValueError) as caught:
            load_ship_recordings(self.ship_root)
        self.assertIn(str(path), str(caught.exception))

    def test_missing_toml_is_reported(self):
        path = self.write_ship()
        path.unlink()
        self.write_ship(ship="ship_2")
        with self.assertWarnsRegex(UserWarning, "No metadata TOML") as caught:
            recordings = load_ship_recordings(self.ship_root)
        self.assertIn(str(path.parent), str(caught.warning))
        self.assertEqual([r.ship_dir.name for r in recordings], ["ship_2"])

    def test_invalid_directory_date_is_reported(self):
        self.write_ship("8782.240231")
        with self.assertRaisesRegex(ValueError, "Invalid recording date"):
            load_ship_recordings(self.ship_root)

    def test_empty_and_missing_folders_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            load_ais_folder(self.ais_dir)
        with self.assertWarnsRegex(UserWarning, "No ship WAV/TOML pairs"):
            self.assertEqual(load_ship_recordings(self.ship_root), [])
        with self.assertRaises(NotADirectoryError):
            load_inputs(self.root / "missing", self.ship_root)

    def test_non_ais_csv_is_reported_instead_of_silently_skipped(self):
        path = self.ais_dir / "invalid.csv"
        path.write_text("value\n1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid.csv"):
            load_ais_folder(self.ais_dir)

    def test_cli_reads_two_folders_and_prints_summary(self):
        self.write_ais()
        self.write_ship()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["-a", str(self.ais_dir), "--ship-root", str(self.ship_root),
                           "-o", str(self.root / "matched")])
        self.assertEqual(status, 0)
        self.assertIn("AIS CSV files: 1", output.getvalue())
        self.assertIn("Ship recordings: 1", output.getvalue())
        self.assertTrue((self.root / "matched" / "ais_match_overview.txt").is_file())
        self.assertTrue((self.root / "matched" / "distance_violin.png").is_file())
        self.assertFalse(list((self.root / "matched").rglob("*.toml")))

    def test_cli_succeeds_with_empty_summary_when_all_ship_files_are_missing(self):
        self.write_ais()
        missing_wav = self.write_ship()
        missing_wav.with_suffix(".wav").unlink()
        missing_toml = self.write_ship(ship="ship_2")
        missing_toml.unlink()
        output = io.StringIO()
        with self.assertWarns(UserWarning), contextlib.redirect_stdout(output):
            status = main(["-a", str(self.ais_dir), "-s", str(self.ship_root),
                           "-o", str(self.root / "matched")])
        self.assertEqual(status, 0)
        self.assertIn("Updated TOML files: 0", output.getvalue())
        self.assertIn("Total WAV files: 1", output.getvalue())
        summary = pd.read_csv(self.root / "matched" / "ais_match_summary.csv")
        self.assertTrue(summary.empty)
        self.assertIn("output_file", summary.columns)

    def test_wav_inventory_includes_files_without_tomls(self):
        self.write_ais()
        self.write_ship()
        missing = self.write_ship(ship="ship_2")
        missing.unlink()
        (missing.parent / "extra.WAV").write_bytes(b"unreadable but counted")
        with self.assertWarnsRegex(UserWarning, "No metadata TOML"):
            inputs = load_inputs(self.ais_dir, self.ship_root)
        self.assertEqual(len(inputs.ship_recordings), 1)
        self.assertEqual(len(inputs.wav_files), 3)


if __name__ == "__main__":
    unittest.main()
