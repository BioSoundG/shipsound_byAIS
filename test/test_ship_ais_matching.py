"""Tests for sample timing, AIS closest approach, and source metadata updates."""

from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import tomli
import tomli_w

from load_ship_data import LoadedInputs, ShipRecording
from ship_ais_matching import (
    AisTrackIndex, ClipInterval, annotate_recordings, organize_ais,
    recording_interval, update_metadata_file,
)


class TestShipAisMatching(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = pd.Timestamp("2024-09-06T07:00:00Z")
        folder = self.root / "ship_wav" / "8782.240906" / "ship_1"
        folder.mkdir(parents=True)
        metadata = {
            "observation_info": {
                "date_info": {"time_zone": "UTC"},
                "record_info": {"fs": 1000},
                "location_info": {"position": [0.0, 0.0], "installation_depth": 10.0},
            },
            "source_info": {
                "mother_source_start_time": datetime(2024, 9, 6, 7),
                "cut_source_start_time_in_mother_source": 0,
                "duration": 120000,
                "appendix": "船舶音？人の声が入っている",
            },
        }
        path = folder / "ship_1.toml"
        path.write_text("# original comment\n" + tomli_w.dumps(metadata), encoding="utf-8-sig")
        self.recording = ShipRecording("8782", date(2024, 9, 6), folder,
                                       folder / "ship_1.wav", path, metadata, 1000, 1, 120000)

    def frame(self, rows):
        return pd.DataFrame([
            {"mmsi": mmsi, "dt_pos_utc": self.base + pd.Timedelta(seconds=seconds),
             "latitude": latitude, "longitude": longitude, "vessel_name": f"vessel_{mmsi}",
             "vessel_type": "Cargo", "length": 100.0, "source_csv": "ais.csv"}
            for mmsi, seconds, latitude, longitude in rows
        ], columns=["mmsi", "dt_pos_utc", "latitude", "longitude", "vessel_name",
                    "vessel_type", "length", "source_csv"])

    def interval(self, start=0, end=120, longitude=0.0):
        return ClipInterval(self.base + pd.Timedelta(seconds=start),
                            self.base + pd.Timedelta(seconds=end), 0.0, longitude, 10.0, 1000.0)

    def test_supplied_source_info_uses_sample_offset_and_jst(self):
        observation = self.recording.metadata["observation_info"]
        observation["date_info"]["time_zone"] = "JST"
        observation["record_info"]["fs"] = 192000
        self.recording.metadata["source_info"].update({
            "cut_source_start_time_in_mother_source": 68762925,
            "duration": 90129375,
        })
        interval = recording_interval(self.recording)
        expected = pd.Timestamp("2024-09-05T22:05:58.140234375Z")
        self.assertLessEqual(abs(interval.start.value - expected.value), 1)
        self.assertAlmostEqual((interval.end - interval.start).total_seconds(), 90129375 / 192000, places=5)

    def test_explicit_offset_and_annotated_sample_counts(self):
        self.recording.metadata["source_info"].update({
            "mother_source_start_time": "2024-09-06T16:00:00+09:00",
            "cut_source_start_time_in_mother_source": "1000 samples (00:00:01.00)",
        })
        self.assertEqual(recording_interval(self.recording).start, self.base + pd.Timedelta(seconds=1))

    def test_missing_timezone_and_zero_duration_are_rejected(self):
        self.recording.metadata["source_info"]["duration"] = 0
        with self.assertRaisesRegex(ValueError, "duration"):
            recording_interval(self.recording)
        self.recording.metadata["source_info"]["duration"] = 1000
        self.recording.metadata["observation_info"]["date_info"].clear()
        with self.assertRaisesRegex(ValueError, "time_zone"):
            recording_interval(self.recording)

    def test_organize_ais_filters_invalid_rows_sorts_and_deduplicates(self):
        data = self.frame([(432222222, 20, 0, 0.1), (431111111, 30, 0, 0.2),
                           (431111111, 10, 0, 0.3), (431111111, 10, 0, 0.3),
                           (433333333, 10, 91, 0)])
        data.loc[len(data)] = [None, "bad time", 0, 0, "invalid", "Cargo", 1, "ais.csv"]
        result = organize_ais(data)
        self.assertEqual(result["mmsi"].tolist(), [431111111, 431111111, 432222222])
        self.assertEqual(result.iloc[0]["dt_pos_utc"], self.base + pd.Timedelta(seconds=10))
        self.assertEqual(str(result["dt_pos_utc"].dt.tz), "UTC")

    def test_selects_spatially_closest_vessel_during_clip(self):
        index = AisTrackIndex(self.frame([(431111111, 60, 0, 0.01), (432222222, 5, 0, 0.001)]))
        match = index.match(self.interval())
        self.assertEqual(match["mmsi"], 432222222)
        self.assertEqual(match["vessel_name"], "vessel_432222222")
        self.assertEqual(match["position_method"], "observed")
        self.assertAlmostEqual(match["horizontal_distance_m"], 111.1949, places=3)

    def test_interpolates_closest_approach_between_fixes(self):
        index = AisTrackIndex(self.frame([(431111111, 0, 0, -0.006),
                                         (431111111, 120, 0, 0.006),
                                         (432222222, 60, 0, 0.001)]))
        match = index.match(self.interval(50, 70))
        self.assertEqual(match["mmsi"], 431111111)
        self.assertEqual(match["position_method"], "interpolated")
        self.assertEqual(pd.Timestamp(match["closest_time_utc"]), self.base + pd.Timedelta(seconds=60))
        self.assertAlmostEqual(match["horizontal_distance_m"], 0.0, places=5)
        self.assertAlmostEqual(match["distance_m"], 10.0, places=5)

    def test_closest_interpolated_time_is_clamped_to_clip(self):
        index = AisTrackIndex(self.frame([(431111111, 0, 0, -0.006), (431111111, 120, 0, 0.006)]))
        match = index.match(self.interval(80, 90))
        self.assertEqual(pd.Timestamp(match["closest_time_utc"]), self.base + pd.Timedelta(seconds=80))

    def test_long_gaps_and_out_of_range_fixes_do_not_match(self):
        index = AisTrackIndex(self.frame([(431111111, 0, 0, -0.006), (431111111, 600, 0, 0.006)]))
        self.assertFalse(index.match(self.interval(50, 70))["matched"])
        index = AisTrackIndex(self.frame([(431111111, -30, 0, 0)]))
        self.assertFalse(index.match(self.interval())["matched"])
        with self.assertRaises(ValueError):
            index.match(self.interval(), max_gap_seconds=0)

    def test_dateline_interpolation_uses_short_path(self):
        index = AisTrackIndex(self.frame([(431111111, 0, 0, 179.99), (431111111, 120, 0, -179.99)]))
        match = index.match(self.interval(50, 70, longitude=180))
        self.assertTrue(match["matched"])
        self.assertAlmostEqual(match["horizontal_distance_m"], 0, places=4)

    def test_overwrite_uses_legacy_source_info_format_and_supports_reruns(self):
        original = self.recording.toml_path.read_bytes()
        match = AisTrackIndex(self.frame([(431111111, 30, 0, 0.001)])).match(self.interval())
        output = update_metadata_file(self.recording, match)
        self.assertEqual(output, self.recording.toml_path)
        self.assertNotEqual(self.recording.toml_path.read_bytes(), original)
        parsed = tomli.loads(output.read_text(encoding="utf-8-sig"))
        expected_source = deepcopy(self.recording.metadata["source_info"])
        expected_source.update({
            "category": 1,
            "cut_source_name": "ship_1.wav",
            "sound_source": "Cargo(vessel_431111111)",
            "reliability": 2,
            "condition": f"Ship distance: {match['distance_m']:.2f}m",
            "appendix": (
                "mmsi: 431111111, vessel_type: Cargo, length: 100.0, width: Unknown, "
                f"min_distance_m: {match['distance_m']}, min_distance_time: 2024-09-06T07:00:30"
            ),
        })
        self.assertEqual(parsed["source_info"], expected_source)
        self.assertEqual(parsed["observation_info"], self.recording.metadata["observation_info"])
        self.assertNotIn("ais_match", parsed)
        first = output.read_bytes()
        self.assertEqual(update_metadata_file(self.recording, match), output)
        self.assertEqual(output.read_bytes(), first)

    def test_failed_atomic_replace_keeps_source_and_removes_temporary_file(self):
        original = self.recording.toml_path.read_bytes()
        match = AisTrackIndex(self.frame([(431111111, 30, 0, 0.001)])).match(self.interval())
        with patch("ship_ais_matching.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                update_metadata_file(self.recording, match)
        self.assertEqual(self.recording.toml_path.read_bytes(), original)
        self.assertEqual(list(self.recording.ship_dir.glob("*.tmp")), [])

    def test_overwrite_corrects_cut_source_name_after_filename_fallback(self):
        metadata = deepcopy(self.recording.metadata)
        metadata["source_info"]["cut_source_name"] = "wrong.wav"
        self.recording.toml_path.write_text(tomli_w.dumps(metadata), encoding="utf-8")
        match = AisTrackIndex(self.frame([(431111111, 30, 0, 0.001)])).match(self.interval())
        output = update_metadata_file(self.recording, match)
        source = tomli.loads(output.read_text(encoding="utf-8"))["source_info"]
        self.assertEqual(source["cut_source_name"], "ship_1.wav")

    def test_copy_formats_closest_time_in_recording_timezone(self):
        self.recording.metadata["observation_info"]["date_info"]["time_zone"] = "JST"
        self.recording.metadata["source_info"]["mother_source_start_time"] = datetime(2024, 9, 6, 16)
        self.recording.toml_path.write_text(tomli_w.dumps(self.recording.metadata), encoding="utf-8")
        match = AisTrackIndex(self.frame([(431111111, 30, 0, 0.001)])).match(self.interval())
        output = update_metadata_file(self.recording, match)
        parsed = tomli.loads(output.read_text(encoding="utf-8"))
        self.assertIn("min_distance_time: 2024-09-06T16:00:30", parsed["source_info"]["appendix"])

    def test_copy_uses_legacy_unknown_fallbacks_for_missing_vessel_fields(self):
        data = self.frame([(431111111, 30, 0, 0.001)]).drop(
            columns=["vessel_name", "vessel_type", "length"]
        )
        match = AisTrackIndex(data).match(self.interval())
        output = update_metadata_file(self.recording, match)
        source = tomli.loads(output.read_text(encoding="utf-8"))["source_info"]
        self.assertEqual(source["sound_source"], "Unknown(Unknown)")
        self.assertIn("vessel_type: Unknown, length: Unknown, width: Unknown", source["appendix"])

    def test_unmatched_source_is_unchanged_and_summary_explains_missing_ais(self):
        original = self.recording.toml_path.read_bytes()
        inputs = LoadedInputs([], self.frame([]), [self.recording])
        summary = annotate_recordings(inputs, self.root / "output")
        output = Path(summary.iloc[0]["output_file"])
        parsed = tomli.loads(output.read_text(encoding="utf-8-sig"))
        self.assertEqual(parsed, self.recording.metadata)
        self.assertEqual(output, self.recording.toml_path)
        self.assertEqual(output.read_bytes(), original)
        self.assertFalse(summary.iloc[0]["toml_updated"])
        self.assertFalse(summary.iloc[0]["matched"])
        self.assertIn("no_ais_positions", summary.iloc[0]["reason"])
        self.assertTrue((self.root / "output" / "ais_match_summary.csv").is_file())
        self.assertIsNone(summary.iloc[0]["route_plot_file"])
        self.assertTrue((self.root / "output" / "vessel_routes_overview.png").is_file())


    def test_multiple_date_folders_keep_separate_matches_and_output_paths(self):
        folder = self.root / "ship_wav" / "8782.240907" / "ship_1"
        folder.mkdir(parents=True)
        metadata = deepcopy(self.recording.metadata)
        metadata["source_info"]["mother_source_start_time"] = datetime(2024, 9, 7, 7)
        path = folder / "ship_1.toml"
        path.write_text(tomli_w.dumps(metadata), encoding="utf-8")
        other = replace(self.recording, recording_date=date(2024, 9, 7), ship_dir=folder,
                        toml_path=path, wav_path=folder / "ship_1.wav", metadata=metadata)
        data = self.frame([(431111111, 30, 0, 0.001), (432222222, 86430, 0, 0.002)])
        summary = annotate_recordings(
            LoadedInputs([], data, [self.recording, other]), self.root / "output"
        )
        self.assertEqual(summary["mmsi"].tolist(), [431111111, 432222222])
        self.assertEqual(summary["output_file"].nunique(), 2)
        for value in summary["output_file"]:
            self.assertTrue(Path(value).is_file())
        for value in summary["route_plot_file"]:
            self.assertTrue(Path(value).is_file())


if __name__ == "__main__":
    unittest.main()
