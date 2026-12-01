"""Overview counts are per WAV and use an inclusive 1 km threshold."""

from pathlib import Path
import contextlib
import io
import tempfile
import unittest

import pandas as pd

from ship_ais_summary import main, matched_wav_distances, write_overview_reports


class TestShipAisSummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_counts_deduplicate_wavs_and_include_exactly_one_kilometer(self):
        paths = [self.root / f"ship_{i}.wav" for i in range(4)]
        summary = pd.DataFrame([
            {"wav_path": str(paths[0]), "matched": True, "distance_m": 1500.0},
            {"wav_path": str(paths[0]), "matched": True, "distance_m": 500.0},
            {"wav_path": str(paths[1]), "matched": True, "distance_m": 1000.0},
            {"wav_path": str(paths[2]), "matched": True, "distance_m": 1200.0},
            {"wav_path": str(paths[3]), "matched": False, "distance_m": 0.0},
        ])
        self.assertEqual(matched_wav_distances(summary)["distance_m"].tolist(), [500, 1000, 1200])
        counts = write_overview_reports(summary, paths + [paths[0]], self.root / "reports")
        self.assertEqual(counts, {"total_wav_files": 4, "matched_wav_files": 3,
                                  "within_1km_wav_files": 2})
        text = (self.root / "reports" / "ais_match_overview.txt").read_text(encoding="utf-8")
        self.assertIn("Total WAV files: 4", text)
        self.assertIn("AIS-matched WAV files: 3", text)
        self.assertIn("within 1 km (<= 1000 m): 2", text)
        self.assertGreater((self.root / "reports" / "distance_violin.png").stat().st_size, 5000)
        self.assertGreater((self.root / "reports" / "distance_violin_log.png").stat().st_size, 5000)

    def test_empty_single_and_constant_distances_have_valid_reports(self):
        for distances in ([], [250.0], [250.0, 250.0], [0.0], [0.0, 250.0]):
            with self.subTest(distances=distances):
                paths = [self.root / f"ship_{i}.wav" for i in range(len(distances))]
                summary = pd.DataFrame([
                    {"wav_path": str(path), "matched": True, "distance_m": distance}
                    for path, distance in zip(paths, distances)
                ], columns=["wav_path", "matched", "distance_m"])
                folder = self.root / f"reports_{len(distances)}"
                counts = write_overview_reports(summary, paths, folder)
                self.assertEqual(counts["matched_wav_files"], len(distances))
                self.assertEqual(counts["within_1km_wav_files"], len(distances))
                self.assertGreater((folder / "distance_violin.png").stat().st_size, 5000)
                self.assertGreater((folder / "distance_violin_log.png").stat().st_size, 5000)

    def test_plot_only_cli_uses_existing_csv_and_preserves_overview_txt(self):
        summary = pd.DataFrame({
            "wav_path": [str(self.root / "ship_1.wav"), str(self.root / "ship_2.wav")],
            "matched": [True, True], "distance_m": [100.0, 70000.0],
        })
        path = self.root / "ais_match_summary.csv"
        summary.to_csv(path, index=False)
        overview = self.root / "ais_match_overview.txt"
        overview.write_text("Existing full WAV inventory counts", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["-i", str(path)]), 0)
        self.assertEqual(overview.read_text(encoding="utf-8"), "Existing full WAV inventory counts")
        self.assertTrue((self.root / "distance_violin.png").is_file())
        self.assertTrue((self.root / "distance_violin_log.png").is_file())


if __name__ == "__main__":
    unittest.main()
