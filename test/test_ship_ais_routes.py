"""AIS route plots retain clip boundaries, data gaps, and closest positions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ship_ais_routes import route_geometry, write_route_plots


class TestShipAisRoutes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = pd.Timestamp("2024-09-06T07:00:00Z")
        self.rows = pd.DataFrame({
            "dt_pos_utc": [self.base, self.base + pd.Timedelta(seconds=120)],
            "latitude": [35.0, 35.0], "longitude": [138.994, 139.006],
        })
        self.match = {
            "matched": True, "mmsi": 431111111,
            "toml_file": str(self.root / "8782.240906" / "ship_1" / "ship_1.toml"),
            "clip_start_time_utc": (self.base + pd.Timedelta(seconds=50)).isoformat(),
            "clip_end_time_utc": (self.base + pd.Timedelta(seconds=70)).isoformat(),
            "closest_time_utc": (self.base + pd.Timedelta(seconds=60)).isoformat(),
            "recording_latitude": 35.0, "recording_longitude": 139.0,
            "vessel_latitude": 35.0, "vessel_longitude": 139.0, "distance_m": 170.0,
        }

    def test_route_interpolates_clip_boundaries_around_closest_position(self):
        geometry = route_geometry(self.rows, self.match, 300.0)
        np.testing.assert_allclose(geometry.segments, [[[138.999, 35.0], [139.001, 35.0]]], atol=1e-10)
        self.assertEqual(geometry.observations.shape, (0, 2))

    def test_long_data_gaps_are_not_connected(self):
        geometry = route_geometry(self.rows, self.match, 30.0)
        self.assertEqual(geometry.segments.shape, (0, 2, 2))
        self.assertEqual(geometry.observations.shape, (0, 2))

    def test_single_ais_fix_inside_clip_is_retained_without_a_segment(self):
        rows = pd.DataFrame({"dt_pos_utc": [self.base + pd.Timedelta(seconds=60)],
                             "latitude": [35.0], "longitude": [139.0]})
        geometry = route_geometry(rows, self.match, 300.0)
        self.assertEqual(geometry.segments.shape, (0, 2, 2))
        np.testing.assert_allclose(geometry.observations, [[139.0, 35.0]])

    def test_dateline_crossing_is_a_short_local_segment(self):
        rows = self.rows.copy()
        rows["longitude"] = [179.99, -179.99]
        match = {**self.match, "recording_longitude": 180.0}
        geometry = route_geometry(rows, match, 300.0)
        self.assertLess(abs(geometry.segments[0, 1, 0] - geometry.segments[0, 0, 0]), 0.01)

    def test_individual_route_and_overview_are_saved(self):
        folder = self.root / "reports"
        summary = pd.DataFrame([self.match])
        paths = write_route_plots(summary, {431111111: self.rows}, folder)
        self.assertEqual(len(paths), 1)
        self.assertGreater(Path(paths[0]).stat().st_size, 5000)
        self.assertGreater((folder / "vessel_routes_overview.png").stat().st_size, 5000)
        self.assertEqual(Path(paths[0]).name, "ship_1_route.png")

    def test_empty_summary_still_outputs_an_overview(self):
        folder = self.root / "empty"
        paths = write_route_plots(pd.DataFrame(columns=["matched"]), {}, folder)
        self.assertEqual(paths, [])
        self.assertGreater((folder / "vessel_routes_overview.png").stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
