"""Check source-independent selection bounds and CRS validation."""

import copy
import unittest

from rasterio.crs import CRS

from config import validate_config
from spatial import parse_crs, selection_bounds, selection_tiles, transform_selection_bounds


class SpatialSelectionTests(unittest.TestCase):
    def setUp(self):
        self.extent = {"crs": "EPSG:28992", "boundingbox": {
            "x_min": 150000, "y_min": 440000, "x_max": 160000, "y_max": 450000}}

    def test_projected_bounds_keep_native_units_and_do_not_mutate_config(self):
        original = copy.deepcopy(self.extent)
        self.assertEqual(selection_bounds(self.extent), (150000, 440000, 160000, 450000))
        self.assertEqual(transform_selection_bounds(self.extent, "EPSG:28992"),
                         (150000, 440000, 160000, 450000))
        self.assertEqual(self.extent, original)

    def test_geographic_legacy_keys_remain_supported(self):
        extent = {"crs": "EPSG:4258", "boundingbox": {
            "lon_min": 5.2, "lat_min": 51.6, "lon_max": 6., "lat_max": 52.4}}
        self.assertEqual(selection_bounds(extent), (5.2, 51.6, 6., 52.4))
        extent["crs"] = "EPSG:28992"
        with self.assertRaisesRegex(ValueError, "use x/y"):
            selection_bounds(extent)

    def test_invalid_crs_and_bounding_boxes_are_rejected(self):
        for value in (None, "invalid-crs", "EPSG:4978"):
            with self.subTest(crs=value), self.assertRaises(ValueError):
                parse_crs(value)
        for bbox in ({"x_min": 0}, {"x_min": 0, "lat_min": 0, "x_max": 1, "y_max": 1},
                     {"x_min": 1, "y_min": 0, "x_max": 1, "y_max": 1},
                     {"x_min": 0, "y_min": 0, "x_max": float("inf"), "y_max": 1},
                     {"x_min": False, "y_min": 0, "x_max": 1, "y_max": 1}):
            extent = dict(self.extent, boundingbox=bbox)
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                selection_bounds(extent)
        self.extent["crs"] = "EPSG:4326"
        with self.assertRaisesRegex(ValueError, "longitude/latitude limits"):
            selection_bounds(self.extent)

    def test_eea_tiles_select_their_envelope_in_epsg3035(self):
        extent = {"name": "tiles", "tiles": ["E40N32", "E41N33"]}
        self.assertEqual(selection_bounds(extent), (4000000, 3200000, 4200000, 3400000))
        self.assertEqual(selection_tiles(extent), {"E40N32", "E41N33"})
        self.assertIsNone(selection_tiles(self.extent))
        self.assertEqual(transform_selection_bounds(extent, "EPSG:3035"), (4000000, 3200000, 4200000, 3400000))
        selection_bounds(dict(extent, crs="EPSG:3035"))
        for bad, message in (({"tiles": []}, "tile names"), ({"tiles": ["E40N32", "E40N32"]}, "tile names"),
                             ({"tiles": ["40N32"]}, "tile names"), ({"tiles": ["E40N32"], "crs": "EPSG:4326"}, "EPSG:3035"),
                             ({"tiles": ["E40N32"], "boundingbox": self.extent["boundingbox"],
                               "crs": "EPSG:3035"}, "not both")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                selection_bounds(bad)

    def test_full_configuration_accepts_independent_selection_and_target_crs(self):
        config = {
            "source": {"name": "synthetic_source"},
            "selection": {"spatial_extent": self.extent,
                          "period": {"start_date": "2022-01-01", "end_date": "2022-01-02"},
                          "variables": ["temperature"], "types": ["value"]},
            "processing": {"unit_conversions": {"enabled": False}, "corrections": {},
                           "filter": {"enabled": False}, "soil_layers": {"enabled": False},
                           "spatial": {"enabled": True, "method": "nearest_neighbour"}},
            "target": {"crs": "EPSG:4258", "resolution": 0.05,
                       "grid_origin": [0, 0], "reference_grid": None},
            "output": {"directory": "output", "run_name": "test", "format": "GeoTIFF"},
            "metadata": {"title": "Test", "description": "Synthetic", "author": ""}}
        validate_config(config)
        config["selection"]["variables"] = {"temperature": {"frequency": "day"}}
        validate_config(config)
        self.assertEqual(parse_crs(config["target"]["crs"]), CRS.from_epsg(4258))

    def test_full_configuration_accepts_aggregation_instead_of_resampling(self):
        config = {
            "source": {"name": "synthetic_source"},
            "selection": {"spatial_extent": dict(self.extent, crs="EPSG:28992"),
                          "period": {"start_date": "2021-01-01", "end_date": "2021-12-31"},
                          "variables": ["crop_type"], "types": ["value"]},
            "processing": {"unit_conversions": {"enabled": False}, "corrections": {},
                           "filter": {"enabled": False}, "soil_layers": {"enabled": False},
                           "spatial": {"enabled": False, "method": "nearest_neighbour"},
                           "aggregate": {"enabled": True, "method": "class_fraction"}},
            "target": {"crs": "EPSG:3035", "resolution": 10000,
                       "grid_origin": [0, 0], "reference_grid": None},
            "output": {"directory": "output", "run_name": "test", "format": "NetCDF"},
            "metadata": {"title": "Test", "description": "Synthetic", "author": ""}}
        validate_config(copy.deepcopy(config))
        for change, message in (
                (("spatial", "enabled", True), "not both"),
                (("aggregate", "method", "median"), "Unknown aggregation method"),
                (("aggregate", "enabled", "yes"), "aggregate.enabled"),
                (("aggregate", "enabled", False), "Target grid settings require")):
            broken = copy.deepcopy(config)
            section, key, value = change
            broken["processing"][section][key] = value
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                validate_config(broken)
        broken = copy.deepcopy(config)
        broken["processing"]["unknown"] = {"enabled": False}
        with self.assertRaisesRegex(ValueError, "processing must contain exactly"):
            validate_config(broken)


if __name__ == "__main__":
    unittest.main()
