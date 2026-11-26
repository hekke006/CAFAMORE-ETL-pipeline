"""Check complete daily-to-month/dekad aggregation and period exports."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
import xarray as xr

from export import export
from resample import temporal_resample, validate_temporal, resample


class TemporalTests(unittest.TestCase):
    def setup_data(self, start="2024-02-01", end="2024-03-01", frequency="dekad"):
        dates = np.arange(np.datetime64(start), np.datetime64(end))
        values = np.arange(1, len(dates) + 1, dtype=float)[:, None, None] * np.ones((1, 2, 2))
        self.dataset = xr.Dataset({"temperature": (("time", "lat", "lon"), values),
                                   "rain": (("time", "lat", "lon"), np.ones_like(values))},
                                  coords={"time": dates.astype("datetime64[ns]"),
                                          "lat": [52.1, 52.0], "lon": [5.6, 5.7]},
                                  attrs={"crs": "EPSG:4326"})
        self.dataset.temperature.attrs = {"units": "degC", "temporal_aggregation": "Mean 00-00LT"}
        self.dataset.rain.attrs = {"units": "mm d-1", "temporal_aggregation": "Sum 00-00LT"}
        self.config = {"selection": {"variables": {name: {"frequency": "day"} for name in ("temperature", "rain")},
                        "period": {"start_date": start, "end_date": str(dates[-1])},
                        "spatial_extent": {"crs": "EPSG:4326", "boundingbox": {
                            "x_min": 5.55, "x_max": 5.75, "y_min": 51.95, "y_max": 52.15}}},
                       "processing": {"temporal": {"enabled": True, "frequency": frequency,
                           "variables": {"temperature": "mean", "rain": "sum"}},
                           "spatial": {"enabled": True, "method": "nearest_neighbour"},
                           "soil_layers": {"enabled": False}},
                       "target": {"crs": "EPSG:4326", "resolution": 0.1, "grid_origin": [0.05, 0.05], "reference_grid": None},
                       "output": {"directory": "output", "run_name": "test", "format": "GeoTIFF"},
                       "metadata": {"title": "Test", "description": "Synthetic", "author": ""}}

    def test_leap_dekads_methods_missing_values_and_input_preservation(self):
        self.setup_data()
        self.dataset.rain.values[22, 0, 0] = np.nan
        original = self.dataset.copy(deep=True)
        result = temporal_resample(self.dataset, self.config)
        np.testing.assert_allclose(result.temperature[:, 1, 1], [5.5, 15.5, 25.])
        np.testing.assert_allclose(result.rain[:, 1, 1], [10, 10, 9])
        self.assertTrue(np.isnan(result.rain[2, 0, 0]))
        self.assertEqual(str(result.period_end.values[-1])[:10], "2024-03-01")
        self.assertEqual(result.rain.attrs["units"], "mm d-1")
        self.assertEqual(result.rain.attrs["source_temporal_aggregation"], "Sum 00-00LT")
        xr.testing.assert_identical(original, self.dataset)

    def test_dekad_lengths_for_short_and_long_months(self):
        for start, end, counts in (("2023-02-01", "2023-03-01", [10, 10, 8]),
                                    ("2024-01-01", "2024-02-01", [10, 10, 11])):
            self.setup_data(start, end)
            result = temporal_resample(self.dataset, self.config)
            np.testing.assert_allclose(result.rain[:, 0, 0], counts)

    def test_months_across_year_boundary(self):
        self.setup_data("2023-12-01", "2024-02-01", "month")
        result = temporal_resample(self.dataset, self.config)
        np.testing.assert_allclose(result.rain[:, 0, 0], [31, 31])
        np.testing.assert_allclose(result.temperature[:, 0, 0], [16, 47])

    def test_missing_duplicate_and_unordered_days(self):
        self.setup_data()
        for ds in (self.dataset.isel(time=slice(1, None)),
                   self.dataset.assign_coords(time=np.repeat(self.dataset.time.values[:1], 29))):
            with self.assertRaisesRegex(ValueError, "every selected day"):
                temporal_resample(ds, self.config)
        xr.testing.assert_equal(temporal_resample(self.dataset, self.config),
                                    temporal_resample(self.dataset.isel(time=slice(None, None, -1)), self.config))

    def test_invalid_settings_and_partial_periods(self):
        self.setup_data()
        for section, key, value in (("temporal", "frequency", "week"),
                                    ("temporal", "variables", {"rain": "sum"}),
                                    ("temporal", "variables", {"rain": "sum", "temperature": "median"})):
            config = copy.deepcopy(self.config)
            config["processing"][section][key] = value
            with self.assertRaises(ValueError):
                validate_temporal(config)
        self.config["selection"]["period"]["end_date"] = "2024-02-28"
        with self.assertRaisesRegex(ValueError, "complete"):
            validate_temporal(self.config)
        self.setup_data()
        self.config["selection"]["variables"]["rain"]["frequency"] = "month"
        with self.assertRaisesRegex(ValueError, "source frequency"):
            validate_temporal(self.config)

    def test_disabled_is_unchanged(self):
        self.setup_data()
        self.config["processing"]["temporal"]["enabled"] = False
        self.assertIs(temporal_resample(self.dataset, self.config), self.dataset)

    def test_period_metadata_survives_spatial_processing_and_all_exports(self):
        self.setup_data()
        result = resample(temporal_resample(self.dataset, self.config), self.config)
        self.assertIn("period_end", result.coords)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for fmt in ("GeoTIFF", "NetCDF", "CSV"):
                config = copy.deepcopy(self.config)
                config["output"].update(format=fmt, run_name=fmt)
                export(result, config, root / "pipeline.yaml", {})
            with rasterio.open(root / "output/GeoTIFF/rain_2024-02-21.tif") as raster:
                self.assertEqual(raster.tags()["period_end_exclusive"], "2024-03-01")
            metadata = json.loads((root / "output/GeoTIFF/metadata.json").read_text())
            self.assertEqual(metadata["output_conventions"]["temporal"]["frequency"], "dekad")
            with xr.open_dataset(root / "output/NetCDF/data.nc") as ds:
                np.testing.assert_array_equal(ds.period_end, result.period_end)
            self.assertIn("period_end", (root / "output/CSV/data.csv").read_text().splitlines()[0])


if __name__ == "__main__":
    unittest.main()
