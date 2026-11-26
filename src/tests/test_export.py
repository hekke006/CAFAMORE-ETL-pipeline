"""Check GeoTIFF georeferencing, values and metadata with synthetic data."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
import xarray as xr

from export import export, prepare_geotiff
from transform import transform


class GeoTIFFTests(unittest.TestCase):
    def setUp(self):
        # Deliberately use ascending latitude and descending longitude.
        values = np.array([[[1., 2., 3.], [4., np.nan, 6.]],
                           [[11., 12., 13.], [14., 15., 16.]]])
        self.dataset = xr.Dataset(
            {"temperature": (("time", "lat", "lon"), values)},
            coords={"time": np.array(["2022-01-01", "2022-01-02"], dtype="datetime64[ns]"),
                    "lat": [51.9, 52.0], "lon": [5.8, 5.7, 5.6]},
            attrs={"crs": "EPSG:4326", "history": "original history"},
        )
        self.dataset.temperature.attrs["units"] = "K"
        self.config = {"output": {"directory": "output", "run_name": "test", "format": "GeoTIFF"},
                       "metadata": {"title": "Test", "description": "Synthetic data", "author": ""}}

    def test_daily_files_preserve_location_values_nodata_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export(self.dataset, self.config, root / "pipeline.yaml", {"name": "test_source"})
            destination = root / "output" / "test"
            self.assertEqual(len(list(destination.glob("*.tif"))), 2)
            with rasterio.open(destination / "temperature_2022-01-01.tif") as raster:
                self.assertEqual(raster.crs.to_epsg(), 4326)
                self.assertEqual(raster.count, 1)
                self.assertEqual(raster.units, ("K",))
                self.assertEqual(raster.tags()["date"], "2022-01-01")
                self.assertEqual(raster.tags()["variable"], "temperature")
                self.assertTrue(np.isnan(raster.nodata))
                np.testing.assert_allclose(raster.xy(0, 0), [5.6, 52.0])
                np.testing.assert_allclose(tuple(raster.bounds), [5.55, 51.85, 5.85, 52.05])
                np.testing.assert_allclose(raster.read(1), [[6., np.nan, 4.], [3., 2., 1.]], equal_nan=True)
                self.assertTrue(raster.read(1, masked=True).mask[0, 1])
            metadata = json.loads((destination / "metadata.json").read_text())
            self.assertEqual(metadata["variable_metadata"]["temperature"]["units"], "K")
            self.assertEqual(self.dataset.attrs["history"], "original history")
            with self.assertRaises(FileExistsError):
                export(self.dataset, self.config, root / "pipeline.yaml", {})

    def test_converted_values_and_metadata_are_exported(self):
        config = copy.deepcopy(self.config)
        config.update(selection={"variables": ["temperature"]}, processing={
            "unit_conversions": {"enabled": True,
                "variables": {"temperature": "kelvin_to_celsius"}},
            "filter": {"enabled": False}, "corrections": {}})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export(transform(self.dataset, config), config, root / "pipeline.yaml", {})
            destination = root / "output" / "test"
            with rasterio.open(destination / "temperature_2022-01-01.tif") as raster:
                self.assertEqual(raster.units, ("degC",))
                np.testing.assert_allclose(raster.read(1),
                                           np.array([[6., np.nan, 4.], [3., 2., 1.]]) - 273.15)
                self.assertIn("K to degC", raster.tags()["history"])
                self.assertNotIn("no transformations", raster.tags()["history"])
            metadata = json.loads((destination / "metadata.json").read_text())
            self.assertEqual(metadata["variable_metadata"]["temperature"]["units"], "degC")

    def test_both_axes_can_already_have_north_up_order(self):
        dataset = self.dataset.sortby("lat", ascending=False).sortby("lon")
        prepared = prepare_geotiff(dataset)
        np.testing.assert_allclose(prepared[0].temperature, dataset.temperature)

    def test_multiple_variables_and_dimension_order(self):
        self.dataset["rain"] = self.dataset.temperature.transpose("lon", "time", "lat")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export(self.dataset, self.config, root / "pipeline.yaml", {})
            self.assertEqual(len(list((root / "output" / "test").glob("*.tif"))), 4)

    def test_irregular_grid_rejected_before_creating_output(self):
        dataset = self.dataset.assign_coords(lon=[5.8, 5.6, 5.5])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "regularly spaced"):
                export(dataset, self.config, root / "pipeline.yaml", {})
            self.assertFalse((root / "output").exists())

    def test_single_cell_axis_missing_crs_and_duplicate_days_are_rejected(self):
        cases = [self.dataset.isel(lat=slice(0, 1)), self.dataset.copy(),
                 self.dataset.assign_coords(time=np.array(["2022-01-01", "2022-01-01"], dtype="datetime64[ns]"))]
        cases[1].attrs.pop("crs")
        for dataset in cases:
            with self.subTest(dataset=dataset), self.assertRaises(ValueError):
                prepare_geotiff(dataset)

    def test_csv_and_netcdf_remain_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for output_format, filename in (("CSV", "data.csv"), ("NetCDF", "data.nc")):
                config = copy.deepcopy(self.config)
                config["output"].update(format=output_format, run_name=output_format)
                export(self.dataset, config, root / "pipeline.yaml", {})
                self.assertTrue((root / "output" / output_format / filename).is_file())


if __name__ == "__main__":
    unittest.main()
