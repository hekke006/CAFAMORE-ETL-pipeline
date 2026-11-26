"""Check nearest-neighbour reprojection and exports using synthetic rasters."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.warp import transform as transform_coordinates, transform_bounds
import xarray as xr

from export import export, prepare_geotiff
from resample import (placeholders, prepare_target_grid, required_source_bounds,
                      resample, validate_resampling)


class ResamplingTests(unittest.TestCase):
    def setUp(self):
        values = np.arange(24, dtype="float64").reshape(2, 3, 4)
        values[0, 1, 1] = np.nan
        self.dataset = xr.Dataset(
            {"temperature": (("time", "lat", "lon"), values)},
            coords={"time": np.array(["2022-01-01", "2022-01-02"], dtype="datetime64[ns]"),
                    "lat": [51.5, 52., 52.5], "lon": [6.5, 6., 5.5, 5.]},
            attrs={"crs": "EPSG:4326", "history": "original history"})
        self.dataset.temperature.attrs = {"units": "degC", "long_name": "Temperature"}
        self.dataset["rain"] = (self.dataset.temperature + 100).transpose("lon", "time", "lat")
        self.config = {
            "processing": {"spatial": {"enabled": True, "method": "nearest_neighbour"},
                           "soil_layers": {"enabled": False}},
            "target": {"crs": "EPSG:3035", "resolution": 5000,
                       "grid_origin": [0, 0], "reference_grid": None},
            "selection": {"spatial_extent": {"crs": "EPSG:4326", "boundingbox": {
                "lon_min": 5.2, "lon_max": 6., "lat_min": 51.6, "lat_max": 52.4}}},
            "output": {"directory": "output", "run_name": "test", "format": "GeoTIFF"},
            "metadata": {"title": "Test", "description": "Synthetic data", "author": ""}}

    def expected_values(self, result, variable, index):
        # Independently locate the source pixel containing each inverse-projected center.
        xx, yy = np.meshgrid(result.x.values, result.y.values)
        lon, lat = transform_coordinates("EPSG:3035", "EPSG:4326", xx.ravel(), yy.ravel())
        columns = np.floor((np.asarray(lon) - 4.75) / 0.5).astype(int)
        rows = np.floor((52.75 - np.asarray(lat)) / 0.5).astype(int)
        valid = (columns >= 0) & (columns < 4) & (rows >= 0) & (rows < 3)
        source = self.dataset.sortby("lon").sortby("lat", ascending=False)
        values = source[variable].isel(time=index).transpose("lat", "lon").values
        expected = np.full(xx.size, np.nan)
        expected[valid] = values[rows[valid], columns[valid]]
        return expected.reshape(xx.shape)

    def test_alignment_selection_coverage_nearest_values_and_input_preservation(self):
        original = self.dataset.copy(deep=True)
        result = resample(self.dataset, self.config)
        xr.testing.assert_identical(self.dataset, original)
        self.assertEqual(result.attrs["crs"], "EPSG:3035")
        np.testing.assert_allclose(np.diff(result.x), 5000)
        np.testing.assert_allclose(np.diff(result.y), -5000)
        np.testing.assert_allclose((result.x.values - 2500) % 5000, 0)
        np.testing.assert_allclose((result.y.values - 2500) % 5000, 0)
        bbox = self.config["selection"]["spatial_extent"]["boundingbox"]
        bounds = transform_bounds("EPSG:4326", "EPSG:3035", bbox["lon_min"], bbox["lat_min"],
                                  bbox["lon_max"], bbox["lat_max"], densify_pts=21)
        edges = (float(result.x[0]) - 2500, float(result.y[-1]) - 2500,
                 float(result.x[-1]) + 2500, float(result.y[0]) + 2500)
        self.assertTrue(0 <= bounds[0] - edges[0] < 5000)
        self.assertTrue(0 <= bounds[1] - edges[1] < 5000)
        self.assertTrue(0 <= edges[2] - bounds[2] < 5000)
        self.assertTrue(0 <= edges[3] - bounds[3] < 5000)
        for name in ("temperature", "rain"):
            for index in range(2):
                np.testing.assert_allclose(result[name].isel(time=index),
                                           self.expected_values(result, name, index), equal_nan=True)
        self.assertEqual(result.temperature.attrs["units"], "degC")
        self.assertIn("original history", result.attrs["history"])
        self.assertIn("Nearest-neighbour", result.attrs["history"])
        self.assertEqual(placeholders(self.config), [])

    def test_insufficient_source_coverage_is_rejected_before_resampling(self):
        self.config["selection"]["spatial_extent"]["boundingbox"].update(
            lon_min=4., lon_max=7., lat_min=51., lat_max=53.)
        with self.assertRaisesRegex(ValueError, "Source grid does not cover"):
            resample(self.dataset, self.config)

    def test_nonzero_origin_and_single_cell_grid(self):
        self.config["target"].update(resolution=1000000, grid_origin=[1234, 5678])
        grid = prepare_target_grid(self.config["target"], self.config["selection"]["spatial_extent"])
        _, geometry, width, height = grid
        source = xr.Dataset({"temperature": (("time", "y", "x"), np.ones((2, height, width)))},
                            coords={"time": self.dataset.time,
                                    "x": geometry.c + (np.arange(width) + 0.5) * 1000000,
                                    "y": geometry.f - (np.arange(height) + 0.5) * 1000000},
                            attrs={"crs": "EPSG:3035", "grid_resolution": 1000000})
        result = resample(source, self.config)
        prepared = prepare_geotiff(result)
        self.assertEqual(prepared[2].a, 1000000)
        self.assertAlmostEqual((prepared[2].c - 1234) % 1000000, 0)
        self.assertAlmostEqual((prepared[2].f - 5678) % 1000000, 0)

    def test_disabled_resampling_keeps_native_grid(self):
        self.config["processing"]["spatial"]["enabled"] = False
        self.config["target"] = dict.fromkeys(("crs", "resolution", "grid_origin", "reference_grid"))
        self.assertIs(resample(self.dataset, self.config), self.dataset)

    def test_invalid_target_settings_and_unsupported_options(self):
        for key, value in (("resolution", None), ("resolution", 0), ("resolution", True),
                           ("resolution", float("nan")), ("crs", "invalid-crs"),
                           ("grid_origin", None), ("grid_origin", [0]),
                           ("grid_origin", [0, float("inf")])):
            config = copy.deepcopy(self.config)
            config["target"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_resampling(config)
        self.config["processing"]["spatial"]["method"] = "IDW"
        with self.assertRaisesRegex(ValueError, "nearest_neighbour"):
            resample(self.dataset, self.config)
        self.config["target"]["reference_grid"] = "model.tif"
        self.config["target"]["grid_origin"] = None
        with self.assertRaisesRegex(NotImplementedError, "reference_grid"):
            resample(self.dataset, self.config)

    def test_invalid_source_is_rejected(self):
        for dataset in (self.dataset.assign_coords(lon=[6.5, 6., 5.4, 5.]),
                        self.dataset.isel(lat=slice(0, 1)),
                        self.dataset.assign(temperature=self.dataset.temperature.astype(str))):
            with self.subTest(dataset=dataset), self.assertRaises(ValueError):
                resample(dataset, self.config)

    def test_projected_geotiff_netcdf_and_csv_export(self):
        result = resample(self.dataset, self.config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for output_format in ("GeoTIFF", "NetCDF", "CSV"):
                config = copy.deepcopy(self.config)
                config["output"].update(format=output_format, run_name=output_format)
                export(result, config, root / "pipeline.yaml", {})
            destination = root / "output" / "GeoTIFF"
            with rasterio.open(destination / "temperature_2022-01-01.tif") as raster:
                self.assertEqual(raster.crs.to_epsg(), 3035)
                self.assertEqual(raster.res, (5000, 5000))
                self.assertEqual(raster.units, ("degC",))
                np.testing.assert_allclose(raster.xy(0, 0), [result.x[0], result.y[0]])
                np.testing.assert_allclose(raster.read(1), result.temperature.isel(time=0), equal_nan=True)
                self.assertTrue(np.isnan(raster.nodata))
            metadata = json.loads((destination / "metadata.json").read_text())
            self.assertIn("Nearest-neighbour", metadata["output_conventions"]["grid"])
            self.assertNotIn("native source grid", metadata["global_metadata"]["history"])
            with xr.open_dataset(root / "output" / "NetCDF" / "data.nc") as reopened:
                np.testing.assert_allclose(reopened.temperature, result.temperature, equal_nan=True)
                self.assertEqual(reopened.temperature.attrs["grid_mapping"], "spatial_ref")
                self.assertEqual(reopened.x.attrs["units"], "m")
                self.assertIn("3035", reopened.spatial_ref.attrs["crs_wkt"])
            header = (root / "output" / "CSV" / "data.csv").read_text().splitlines()[0]
            self.assertIn("x", header)
            self.assertIn("y", header)

    def test_projected_source_and_selection_with_another_projected_target(self):
        source = self.dataset.rename({"lat": "y", "lon": "x"}).assign_coords(
            x=[153000., 152000., 151000., 150000.], y=[440000., 441000., 442000.])
        source.attrs["crs"] = "EPSG:28992"
        original = source.copy(deep=True)
        self.config["selection"]["spatial_extent"] = {
            "crs": "EPSG:28992", "boundingbox": {
                "x_min": 150500, "y_min": 440500, "x_max": 152500, "y_max": 441500}}
        self.config["target"].update(crs="EPSG:3857", resolution=500)
        result = resample(source, self.config)
        # Locate source pixels from target centers independently of the warp implementation.
        xx, yy = np.meshgrid(result.x.values, result.y.values)
        sx, sy = transform_coordinates("EPSG:3857", "EPSG:28992", xx.ravel(), yy.ravel())
        columns = np.floor((np.asarray(sx) - 149500) / 1000).astype(int)
        rows = np.floor((442500 - np.asarray(sy)) / 1000).astype(int)
        valid = (columns >= 0) & (columns < 4) & (rows >= 0) & (rows < 3)
        sorted_source = source.sortby("x").sortby("y", ascending=False)
        for name in source.data_vars:
            for index in range(2):
                expected = np.full(xx.size, np.nan)
                values = sorted_source[name].isel(time=index).transpose("y", "x").values
                expected[valid] = values[rows[valid], columns[valid]]
                np.testing.assert_allclose(result[name].isel(time=index), expected.reshape(xx.shape), equal_nan=True)
        xr.testing.assert_identical(source, original)
        self.assertEqual(result.attrs["crs"], "EPSG:3857")

    def test_geographic_target_other_than_wgs84_exports_with_degree_units(self):
        self.config["target"].update(crs="EPSG:4258", resolution=0.1)
        result = resample(self.dataset, self.config)
        self.assertEqual(result.temperature.dims, ("time", "lat", "lon"))
        self.assertEqual(result.lon.attrs["units"], "degrees_east")
        self.assertEqual(result.lat.attrs["units"], "degrees_north")
        self.assertIn("0.1 degrees cells", result.attrs["grid_description"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for output_format in ("GeoTIFF", "NetCDF", "CSV"):
                config = copy.deepcopy(self.config)
                config["output"].update(format=output_format, run_name=output_format)
                export(result, config, root / "pipeline.yaml", {})
            with rasterio.open(root / "output" / "GeoTIFF" / "temperature_2022-01-01.tif") as raster:
                self.assertEqual(raster.crs.to_epsg(), 4258)
                np.testing.assert_allclose(raster.res, (0.1, 0.1))
                np.testing.assert_allclose(raster.xy(0, 0), [result.lon[0], result.lat[0]])
                np.testing.assert_allclose(raster.read(1), result.temperature.isel(time=0), equal_nan=True)
            with xr.open_dataset(root / "output" / "NetCDF" / "data.nc") as reopened:
                self.assertEqual(reopened.lon.attrs["units"], "degrees_east")
                np.testing.assert_allclose(reopened.temperature, result.temperature, equal_nan=True)

    def test_non_wgs84_geographic_source(self):
        source = self.dataset.copy(deep=True)
        source.attrs["crs"] = "EPSG:4258"
        result = resample(source, self.config)
        self.assertEqual(result.attrs["crs"], "EPSG:3035")
        self.assertTrue(np.isfinite(result.temperature).any())

    def test_projected_native_units_are_preserved_without_assuming_metres(self):
        source = self.dataset.rename({"lat": "y", "lon": "x"}).assign_coords(
            x=[903000., 902000., 901000., 900000.], y=[200000., 201000., 202000.])
        source.attrs["crs"] = "EPSG:2263"  # Native units are US survey feet.
        self.config["selection"]["spatial_extent"] = {
            "crs": "EPSG:2263", "boundingbox": {
                "x_min": 899500, "y_min": 199500, "x_max": 903500, "y_max": 202500}}
        self.config["target"].update(crs="EPSG:2263", resolution=1000, grid_origin=[500, 500])
        result = resample(source, self.config)
        expected = source.sortby("x").sortby("y", ascending=False)
        for name in source.data_vars:
            np.testing.assert_allclose(result[name], expected[name].transpose("time", "y", "x"), equal_nan=True)
        self.assertEqual(result.x.attrs["units"], "US survey foot")
        self.assertIn("1000 US survey foot cells", result.attrs["grid_description"])
        prepared = prepare_geotiff(result)
        self.assertEqual(prepared[1].to_epsg(), 2263)
        self.assertEqual(prepared[2].a, 1000)

    def test_exact_grid_edges_do_not_gain_rows_or_columns(self):
        target = {"crs": "EPSG:4258", "resolution": 0.1, "grid_origin": [0, 0]}
        extent = {"crs": "EPSG:4258", "boundingbox": {
            "x_min": 0.3, "y_min": 0.3, "x_max": 0.6, "y_max": 0.6}}
        _, geometry, width, height = prepare_target_grid(target, extent)
        self.assertEqual((width, height), (3, 3))
        self.assertAlmostEqual(geometry.c, 0.3)
        self.assertAlmostEqual(geometry.f, 0.6)

    def test_buffered_source_fills_target_without_changing_output_geometry(self):
        grid = prepare_target_grid(self.config["target"], self.config["selection"]["spatial_extent"])
        bounds = required_source_bounds(grid, "EPSG:4326", (0.1, 0.1))
        west, south, east, north = bounds
        source = xr.Dataset({"temperature": (("time", "lat", "lon"),
            np.ones((2, 14, 16)))}, coords={"time": self.dataset.time,
            "lon": 4.9 + np.arange(16) * 0.1, "lat": 51.3 + np.arange(14) * 0.1},
            attrs={"crs": "EPSG:4326"})
        source = source.sel(lon=slice(west, east), lat=slice(south, north))
        result = resample(source, self.config, target_grid=grid)
        np.testing.assert_allclose(result.temperature, 1.)
        self.assertEqual(result.temperature.shape[1:], (grid[3], grid[2]))
        self.assertEqual(prepare_geotiff(result)[2], grid[1])
        source.temperature.values[0, 3, 3] = np.nan
        result = resample(source, self.config, target_grid=grid)
        self.assertTrue(np.isnan(result.temperature.isel(time=0)).any())
        self.assertTrue(np.isfinite(result.temperature.isel(time=1)).all())

    def test_required_bounds_use_source_units_and_one_cell_margin(self):
        from rasterio.crs import CRS
        from rasterio.transform import from_origin
        grid = (CRS.from_epsg(28992), from_origin(150000, 450000, 5000, 5000), 2, 3)
        self.assertEqual(required_source_bounds(grid, "EPSG:28992", (100, 200)),
                         (149900, 434800, 160100, 450200))


if __name__ == "__main__":
    unittest.main()
