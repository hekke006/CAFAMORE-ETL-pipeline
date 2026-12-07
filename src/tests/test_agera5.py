"""Check selection translation at the AgERA5 adapter boundary without downloads."""

import copy
import ast
from contextlib import contextmanager, nullcontext
from importlib.metadata import distribution
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
import xarray as xr
from rasterio.warp import transform as transform_coordinates

from sources import agera5
from resample import prepare_target_grid, resample


@contextmanager
def patched_agera5_modules(tools, util):
    """Replace only AgERA5 modules, preserving unrelated imports made by the tests."""
    modules = {"agera5tools": tools, "agera5tools.util": util}
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class AgERA5SelectionTests(unittest.TestCase):
    @staticmethod
    def boundingbox_class():
        # Load the installed class without importing agera5tools' config-reading initializer.
        filename = distribution("agera5tools").locate_file("agera5tools/util.py")
        module = ast.parse(filename.read_text(encoding="utf-8"))
        node = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "BoundingBox")
        namespace = {"CMD_MODE": False}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(filename), "exec"), namespace)
        return namespace["BoundingBox"]

    def setUp(self):
        self.config = {"selection": {
            "spatial_extent": {"name": "Test", "crs": "EPSG:4326", "boundingbox": {
                "x_min": 5.2, "y_min": 51.6, "x_max": 6., "y_max": 52.4}},
            "period": {"start_date": "2022-01-01", "end_date": "2022-01-02"},
            "variables": ["temperature"]},
            "source": {"settings": {"version": "2.0", "max_tries": 5, "concurrent_downloads": 2,
                                    "paths": {"netcdf": "data", "temporary": "tmp", "logs": "logs"}}}}

    def test_xy_and_legacy_selection_give_same_native_tool_config(self):
        original = copy.deepcopy(self.config)
        path = Path(__file__).resolve().parent / "pipeline.yml"
        expected = {"lon_min": 5.2, "lat_min": 51.6, "lon_max": 6., "lat_max": 52.4}
        native = agera5.tool_config(self.config, path)
        self.assertEqual(native["region"]["boundingbox"], expected)
        self.assertFalse(native["misc"]["kelvin_to_celsius"])
        self.assertEqual(self.config, original)
        self.config["selection"]["spatial_extent"]["boundingbox"] = expected
        self.assertEqual(agera5.tool_config(self.config, path)["region"], native["region"])

    def test_projected_selection_is_converted_to_a_covering_geographic_envelope(self):
        extent = self.config["selection"]["spatial_extent"]
        extent.update(crs="EPSG:28992", boundingbox={
            "x_min": 150000, "y_min": 440000, "x_max": 160000, "y_max": 450000})
        bbox = agera5.source_boundingbox(self.config)
        # Independently project samples along every edge and check the source envelope.
        edge = np.linspace(0, 1, 101)
        xx = np.concatenate([150000 + edge * 10000, 150000 + edge * 10000,
                             np.full(101, 150000), np.full(101, 160000)])
        yy = np.concatenate([np.full(101, 440000), np.full(101, 450000),
                             440000 + edge * 10000, 440000 + edge * 10000])
        lon, lat = transform_coordinates("EPSG:28992", "EPSG:4326", xx, yy)
        self.assertLessEqual(bbox["lon_min"], min(lon) + 1e-7)
        self.assertGreaterEqual(bbox["lon_max"], max(lon) - 1e-7)
        self.assertLessEqual(bbox["lat_min"], min(lat) + 1e-7)
        self.assertGreaterEqual(bbox["lat_max"], max(lat) - 1e-7)
        self.assertTrue(4 < bbox["lon_min"] < bbox["lon_max"] < 7)
        self.assertTrue(50 < bbox["lat_min"] < bbox["lat_max"] < 54)

    def target_grid(self):
        self.config["processing"] = {"spatial": {"enabled": True, "method": "nearest_neighbour"},
                                     "soil_layers": {"enabled": False}}
        self.config["target"] = {"crs": "EPSG:3035", "resolution": 5000,
                                 "grid_origin": [0, 0], "reference_grid": None}
        self.config["selection"]["types"] = ["value"]
        return prepare_target_grid(self.config["target"], self.config["selection"]["spatial_extent"])

    def source_dataset(self, wide=True, day="2022-01-01"):
        lon = 4.9 + np.arange(16) * 0.1 if wide else 5.3 + np.arange(8) * 0.1
        lat = 52.6 - np.arange(14) * 0.1 if wide else 52.3 - np.arange(8) * 0.1
        return xr.Dataset({"temperature": (("time", "lat", "lon"), np.ones((1, len(lat), len(lon))))},
                          coords={"time": np.array([day], dtype="datetime64[ns]"), "lat": lat, "lon": lon})

    def fake_tools(self):
        tools = ModuleType("agera5tools")
        util = ModuleType("agera5tools.util")
        util.BoundingBox = self.boundingbox_class()
        util.create_target_fname = lambda name, day, directory, version: Path(directory) / name / f"{day}.nc"
        return tools, util

    def test_small_selection_meets_real_tool_minimum_and_keeps_three_by_three_target(self):
        extent = self.config["selection"]["spatial_extent"]
        extent.update(crs="EPSG:3035", boundingbox={
            "x_min": 4015000, "y_min": 3210000, "x_max": 4030000, "y_max": 3225000})
        grid = self.target_grid()
        original = copy.deepcopy(self.config)
        bbox = agera5.source_boundingbox(self.config, grid)
        actual_box = self.boundingbox_class()(**bbox)
        self.assertAlmostEqual(actual_box.lon_max - actual_box.lon_min, 0.6)
        self.assertEqual((grid[2], grid[3]), (3, 3))
        self.assertEqual(self.config, original)
        native = agera5.tool_config(self.config, Path("pipeline.yml"), grid)
        self.boundingbox_class()(**native["region"]["boundingbox"])
        tools, util = self.fake_tools()
        tools.clip = lambda day, box: self.source_dataset(day=day.isoformat()).sel(
            lon=slice(box.lon_min, box.lon_max), lat=slice(box.lat_max, box.lat_min))
        with patched_agera5_modules(tools, util), \
                patch.object(agera5, "tool_environment", return_value=nullcontext()), \
                patch.object(agera5, "clip_dataset", side_effect=lambda day, box, *args: tools.clip(day, box)):
            with agera5.open_dataset(self.config, Path("pipeline.yml"), grid) as dataset:
                output = resample(dataset, self.config, grid)
                self.assertEqual(output.temperature.shape, (2, 3, 3))
                np.testing.assert_allclose(output.temperature, 1.)

    def test_minimum_source_width_preserves_required_area_near_longitude_limits(self):
        for west, east in ((5.5, 5.6), (5.5, 6.), (-180., -179.9), (179.9, 180.)):
            extent = self.config["selection"]["spatial_extent"]
            extent.update(crs="EPSG:4326", boundingbox={
                "x_min": west, "y_min": 51.9, "x_max": east, "y_max": 52.1})
            with self.subTest(west=west, east=east):
                bbox = agera5.source_boundingbox(self.config)
                box = self.boundingbox_class()(**bbox)
                self.assertLessEqual(box.lon_min, west)
                self.assertGreaterEqual(box.lon_max, east)
                self.assertEqual((box.lat_min, box.lat_max), (51.9, 52.1))

    def test_download_and_clip_request_cover_target_and_margin(self):
        grid = self.target_grid()
        bbox = agera5.source_boundingbox(self.config, grid)
        self.assertLess(bbox["lon_min"], 5.1)
        self.assertGreater(bbox["lon_max"], 6.1)
        self.assertLess(bbox["lat_min"], 51.5)
        self.assertGreater(bbox["lat_max"], 52.5)
        path = Path(__file__).resolve().parent / "pipeline.yml"
        self.assertEqual(agera5.tool_config(self.config, path, grid)["region"]["boundingbox"], bbox)
        tools, util = self.fake_tools()
        opened = []
        def clip(day, requested):
            opened.append(requested)
            return self.source_dataset(day=day.isoformat()).sel(
                lon=slice(requested.lon_min, requested.lon_max),
                lat=slice(requested.lat_max, requested.lat_min))
        tools.clip = clip
        with patched_agera5_modules(tools, util), \
                patch.object(agera5, "tool_environment", return_value=nullcontext()), \
                patch.object(agera5, "clip_dataset", side_effect=lambda day, box, *args: tools.clip(day, box)):
            with agera5.open_dataset(self.config, path, grid) as dataset:
                output = resample(dataset, self.config, grid)
                np.testing.assert_allclose(output.temperature, 1.)
                self.assertEqual(output.temperature.shape[1:], (grid[3], grid[2]))
        self.assertEqual(vars(opened[0]), bbox)

    def test_mixed_source_extents_are_sorted_before_clipping(self):
        tools, util = self.fake_tools()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            for name, lat, lon in (("temperature", [52.5, 52.4, 52.3, 52.2, 52.1, 52., 51.9, 51.8],
                                    [5., 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.]),
                                   ("rain", [52.1, 52., 51.9], [5.4, 5.5, 5.6, 5.7, 5.8, 5.9])):
                ds = xr.Dataset({name: (("time", "lat", "lon"), np.ones((1, len(lat), len(lon))))},
                                coords={"time": np.array(["2022-01-01"], dtype="datetime64[ns]"),
                                        "lat": lat, "lon": lon})
                filename = root / (name + ".nc")
                ds.to_netcdf(filename)
                files.append(filename)
            util.create_agera5_fnames = Mock(return_value=files)
            bbox = self.boundingbox_class()(lon_min=5.35, lon_max=5.95, lat_min=51.85, lat_max=52.15)
            with patched_agera5_modules(tools, util):
                with agera5.clip_dataset(None, bbox, self.config, root / "pipeline.yml") as result:
                    self.assertEqual(result.sizes["lat"], 3)
                    self.assertEqual(result.sizes["lon"], 6)
                    self.assertTrue((np.diff(result.lat.values) < 0).all())
                    np.testing.assert_allclose(result.temperature, 1.)
                    np.testing.assert_allclose(result.rain, 1.)

    def test_narrow_cached_source_fails_during_read(self):
        grid = self.target_grid()
        tools, util = self.fake_tools()
        dataset = self.source_dataset(wide=False)
        close = Mock()
        dataset.set_close(close)
        tools.clip = Mock(return_value=dataset)
        with patched_agera5_modules(tools, util), \
                patch.object(agera5, "tool_environment", return_value=nullcontext()), \
                patch.object(agera5, "clip_dataset", side_effect=lambda day, box, *args: tools.clip(day, box)):
            with self.assertRaisesRegex(ValueError, "Insufficient AgERA5 coverage"):
                with agera5.open_dataset(self.config, Path("pipeline.yml"), grid):
                    self.fail("An undersized source must not be yielded.")
        close.assert_called_once()

    def test_download_rejects_partial_or_undersized_caches_without_overwriting(self):
        grid = self.target_grid()
        tools, util = self.fake_tools()
        for complete in (False, True):
            with self.subTest(complete=complete), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / ("agera5tools.exe" if agera5.os.name == "nt" else "agera5tools")
                script.touch()
                (root / ".cdsapirc").write_text("synthetic credentials", encoding="utf-8")
                filename = root / "data" / "temperature" / "2022-01-01.nc"
                filename.parent.mkdir(parents=True)
                with self.source_dataset(wide=False) as dataset:
                    dataset.to_netcdf(filename)
                original = filename.read_bytes()
                if complete:
                    for day in range(2, 32):
                        (filename.parent / f"2022-01-{day:02}.nc").touch()
                with patched_agera5_modules(tools, util), \
                        patch.object(agera5, "tool_environment", return_value=nullcontext()), \
                        patch.object(agera5.sysconfig, "get_path", return_value=str(root)), \
                        patch.object(Path, "home", return_value=root), \
                        patch.object(agera5.subprocess, "run") as run:
                    with self.assertRaises((ValueError, FileExistsError)):
                        agera5.download(self.config, root / "pipeline.yml", grid, replace_insufficient=False)
                    run.assert_not_called()
                self.assertEqual(filename.read_bytes(), original)

    def test_new_download_is_checked_after_the_tool_finishes(self):
        grid = self.target_grid()
        tools, util = self.fake_tools()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / ("agera5tools.exe" if agera5.os.name == "nt" else "agera5tools")
            script.touch()
            (root / ".cdsapirc").write_text("synthetic credentials", encoding="utf-8")
            def download(*args, **kwargs):
                folder = root / "data" / "temperature"
                folder.mkdir(parents=True)
                for day in range(1, 32):
                    with self.source_dataset(day=f"2022-01-{day:02}") as dataset:
                        dataset.to_netcdf(folder / f"2022-01-{day:02}.nc")
            with patched_agera5_modules(tools, util), \
                    patch.object(agera5, "tool_environment", return_value=nullcontext()) as settings, \
                    patch.object(agera5.sysconfig, "get_path", return_value=str(root)), \
                    patch.object(Path, "home", return_value=root), \
                    patch.object(agera5.subprocess, "run", side_effect=download) as run:
                agera5.download(self.config, root / "pipeline.yml", grid, replace_insufficient=False)
                run.assert_called_once()
                settings.assert_called_once_with(self.config, root / "pipeline.yml", grid)

    def test_replacement_installs_wider_sources_only_after_validation(self):
        self.check_staged_replacement(valid=True)

    def test_download_dispatches_to_validated_replacement_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ("agera5tools.exe" if agera5.os.name == "nt" else "agera5tools")).touch()
            (root / ".cdsapirc").write_text("synthetic credentials", encoding="utf-8")
            grid = self.target_grid()
            with patch.object(agera5.sysconfig, "get_path", return_value=str(root)), \
                    patch.object(Path, "home", return_value=root), \
                    patch.object(agera5, "replace_insufficient_sources") as replace:
                agera5.download(self.config, root / "pipeline.yml", grid)
                replace.assert_called_once_with(self.config, root / "pipeline.yml", grid)

    def test_invalid_staged_download_preserves_all_original_files(self):
        self.check_staged_replacement(valid=False)

    def check_staged_replacement(self, valid):
        grid = self.target_grid()
        tools, util = self.fake_tools()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "data" / "temperature"
            folder.mkdir(parents=True)
            originals = []
            for day in (1, 2):
                filename = folder / f"2022-01-{day:02}.nc"
                with self.source_dataset(wide=False, day=f"2022-01-{day:02}") as dataset:
                    dataset.to_netcdf(filename)
                originals.append((filename, filename.read_bytes()))
            def staged_download(staged, path, target_grid, replace_insufficient):
                self.assertFalse(replace_insufficient)
                # Original files must still be intact when the network step starts.
                for filename, content in originals:
                    self.assertEqual(filename.read_bytes(), content)
                staged_folder = Path(staged["source"]["settings"]["paths"]["netcdf"]) / "temperature"
                staged_folder.mkdir(parents=True)
                for day in range(1, 32):
                    with self.source_dataset(wide=True, day=f"2022-01-{day:02}") as dataset:
                        if not valid and day == 31:
                            dataset = dataset.rename({"temperature": "wrong_variable"})
                        dataset.to_netcdf(staged_folder / f"2022-01-{day:02}.nc")
            with patched_agera5_modules(tools, util), \
                    patch.object(agera5, "tool_environment", return_value=nullcontext()), \
                    patch.object(agera5, "download", side_effect=staged_download):
                if valid:
                    agera5.replace_insufficient_sources(self.config, root / "pipeline.yml", grid)
                else:
                    with self.assertRaisesRegex(ValueError, "Unexpected variable or date"):
                        agera5.replace_insufficient_sources(self.config, root / "pipeline.yml", grid)
            if valid:
                self.assertEqual(len(list(folder.glob("*.nc"))), 31)
                for filename, content in originals:
                    self.assertNotEqual(filename.read_bytes(), content)
                    agera5.validate_cached_file(filename, grid)
            else:
                self.assertEqual(len(list(folder.glob("*.nc"))), 2)
                for filename, content in originals:
                    self.assertEqual(filename.read_bytes(), content)
            self.assertFalse(list(root.glob("agera5_download_*")))


if __name__ == "__main__":
    unittest.main()
