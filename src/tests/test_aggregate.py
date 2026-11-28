"""Tests of the aggregation engine.

The core tests use only NumPy (in-memory readers). End-to-end tests with GeoTIFF tiles
and xarray output run when rasterio and xarray are installed.
"""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import aggregate as agg  # noqa: E402

HAS_GEO = all(importlib.util.find_spec(name) for name in ("rasterio", "xarray", "pandas"))
LEGEND = [{"code": 0, "label": "No Cropland", "background": True},
          {"code": 10, "label": "Wheat", "background": False},
          {"code": 20, "label": "Maize", "background": False}]
CATEGORICAL = {"kind": "categorical", "legend": LEGEND, "foreground_name": "cropland",
               "uncertainty": {"name": "confidence", "valid_min": 0, "valid_max": 100,
                               "units": "%", "long_name": "confidence"}}
CONTINUOUS = {"kind": "continuous", "units": "g/kg", "long_name": "soil organic carbon"}


def options(**overrides):
    method = overrides.get("method", "class_fraction")
    return {**agg.COMMON_DEFAULTS, **agg.METHODS[method].OPTIONS, **overrides}


def run(reducer, readers_list, grid, workers=1, strip_rows=7):
    """Reduce several in-memory tiles and return merged planes."""
    tasks = [{"layers": readers, "grid": grid, "crs": None, "reducer": reducer,
              "strip_rows": strip_rows, "pixel": 10} for readers in readers_list]
    return agg.accumulate(tasks, reducer, (grid[4], grid[3]), workers, "test")


def split_tiles(array, left, top, pixel=10, cols=None, nodata=None, extra=None):
    """Split a mosaic into two side-by-side in-memory tiles at column `cols`."""
    cols = cols or array.shape[1] // 2
    parts = []
    for c0, c1 in ((0, cols), (cols, array.shape[1])):
        readers = {"value": agg.ArrayReader(array[:, c0:c1], pixel, left + c0 * pixel, top, nodata)}
        if extra is not None:
            readers["uncertainty"] = agg.ArrayReader(extra[:, c0:c1], pixel, left + c0 * pixel, top)
        parts.append(readers)
    return parts


def brute_counts(codes, grid, pixel, left0, top0, legend_codes):
    left, top, res, width, height = grid
    counts = np.zeros((height, width, len(legend_codes)), dtype=int)
    for r in range(codes.shape[0]):
        for c in range(codes.shape[1]):
            x, y = left0 + (c + 0.5) * pixel, top0 - (r + 0.5) * pixel
            col, row = int(np.floor((x - left) / res)), int(np.floor((top - y) / res))
            if 0 <= col < width and 0 <= row < height and codes[r, c] in legend_codes:
                counts[row, col, legend_codes.index(codes[r, c])] += 1
    return counts


class CellIndexTests(unittest.TestCase):
    def test_pixels_outside_grid_are_excluded(self):
        # Tile starts 25 m left of and 15 m above the grid: only centres inside are assigned.
        found = agg.cell_indices((10, -25, 115), (10, 10), (0, 100, 50, 1, 2))
        r0, r1, c0, c1, rows, cols = found
        self.assertEqual((c0, c1), (2, 7))   # x centres 0..40 m; -20 and -10 m are outside
        self.assertEqual((r0, r1), (1, 10))  # y centres 100..20 m; 110 m is outside
        self.assertTrue((cols == 0).all() and set(rows) == {0, 1})

    def test_no_overlap(self):
        self.assertIsNone(agg.cell_indices((10, 1000, 100), (5, 5), (0, 100, 50, 2, 2)))


class ClassFractionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.codes = rng.choice([0, 10, 20, 255, 7], size=(40, 60), p=[.4, .3, .2, .05, .05]).astype("uint16")
        self.conf = rng.integers(0, 256, size=self.codes.shape).astype("uint8")
        # 10 m pixels, 100 m cells, grid offset by one cell; the mosaic straddles cells and tiles.
        self.grid = (-100, 300, 100, 8, 5)

    def reducer(self, **kwargs):
        return agg.ClassFraction("crop_type", CATEGORICAL, options(**kwargs), {"value", "uncertainty"})

    def test_counts_match_brute_force_across_tile_edges(self):
        reducer = self.reducer()
        sums = run(reducer, split_tiles(self.codes, 0, 300, cols=27, nodata=255, extra=self.conf), self.grid)
        expected = brute_counts(self.codes, self.grid, 10, 0, 300, [0, 10, 20])
        np.testing.assert_array_equal(sums["counts"], expected)

    def test_parallel_equals_serial(self):
        parts = split_tiles(self.codes, 0, 300, cols=33, nodata=255, extra=self.conf)
        serial = run(self.reducer(), parts, self.grid, workers=1)
        parallel = run(self.reducer(), parts, self.grid, workers=2)
        for name in serial:
            np.testing.assert_array_equal(serial[name], parallel[name])

    def test_fractions_and_denominators(self):
        codes = np.array([[0, 10], [20, 255]], dtype="uint16")  # one 20 m cell, 4 pixels, 1 nodata
        grid = (0, 20, 20, 1, 1)
        for denominator, wheat in (("valid", 1 / 3), ("foreground", 1 / 2), ("cell", 1 / 4)):
            reducer = agg.ClassFraction("crop_type", CATEGORICAL, options(denominator=denominator), {"value"})
            sums = run(reducer, [{"value": agg.ArrayReader(codes, 10, 0, 20, 255)}], grid)
            layers = reducer.finalize(sums, 4)
            self.assertAlmostEqual(float(layers["fraction_wheat"][0][0, 0]), wheat, places=6)
            self.assertAlmostEqual(float(layers["valid_fraction"][0][0, 0]), 0.75, places=6)
            self.assertAlmostEqual(float(layers["cropland_fraction"][0][0, 0]), 2 / 3, places=6)
            self.assertEqual("fraction_no_cropland" in layers, denominator != "foreground")

    def test_excluded_codes_are_reported_but_left_out_of_fractions(self):
        legend = LEGEND + [{"code": 65531, "label": "Not enough observations", "excluded": True}]
        info = dict(CATEGORICAL, legend=legend)
        # One 20 m cell of 4 pixels: no cropland, wheat, excluded flag, unknown code (no data).
        codes = np.array([[0, 10], [65531, 65535]], dtype="uint16")
        for denominator, wheat in (("valid", 1 / 2), ("foreground", 1.), ("cell", 1 / 4)):
            reducer = agg.ClassFraction("crop_type", info, options(denominator=denominator), {"value"})
            sums = run(reducer, [{"value": agg.ArrayReader(codes, 10, 0, 20)}], (0, 20, 20, 1, 1))
            layers = reducer.finalize(sums, 4)
            self.assertAlmostEqual(float(layers["fraction_wheat"][0][0, 0]), wheat, places=6)
            self.assertAlmostEqual(float(layers["fraction_not_enough_observations"][0][0, 0]), 0.25, places=6)
            self.assertAlmostEqual(float(layers["valid_fraction"][0][0, 0]), 0.5, places=6)
            self.assertAlmostEqual(float(layers["cropland_fraction"][0][0, 0]), 0.5, places=6)
            self.assertEqual(int(layers["n_valid"][0][0, 0]), 2)

    def test_min_valid_fraction_masks_cells(self):
        codes = np.array([[10, 255], [255, 255]], dtype="uint16")
        reducer = agg.ClassFraction("crop_type", CATEGORICAL, options(min_valid_fraction=0.5), {"value"})
        sums = run(reducer, [{"value": agg.ArrayReader(codes, 10, 0, 20, 255)}], (0, 20, 20, 1, 1))
        layers = reducer.finalize(sums, 4)
        self.assertTrue(np.isnan(layers["fraction_wheat"][0][0, 0]))

    def test_confidence_mean_ignores_nodata(self):
        codes = np.array([[10, 10], [20, 0]], dtype="uint16")
        conf = np.array([[80, 255], [60, 90]], dtype="uint8")
        reducer = self.reducer()
        readers = {"value": agg.ArrayReader(codes, 10, 0, 20), "uncertainty": agg.ArrayReader(conf, 10, 0, 20)}
        layers = reducer.finalize(run(reducer, [readers], (0, 20, 20, 1, 1)), 4)
        self.assertAlmostEqual(float(layers["confidence_mean_wheat"][0][0, 0]), 80)
        self.assertAlmostEqual(float(layers["confidence_mean_cropland"][0][0, 0]), 70)

    def test_mismatched_layers_rejected(self):
        readers = {"value": agg.ArrayReader(self.codes, 10, 0, 300),
                   "uncertainty": agg.ArrayReader(self.conf[:, 1:], 10, 0, 300)}
        with self.assertRaises(ValueError):
            agg.reduce_layers(readers, self.reducer(), self.grid)

    def test_pixel_size_must_match_other_tiles(self):
        with self.assertRaises(ValueError):
            agg.reduce_layers({"value": agg.ArrayReader(self.codes, 20, 0, 300)}, self.reducer(),
                              self.grid, pixel=10)


class StatisticsTests(unittest.TestCase):
    def test_statistics_match_numpy(self):
        rng = np.random.default_rng(2)
        values = rng.normal(20, 5, size=(30, 40))
        values[rng.random(values.shape) < 0.1] = -9999
        values[0, 0] = np.nan
        stats = ["mean", "std", "min", "max", "sum"]
        reducer = agg.Statistics("soc", CONTINUOUS, options(method="statistics", statistics=stats), {"value"})
        grid = (0, 300, 100, 4, 3)  # 10 x 10 pixels per cell
        sums = run(reducer, split_tiles(values, 0, 300, cols=13, nodata=-9999), grid)
        layers = reducer.finalize(sums, 100)
        for row in range(3):
            for col in range(4):
                block = values[row * 10:(row + 1) * 10, col * 10:(col + 1) * 10]
                block = block[np.isfinite(block) & (block != -9999)]
                for stat, func in (("mean", np.mean), ("std", np.std), ("min", np.min),
                                   ("max", np.max), ("sum", np.sum)):
                    self.assertAlmostEqual(float(layers[f"soc_{stat}"][0][row, col]), float(func(block)),
                                           places=3, msg=f"{stat} {row} {col}")

    def test_empty_cells_are_nan(self):
        values = np.full((10, 10), np.nan)
        reducer = agg.Statistics("soc", CONTINUOUS, options(method="statistics"), {"value"})
        layers = reducer.finalize(run(reducer, [{"value": agg.ArrayReader(values, 10, 0, 100)}],
                                      (0, 100, 100, 1, 1)), 100)
        self.assertTrue(np.isnan(layers["soc_mean"][0][0, 0]))


class ConfigTests(unittest.TestCase):
    def config(self, **block):
        return {"processing": {"spatial": {"enabled": False}, "aggregate": {"enabled": True, **block}},
                "target": {"crs": "EPSG:3035", "reference_grid": None, "resolution": 1000, "grid_origin": [0, 0]}}

    def test_method_specific_options(self):
        settings = agg.settings(self.config(method="statistics", statistics=["mean", "std"]))
        self.assertEqual(settings["statistics"], ["mean", "std"])
        self.assertNotIn("denominator", settings)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio not installed")
    def test_validation(self):
        agg.validate_aggregation(self.config(method="statistics", statistics=["mean"]))
        for bad in ({"method": "median"}, {"method": "statistics", "denominator": "valid"},
                    {"method": "statistics", "statistics": ["median"]}, {"denominator": "all"}):
            with self.assertRaises(ValueError):
                agg.validate_aggregation(self.config(**bad))


@unittest.skipUnless(HAS_GEO, "rasterio, xarray and pandas are required")
class EndToEndTests(unittest.TestCase):
    """Aggregate real GeoTIFF tiles through a fake tiled source."""

    def setUp(self):
        import rasterio
        from rasterio.transform import from_origin

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        self.mosaic = rng.choice([0, 10, 20, 255], size=(200, 400)).astype("uint16")
        self.tiles = []
        for index, c0 in enumerate((0, 200)):
            path = root / f"tile{index}.tif"
            with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint16",
                               crs="EPSG:3035", transform=from_origin(4000000 + c0 * 10, 3002000, 10, 10),
                               nodata=255) as dst:
                dst.write(self.mosaic[:, c0:c0 + 200], 1)
            self.tiles.append({"year": 2021, "variable": "crop_type", "value": str(path), "uncertainty": None})

    def tearDown(self):
        self.tmp.cleanup()

    def test_tiled_source(self):
        from rasterio.crs import CRS
        from rasterio.transform import from_origin

        tiles = self.tiles

        class Source:
            tiled = True

            @staticmethod
            def variable_info(name):
                return CATEGORICAL

            @staticmethod
            def list_tiles(config, path, target_grid):
                return tiles

        config = {"selection": {"variables": ["crop_type"], "types": ["value"]},
                  "processing": {"aggregate": {"enabled": True, "workers": 2, "cell_codes": True}},
                  "target": {"crs": "EPSG:3035", "resolution": 1000, "grid_origin": [0, 0]}}
        target_grid = (CRS.from_epsg(3035), from_origin(4000000, 3002000, 1000, 1000), 4, 2)
        dataset = agg.aggregate(Source, config, Path("."), target_grid)
        expected = brute_counts(self.mosaic, (4000000, 3002000, 1000, 4, 2), 10, 4000000, 3002000, [0, 10, 20])
        valid = expected.sum(axis=2)
        np.testing.assert_allclose(dataset["crop_type_fraction_wheat"].values[0], expected[:, :, 1] / valid,
                                   rtol=1e-6)
        self.assertEqual(str(dataset["cellcode"].values[1, 0]), "1kmE4000N3000")

    def test_two_categorical_variables_keep_separate_prefixed_layers(self):
        from rasterio.crs import CRS
        from rasterio.transform import from_origin

        tiles = self.tiles + [dict(tile, variable="secondary_crop_type") for tile in self.tiles]

        class Source:
            tiled = True

            @staticmethod
            def variable_info(name):
                return CATEGORICAL

            @staticmethod
            def list_tiles(config, path, target_grid):
                return tiles

        config = {"selection": {"variables": ["crop_type", "secondary_crop_type"], "types": ["value"]},
                  "processing": {"aggregate": {"enabled": True}},
                  "target": {"crs": "EPSG:3035", "resolution": 1000, "grid_origin": [0, 0]}}
        target_grid = (CRS.from_epsg(3035), from_origin(4000000, 3002000, 1000, 1000), 4, 2)
        dataset = agg.aggregate(Source, config, Path("."), target_grid)
        for variable in ("crop_type", "secondary_crop_type"):
            for layer in ("valid_fraction", "n_valid", "cropland_fraction", "fraction_wheat"):
                self.assertIn(f"{variable}_{layer}", dataset)
        np.testing.assert_array_equal(dataset["crop_type_fraction_wheat"],
                                      dataset["secondary_crop_type_fraction_wheat"])


if __name__ == "__main__":
    unittest.main()
