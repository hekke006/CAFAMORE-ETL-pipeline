"""Tests of the HRL VLCC adapter (no network, no GDAL needed)."""

import importlib.util
from pathlib import Path
import sys
import contextlib
import io
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("hrl_vlcc", ROOT / "sources" / "hrl_vlcc.py")
hrl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hrl)

KEY = ("CLMS/bio-geophysical/crop_types/clms_vlcc_crop-types_europe_10m_yearly_v1/2021/01/01/"
       "CLMS_HRLVLCC_CTY_S2021_R10m_E40N30_03035_V01_R00")
CONF_KEY = KEY.replace("clms_vlcc_crop-types_europe", "clms_vlcc_crop-types-confidence-layer_europe") \
              .replace("_CTY_", "_CTYCL_")


def grid(x=4000000, y=3200000, width=10, height=10, resolution=10000):
    """Target grid stand-in: only to_epsg and the affine coefficients are used."""
    return (SimpleNamespace(to_epsg=lambda: 3035),
            SimpleNamespace(a=resolution, c=x, e=-resolution, f=y), width, height)


def config(root, types=("value", "uncertainty"), extent=None, **download):
    extent = extent or {"name": "test", "crs": "EPSG:3035", "boundingbox": {
        "x_min": 4000000, "y_min": 3100000, "x_max": 4100000, "y_max": 3200000}}
    return {"source": {"name": "hrl_vlcc", "settings": {"root": str(root), "download": download}},
            "selection": {"variables": ["crop_type"], "types": list(types), "spatial_extent": extent,
                          "period": {"start_date": "2021-01-01", "end_date": "2021-12-31"}},
            "processing": {"aggregate": {"enabled": True}, "unit_conversions": {"enabled": False},
                           "temporal": {"enabled": False}}}


class FakeS3:
    """Minimal boto3 client: list_objects_v2 paginator and download_file."""

    def __init__(self, objects):
        self.objects, self.downloads = objects, []

    def get_paginator(self, name):
        objects = self.objects

        class Paginator:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k, "Size": len(v)} for k, v in objects.items() if k.startswith(Prefix)]}
        return Paginator()

    def download_file(self, bucket, key, filename):
        self.downloads.append(key)
        Path(filename).write_bytes(self.objects[key])


class KeyTests(unittest.TestCase):
    def test_validate_rejects_steps_skipped_for_tiles(self):
        with tempfile.TemporaryDirectory() as root:
            hrl.validate(config(root))
            for section in ("unit_conversions", "temporal"):
                broken = config(root)
                broken["processing"][section]["enabled"] = True
                with self.subTest(section=section), self.assertRaisesRegex(ValueError, section):
                    hrl.validate(broken)
            broken = config(root)
            broken["processing"]["aggregate"]["enabled"] = False
            with self.assertRaisesRegex(ValueError, "aggregate"):
                hrl.validate(broken)

    def test_default_root_is_local_data_folder(self):
        cfg = config("unused")
        del cfg["source"]["settings"]["root"]
        hrl.validate(cfg)
        path = Path("/project/src/pipeline.yaml").resolve()
        expected_root = path.parent / "data" / "hrl"
        self.assertEqual(hrl.data_root(cfg, path), expected_root)
        self.assertEqual(hrl.product_dir(hrl.data_root(cfg, path), hrl.SECONDARY_TYPE_DIR),
                         expected_root / "cropping_patterns" / hrl.SECONDARY_TYPE_DIR)

    def test_variables_and_legends(self):
        for name, info in hrl.VARIABLES.items():
            for product in info["products"].values():
                self.assertIn(product, hrl.PRODUCTS, name)
        legend = {entry["code"]: entry for entry in hrl.variable_info("secondary_crop_type")["legend"]}
        self.assertEqual(sorted(code for code, entry in legend.items() if not entry["background"]),
                         [1, 2, 3, 4, 65526, 65530])
        self.assertEqual(sorted(code for code, entry in legend.items() if entry.get("excluded")),
                         [65527, 65531, 65532, 65533])
        self.assertNotIn(65534, legend)
        self.assertNotIn(65535, legend)
        self.assertEqual(hrl.variable_info("main_crop_emergence")["stratify_by"], "crop_type")

    def test_parse_key(self):
        parsed = hrl.parse_key(hrl.to_key("s3://eodata/" + KEY))
        self.assertEqual(parsed["product"], hrl.CROP_TYPE_DIR)
        self.assertEqual((parsed["year"], parsed["tile"]), (2021, "E40N30"))
        self.assertTrue(parsed["folder"].startswith("CLMS_HRLVLCC_CTY_S2021"))
        self.assertIsNone(hrl.parse_key("CLMS/other_product/2021/X_E40N30_03035_"))
        key = ("CLMS/landcover_landuse/cropping_patterns/" + hrl.SECONDARY_TYPE_DIR + "/2017/01/01/"
               "CLMS_HRLVLCC_CPSCT_S2017_R10m_E36N30_03035_V01_R00")
        parsed = hrl.parse_key(hrl.to_key("s3://eodata/" + key))
        self.assertEqual((parsed["product"], parsed["year"], parsed["tile"]),
                         (hrl.SECONDARY_TYPE_DIR, 2017, "E36N30"))

    def test_intersection(self):
        bounds = hrl.grid_bounds_3035(grid())  # 4000-4100 km E, 3100-3200 km N
        self.assertTrue(hrl.intersects("X_E40N31_03035_", bounds))
        self.assertFalse(hrl.intersects("X_E40N30_03035_", bounds))  # touches the edge only
        self.assertFalse(hrl.intersects("X_E41N31_03035_", bounds))


class TileTests(unittest.TestCase):
    def test_list_tiles_pairs_confidence_by_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for product, kind in ((hrl.CROP_TYPE_DIR, "CTY"), (hrl.CONFIDENCE_DIR, "CTYCL")):
                for tile in ("E40N31", "E41N31", "E40N29"):
                    folder = hrl.product_dir(root, product) / "2021" / f"CLMS_HRLVLCC_{kind}_S2021_R10m_{tile}_03035_V01_R00"
                    folder.mkdir(parents=True)
                    (folder / f"{folder.name}.tif").touch()
                    (folder / "quicklook.tif").touch()  # ignored: not named after the folder
            tiles = hrl.list_tiles(config(root), root / "pipeline.yaml", grid(width=20))
            self.assertEqual(sorted(t["tile"] for t in tiles), ["E40N31", "E41N31"])
            for tile in tiles:
                self.assertIn("_CTYCL_", tile["uncertainty"])
                self.assertIn(tile["tile"], tile["uncertainty"])

    def test_list_tiles_respects_tile_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tile in ("E40N31", "E41N31"):
                folder = (hrl.product_dir(root, hrl.CROP_TYPE_DIR) / "2021"
                          / f"CLMS_HRLVLCC_CTY_S2021_R10m_{tile}_03035_V01_R00")
                folder.mkdir(parents=True)
                (folder / f"{folder.name}.tif").touch()
            cfg = config(root, ("value",), extent={"name": "t", "tiles": ["E41N31"]})
            tiles = hrl.list_tiles(cfg, root / "pipeline.yaml", grid(width=20))
            self.assertEqual([tile["tile"] for tile in tiles], ["E41N31"])

    def test_emergence_tiles_come_with_their_crop_type_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config(root, ("value",))
            cfg["selection"]["variables"] = ["crop_type", "main_crop_emergence"]
            with self.assertRaisesRegex(ValueError, "requires categorical data; main_crop_emergence is date"):
                hrl.validate(cfg)
            cfg["processing"]["aggregate"]["method"] = {"crop_type": "class_fraction",
                                                        "main_crop_emergence": "date_statistics"}
            hrl.validate(cfg)
            for product, kind, tiles in ((hrl.MAIN_EMERGENCE_DIR, "CPMCE", ("E40N31", "E41N31")),
                                         (hrl.CROP_TYPE_DIR, "CTY", ("E40N31",))):
                for tile in tiles:
                    folder = hrl.product_dir(root, product) / "2021" / f"CLMS_HRLVLCC_{kind}_S2021_R10m_{tile}_03035_V01_R00"
                    folder.mkdir(parents=True)
                    (folder / f"{folder.name}.tif").touch()
            emergence_only = config(root, ("value",))
            emergence_only["selection"]["variables"] = ["main_crop_emergence"]
            tiles = hrl.list_tiles(emergence_only, root / "pipeline.yaml", grid())
            self.assertEqual(len(tiles), 1)
            self.assertIn("_CTY_S2021_R10m_E40N31_", tiles[0]["strata"])
            with self.assertRaisesRegex(FileNotFoundError, "needs the crop_type tile"):
                hrl.list_tiles(emergence_only, root / "pipeline.yaml", grid(width=20))
            self.assertEqual(hrl.wanted_products(emergence_only), {hrl.MAIN_EMERGENCE_DIR, hrl.CROP_TYPE_DIR})

    def test_missing_year_directory_explains_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "pipeline.py download"):
                hrl.list_tiles(config(tmp), Path(tmp) / "pipeline.yaml", grid())


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        keys = [KEY.replace("E40N30", tile) for tile in ("E40N31", "E50N31")]
        keys += [CONF_KEY.replace("E40N30", "E40N31"), KEY.replace("2021", "2019").replace("E40N30", "E40N31"),
                 KEY.replace("E40N30", "E40N31").replace("03035", "03031")]
        (self.root / "list.csv").write_text("id;s3_path;content_length\n"
                                            + "".join(f"{i};/eodata/{k};{2_000_000 + i}\n" for i, k in enumerate(keys)))
        self.objects = {f"{k}/{Path(k).name}.tif": b"data" for k in keys}
        self.objects[f"{keys[0]}/{Path(keys[0]).name}.json"] = b"{}"
        self.path = self.root / "pipeline.yaml"
        self.s3_client = hrl.s3_client

    def tearDown(self):
        hrl.s3_client = self.s3_client
        self.tmp.cleanup()

    def test_selects_area_year_epsg_and_types(self):
        jobs = hrl.download_jobs(config(self.root, tile_lists=["list.csv"]), self.path, grid())
        self.assertEqual(len(jobs), 2)  # E40N31 value + confidence; E50N31, 2019, 03031 skipped
        jobs = hrl.download_jobs(config(self.root, ("value",), tile_lists=["list.csv"]), self.path, grid())
        self.assertEqual([job["product"] for job in jobs.values()], [hrl.CROP_TYPE_DIR])

    def test_download_writes_adapter_layout_and_skips_complete_files(self):
        client = FakeS3(self.objects)
        hrl.s3_client = lambda config, path: client
        cfg = config(self.root, tile_lists=["list.csv"], workers=2)
        hrl.download(cfg, self.path, grid())
        self.assertEqual(len(client.downloads), 2)  # two GeoTIFFs; the JSON sidecar is not wanted
        tiles = hrl.list_tiles(cfg, self.path, grid())
        self.assertEqual(len(tiles), 1)
        self.assertIsNotNone(tiles[0]["uncertainty"])
        client.downloads.clear()
        hrl.download(cfg, self.path, grid())
        self.assertEqual(client.downloads, [])

    def test_keep_existing_refuses_to_replace_different_file(self):
        client = FakeS3(self.objects)
        hrl.s3_client = lambda config, path: client
        cfg = config(self.root, ("value",), tile_lists=["list.csv"])
        hrl.download(cfg, self.path, grid())
        target = next(hrl.product_dir(self.root, hrl.CROP_TYPE_DIR).rglob("*.tif"))
        target.write_bytes(b"truncated-and-different")
        with self.assertRaisesRegex(RuntimeError, "keep-existing"):
            hrl.download(cfg, self.path, grid(), replace_insufficient=False)
        hrl.download(cfg, self.path, grid(), replace_insufficient=True)
        self.assertEqual(target.read_bytes(), b"data")

    def test_all_files_can_be_requested(self):
        client = FakeS3(self.objects)
        hrl.s3_client = lambda config, path: client
        hrl.download(config(self.root, ("value",), tile_lists=["list.csv"], files="all"), self.path, grid())
        self.assertEqual(sorted(Path(key).suffix for key in client.downloads), [".json", ".tif"])

    def test_dry_run_reports_without_credentials_or_network(self):
        def no_client(config, path):
            raise AssertionError("dry run must not contact S3")
        hrl.s3_client = no_client
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            hrl.download(config(self.root, tile_lists=["list.csv"]), self.path, grid(), dry_run=True)
        text = output.getvalue()
        self.assertRegex(text, r"crop_type +2021: +1 tiles, +0 already present, 2\.0 MB to download")
        self.assertIn("crop_type (uncertainty) 2021", text)
        self.assertIn("Total: 2 tiles, about 4.0 MB", text)
        self.assertFalse(any(self.root.rglob("*.tif")))

    def test_tile_selection_restricts_jobs_and_reports_absent_tiles(self):
        extent = {"name": "tiles", "tiles": ["E40N31", "E45N31"]}
        cfg = config(self.root, ("value",), extent=extent, tile_lists=["list.csv"])
        wide = grid(width=60)  # covers E40N31 ... E99N31, including E50N31
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            jobs = hrl.download_jobs(cfg, self.path, wide)
        self.assertEqual([job["tile"] for job in jobs.values()], ["E40N31"])
        self.assertIn("no crop_type 2021 tile for E45N31", output.getvalue())

    def test_shipped_tile_list_is_used_by_default(self):
        with patch.object(hrl, "TILE_LIST_DIR", self.root):
            with self.assertRaisesRegex(FileNotFoundError, hrl.CROP_TYPE_DIR + "_cog.csv"):
                hrl.download_jobs(config(self.root, ("value",)), self.path, grid())
            (self.root / "list.csv").rename(self.root / f"{hrl.CROP_TYPE_DIR}_cog.csv")
            jobs = hrl.download_jobs(config(self.root, ("value",)), self.path, grid())
        self.assertEqual(len(jobs), 1)

    def test_credentials_file_lookup(self):
        cfg = config(self.root, credentials="keys/s3.cfg")
        self.assertEqual(hrl.credentials_file(cfg, self.path), [self.root / "keys" / "s3.cfg"])
        defaults = hrl.credentials_file(config(self.root), self.path)
        self.assertEqual(defaults, [ROOT.parent / ".s3cfg", Path.home() / ".s3cfg"])
        (self.root / "keys").mkdir()
        (self.root / "keys" / "s3.cfg").write_text("[default]\naccess_key = \n")
        with patch.dict("os.environ", {"AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "No CDSE S3 credentials"):
                hrl.s3_client(cfg, self.path)

    def test_missing_tiles_in_lists_are_reported(self):
        with self.assertRaisesRegex(ValueError, "no tiles for"):
            hrl.download_jobs(config(self.root, tile_lists=["list.csv"]), self.path, grid(x=1000000))


if __name__ == "__main__":
    unittest.main()
