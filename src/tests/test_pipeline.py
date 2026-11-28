"""Check target-grid planning before adapter access without downloads or exports."""

from contextlib import nullcontext
from datetime import date
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pipeline
from resample import prepare_target_grid


class PipelineGridTests(unittest.TestCase):
    def run_action(self, action, enabled, options=()):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.yaml"
            path.write_text("{}", encoding="utf-8")
            config = {
                "source": {"name": "synthetic"},
                "selection": {"spatial_extent": {"crs": "EPSG:4326", "boundingbox": {
                    "x_min": 5.2, "y_min": 51.6, "x_max": 6., "y_max": 52.4}}},
                "processing": {"spatial": {"enabled": enabled, "method": "nearest_neighbour"},
                    "unit_conversions": {"enabled": False}, "filter": {"enabled": False},
                    "corrections": {}, "soil_layers": {"enabled": False}},
                "target": {"crs": "EPSG:3035", "resolution": 5000,
                           "grid_origin": [0, 0], "reference_grid": None},
                "output": {"directory": "output", "run_name": "test", "format": "GeoTIFF"}}
            if not enabled:
                config["target"] = dict.fromkeys(config["target"])
            dataset = object()
            events = []
            source = SimpleNamespace(validate=Mock(), placeholders=Mock(return_value=[]),
                                     download=Mock(side_effect=lambda *a, **k: events.append("download")),
                                     open_dataset=Mock(side_effect=lambda *a, **k:
                                         (events.append("open"), nullcontext(dataset))[1]),
                                     provenance=Mock(return_value={}))
            def prepare(*args):
                events.append("grid")
                return prepare_target_grid(*args)
            with patch('sys.argv', ['pipeline.py', action, '--config', str(path), '--no-install', *options]), \
                    patch.object(pipeline, 'bootstrap', return_value=None), \
                    patch.object(pipeline, 'load_config', return_value=(config, date(2022, 1, 1), date(2022, 1, 2))), \
                    patch.object(pipeline, 'get_source', return_value=source), \
                    patch.object(pipeline, 'ensure_requirements'), \
                    patch.object(pipeline, 'prepare_target_grid', side_effect=prepare) as prepare_grid, \
                    patch.object(pipeline, 'transform', return_value=dataset), \
                    patch.object(pipeline, 'resample', return_value=dataset) as resample, \
                    patch.object(pipeline, 'export') as export:
                pipeline.main()
                adapter = source.download if action == "download" else source.open_dataset
                grid = adapter.call_args.kwargs["target_grid"]
                self.assertEqual(events, (["grid"] if enabled else []) +
                                 (["download"] if action == "download" else ["open"]))
                if enabled:
                    prepare_grid.assert_called_once()
                    self.assertEqual(grid, prepare_target_grid(config["target"], config["selection"]["spatial_extent"]))
                else:
                    prepare_grid.assert_not_called()
                    self.assertIsNone(grid)
                if action == "export":
                    self.assertIs(resample.call_args.kwargs["target_grid"], grid)
                    export.assert_called_once()
                    source.download.assert_not_called()
                else:
                    self.assertEqual(source.download.call_args.kwargs["replace_insufficient"],
                                     "--keep-existing" not in options)
                    resample.assert_not_called()
                    export.assert_not_called()

    def test_target_is_prepared_before_download_and_read_and_reused_for_resampling(self):
        for action in ("download", "export"):
            with self.subTest(action=action):
                self.run_action(action, enabled=True)

    def test_native_grid_processing_does_not_request_a_target_footprint(self):
        for action in ("download", "export"):
            with self.subTest(action=action):
                self.run_action(action, enabled=False)

    def test_keep_existing_disables_replacement(self):
        self.run_action("download", enabled=True, options=("--keep-existing",))

    def test_old_replacement_flag_remains_accepted(self):
        self.run_action("download", enabled=True, options=("--replace-insufficient",))

    def test_dry_run_is_passed_only_to_adapters_supporting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.yaml"
            path.write_text("{}", encoding="utf-8")
            config = {"source": {"name": "synthetic"},
                      "selection": {"spatial_extent": {"crs": "EPSG:3035", "boundingbox": {
                          "x_min": 4000000, "y_min": 3000000, "x_max": 4100000, "y_max": 3100000}}},
                      "processing": {"spatial": {"enabled": True, "method": "nearest_neighbour"},
                                     "unit_conversions": {"enabled": False}, "filter": {"enabled": False},
                                     "corrections": {}, "soil_layers": {"enabled": False}},
                      "target": {"crs": "EPSG:3035", "resolution": 5000, "grid_origin": [0, 0],
                                 "reference_grid": None},
                      "output": {"directory": "output", "run_name": "test", "format": "NetCDF"}}
            calls = []

            def with_dry_run(config, path, target_grid=None, replace_insufficient=True, dry_run=False):
                calls.append(dry_run)

            def without_dry_run(config, path, target_grid=None, replace_insufficient=True):
                calls.append("plain")

            def run(download, *options):
                source = SimpleNamespace(validate=Mock(), placeholders=Mock(return_value=[]),
                                         download=download)
                with patch('sys.argv', ['pipeline.py', *options, '--config', str(path)]), \
                        patch.object(pipeline, 'bootstrap', return_value=None), \
                        patch.object(pipeline, 'load_config', return_value=(config, date(2022, 1, 1), date(2022, 1, 2))), \
                        patch.object(pipeline, 'get_source', return_value=source), \
                        patch.object(pipeline, 'ensure_requirements'):
                    pipeline.main()

            run(with_dry_run, "download", "--dry-run")
            run(with_dry_run, "download")
            run(without_dry_run, "download")
            self.assertEqual(calls, [True, False, "plain"])
            for download, options in ((without_dry_run, ("download", "--dry-run")),
                                      (with_dry_run, ("export", "--dry-run"))):
                with self.subTest(options=options), self.assertRaises(SystemExit), \
                        patch('sys.stderr', new_callable=lambda: __import__("io").StringIO()) as stderr:
                    run(download, *options)
                self.assertIn("--dry-run" if options[0] == "export" else "does not support", stderr.getvalue())


class PipelineAggregationTests(unittest.TestCase):
    """Aggregation replaces resampling and needs the target grid with spatial disabled."""

    def run_export(self, tiled):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.yaml"
            path.write_text("{}", encoding="utf-8")
            config = {
                "source": {"name": "synthetic"},
                "selection": {"spatial_extent": {"crs": "EPSG:3035", "boundingbox": {
                    "x_min": 4000000, "y_min": 3000000, "x_max": 4100000, "y_max": 3100000}},
                    "variables": ["crop_type"]},
                "processing": {"spatial": {"enabled": False, "method": "nearest_neighbour"},
                               "aggregate": {"enabled": True, "method": "class_fraction"},
                               "unit_conversions": {"enabled": False}, "filter": {"enabled": False},
                               "corrections": {}, "soil_layers": {"enabled": False}},
                "target": {"crs": "EPSG:3035", "resolution": 10000,
                           "grid_origin": [0, 0], "reference_grid": None},
                "output": {"directory": "output", "run_name": "test", "format": "NetCDF"}}
            dataset, aggregated = object(), object()
            source = SimpleNamespace(validate=Mock(), placeholders=Mock(return_value=[]),
                                     open_dataset=Mock(return_value=nullcontext(dataset)),
                                     provenance=Mock(return_value={}), tiled=tiled,
                                     variable_info=Mock())
            with patch('sys.argv', ['pipeline.py', 'export', '--config', str(path)]), \
                    patch.object(pipeline, 'bootstrap', return_value=None), \
                    patch.object(pipeline, 'load_config', return_value=(config, date(2021, 1, 1), date(2021, 12, 31))), \
                    patch.object(pipeline, 'get_source', return_value=source), \
                    patch.object(pipeline, 'ensure_requirements'), \
                    patch.object(pipeline, 'transform', return_value=dataset) as transform, \
                    patch.object(pipeline, 'temporal_resample', return_value=dataset) as temporal, \
                    patch.object(pipeline, 'aggregate', return_value=aggregated) as tiles, \
                    patch.object(pipeline, 'aggregate_dataset', return_value=aggregated) as in_memory, \
                    patch.object(pipeline, 'resample') as resample, \
                    patch.object(pipeline, 'export') as export:
                pipeline.main()
            grid = prepare_target_grid(config["target"], config["selection"]["spatial_extent"])
            resample.assert_not_called()
            self.assertIs(export.call_args.args[0], aggregated)
            if tiled:
                self.assertEqual(tiles.call_args.args[3], grid)
                source.open_dataset.assert_not_called()
                transform.assert_not_called()
                in_memory.assert_not_called()
            else:
                self.assertEqual(source.open_dataset.call_args.kwargs["target_grid"], grid)
                temporal.assert_called_once()
                self.assertEqual(in_memory.call_args.args[2], grid)
                self.assertIs(in_memory.call_args.args[3], source.variable_info)
                tiles.assert_not_called()

    def test_tiled_source_is_aggregated_from_tiles(self):
        self.run_export(tiled=True)

    def test_regular_source_is_aggregated_after_transform_and_temporal_steps(self):
        self.run_export(tiled=False)


if __name__ == "__main__":
    unittest.main()
