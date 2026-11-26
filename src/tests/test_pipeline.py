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


if __name__ == "__main__":
    unittest.main()
