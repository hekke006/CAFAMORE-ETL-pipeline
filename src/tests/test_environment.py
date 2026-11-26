"""Check isolated setup and source-specific dependency selection without installing."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import environment


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        # Keep fallback tests independent of the interpreter running this suite.
        active = patch.object(environment, "is_cafamore_environment", return_value=False)
        active.start()
        self.addCleanup(active.stop)

    def test_active_cafamore_is_used_without_subprocess_delegation(self):
        script = Path(environment.__file__).with_name("pipeline.py")
        with patch.object(environment, "is_cafamore_environment", return_value=True), \
                patch.object(environment, "missing_requirements", return_value=[]), \
                patch.object(environment.subprocess, "run") as run:
            for action in ("plan", "setup", "download", "export"):
                self.assertIsNone(environment.bootstrap(action, script, [action]))
            run.assert_not_called()

    def test_active_cafamore_plan_never_installs_missing_yaml(self):
        script = Path(environment.__file__).with_name("pipeline.py")
        with patch.object(environment, "is_cafamore_environment", return_value=True), \
                patch.object(environment, "missing_requirements", return_value=["PyYAML"]), \
                patch.object(environment, "install_missing") as install:
            with self.assertRaisesRegex(RuntimeError, "setup"):
                environment.bootstrap("plan", script, ["plan"])
            with self.assertRaisesRegex(RuntimeError, "setup"):
                environment.bootstrap("setup", script, ["setup"], allow_install=False)
            install.assert_not_called()

    def test_cafamore_dependencies_are_installed_in_current_interpreter(self):
        source = SimpleNamespace(requirements={"example-source": "example_source"})
        with patch.object(environment, "is_cafamore_environment", return_value=True), \
                patch.object(environment, "missing_requirements", side_effect=[["example-source"], []]), \
                patch.object(environment, "install_missing") as install, \
                patch.object(environment.importlib.metadata, "version", return_value="1.0"), \
                patch.object(environment.subprocess, "run"):
            environment.ensure_requirements(source)
        install.assert_called_once_with(environment.sys.executable, ["example-source"])

    def test_plan_never_creates_or_installs(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "pipeline.py"
            with patch.object(environment, "missing_requirements", return_value=["PyYAML"]), \
                    patch.object(environment.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "setup"):
                    environment.bootstrap("plan", script, ["plan"])
                run.assert_not_called()
            self.assertFalse((script.parent / ".pipeline-venv").exists())

    def test_no_install_never_creates_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "pipeline.py"
            with patch.object(environment.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "environment is missing"):
                    environment.bootstrap("export", script, ["export"], allow_install=False)
                run.assert_not_called()

    def test_existing_environment_is_reused_without_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "pipeline.py"
            root = script.parent / ".pipeline-venv"
            python = root / ("Scripts/python.exe" if environment.os.name == "nt" else "bin/python")
            python.parent.mkdir(parents=True)
            python.touch()
            (root / "pyvenv.cfg").touch()
            with patch.object(environment.subprocess, "run", return_value=SimpleNamespace(returncode=7)) as run:
                code = environment.bootstrap("plan", script, ["plan"])
            self.assertEqual(code, 7)
            self.assertEqual(run.call_args.args[0], [str(python), str(script), "plan"])
            self.assertEqual(run.call_args.kwargs["env"]["VIRTUAL_ENV"], str(root))
            self.assertTrue(run.call_args.kwargs["env"]["PATH"].startswith(str(python.parent)))

    def test_installation_is_restricted_to_project_environment(self):
        source = SimpleNamespace(requirements={"example-source": "example_source"})
        with patch.object(environment.sys, "prefix", str(Path(environment.__file__).resolve().parent / "external-test-env")), \
                patch.object(environment, "missing_requirements", return_value=["example-source"]), \
                patch.object(environment, "install_missing") as install:
            with self.assertRaisesRegex(RuntimeError, "restricted"):
                environment.ensure_requirements(source)
            install.assert_not_called()

    def test_source_dependencies_are_selected_and_installed_once(self):
        source = SimpleNamespace(requirements={"example-source": "example_source"})
        root = Path(environment.__file__).resolve().parent / ".pipeline-venv"
        with patch.object(environment.sys, "prefix", str(root)), \
                patch.object(environment, "missing_requirements", side_effect=[["example-source"], []]) as missing, \
                patch.object(environment, "install_missing") as install, \
                patch.object(environment.importlib.metadata, "version", return_value="1.0"), \
                patch.object(environment.subprocess, "run") as run:
            versions = environment.ensure_requirements(source)
        self.assertIn("example-source", missing.call_args_list[0].args[0])
        self.assertNotIn("agera5tools", missing.call_args_list[0].args[0])
        install.assert_called_once_with(environment.sys.executable, ["example-source"])
        self.assertIn("example-source", versions)
        run.assert_called_once_with([environment.sys.executable, "-m", "pip", "check"], check=True)

    def test_complete_environment_requires_no_installation(self):
        source = SimpleNamespace(requirements={})
        with patch.object(environment, "missing_requirements", return_value=[]), \
                patch.object(environment.importlib.metadata, "version", return_value="1.0"), \
                patch.object(environment, "install_missing") as install, \
                patch.object(environment.subprocess, "run") as run:
            environment.ensure_requirements(source)
        install.assert_not_called()
        run.assert_not_called()

    def test_no_install_reports_missing_packages(self):
        source = SimpleNamespace(requirements={})
        with patch.object(environment, "missing_requirements", return_value=["xarray"]), \
                patch.object(environment, "install_missing") as install:
            with self.assertRaisesRegex(RuntimeError, "xarray"):
                environment.ensure_requirements(source, allow_install=False)
            install.assert_not_called()

    def test_rasterio_is_required_for_crs_validation_in_every_format(self):
        source = SimpleNamespace(requirements={})
        for output_format in ("CSV", "NetCDF", "GeoTIFF"):
            with self.subTest(output_format=output_format), \
                    patch.object(environment, "missing_requirements", return_value=[]) as missing, \
                    patch.object(environment.importlib.metadata, "version", return_value="1.0"):
                environment.ensure_requirements(source, output_format=output_format)
                self.assertIn("rasterio", missing.call_args.args[0])

    def test_pip_command_does_not_request_upgrades(self):
        with patch.object(environment.subprocess, "run") as run:
            environment.install_missing("project-python", ["example-source"])
        command = run.call_args.args[0]
        self.assertEqual(command[:4], ["project-python", "-m", "pip", "install"])
        self.assertNotIn("--upgrade", command)

    def test_resampling_requires_rasterio_for_every_output_format(self):
        source = SimpleNamespace(requirements={})
        for output_format in ("CSV", "NetCDF", "GeoTIFF"):
            with self.subTest(output_format=output_format), \
                    patch.object(environment, "missing_requirements", return_value=[]) as missing, \
                    patch.object(environment.importlib.metadata, "version", return_value="1.0"):
                environment.ensure_requirements(source, output_format=output_format, resampling=True)
                self.assertIn("rasterio", missing.call_args.args[0])


class CondaDetectionTests(unittest.TestCase):
    def test_only_the_cafamore_conda_interpreter_is_recognized(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("cafamore", "base", "another-environment"):
                prefix = root / name
                (prefix / "conda-meta").mkdir(parents=True)
                with self.subTest(name=name), patch.object(environment.sys, "prefix", str(prefix)):
                    self.assertEqual(environment.is_cafamore_environment(), name == "cafamore")
            venv = root / "venv" / "cafamore"
            venv.mkdir(parents=True)
            with patch.object(environment.sys, "prefix", str(venv)), \
                    patch.dict(environment.os.environ, {"CONDA_DEFAULT_ENV": "cafamore"}):
                self.assertFalse(environment.is_cafamore_environment())


if __name__ == "__main__":
    unittest.main()
