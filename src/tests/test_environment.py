"""Check explicit Conda validation without installing packages or downloading data."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import environment


class EnvironmentTests(unittest.TestCase):
    def manifest(self, directory, dependencies):
        path = Path(directory) / "environment.yml"
        path.write_text("name: cafamore\ndependencies:\n" + dependencies, encoding="utf-8")
        return path

    def test_wrong_environment_stops_every_action_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(environment, "is_cafamore_environment", return_value=False):
                for action in ("plan", "setup", "download", "export"):
                    with self.subTest(action=action), self.assertRaisesRegex(RuntimeError, "conda activate cafamore"):
                        environment.bootstrap(action, Path(directory) / "pipeline.py", [action])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_missing_yaml_gives_manual_update_instructions(self):
        with patch.object(environment, "is_cafamore_environment", return_value=True), \
                patch.object(environment, "missing_requirements", return_value=["PyYAML"]):
            with self.assertRaisesRegex(RuntimeError, "conda env update"):
                environment.bootstrap("setup", Path("pipeline.py"), ["setup"], allow_install=True)

    def test_active_environment_is_checked_for_every_action(self):
        script = Path(environment.__file__).with_name("pipeline.py")
        with patch.object(environment, "is_cafamore_environment", return_value=True), \
                patch.object(environment, "missing_requirements", return_value=[]), \
                patch.object(environment, "check_environment") as check:
            for action in ("plan", "setup", "download", "export"):
                self.assertIsNone(environment.bootstrap(action, script, [action]))
            self.assertEqual(check.call_count, 4)
            check.assert_called_with(script.with_name("environment.yml"))

    def test_manifest_versions_and_unpinned_packages_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.manifest(directory, "  - python=3.12\n  - pip\n  - pip:\n      - example==1.2.3\n")
            with patch.object(environment.sys, "version_info", (3, 12, 9)), \
                    patch.object(environment.importlib.metadata, "version", side_effect=lambda name: {
                        "pip": "25.0", "example": "1.2.3"}[name]):
                declared, versions = environment.check_environment(path)
            self.assertIn("example", declared)
            self.assertEqual(versions["python"], "3.12.9")

    def test_missing_and_mismatched_packages_are_reported_together(self):
        def version(name):
            if name == "missing":
                raise environment.importlib.metadata.PackageNotFoundError(name)
            return "1.0"
        with tempfile.TemporaryDirectory() as directory:
            path = self.manifest(directory, "  - python=3.12\n  - pip:\n      - missing==2.0\n      - outdated==2.0\n")
            with patch.object(environment.sys, "version_info", (3, 11, 9)), \
                    patch.object(environment.importlib.metadata, "version", side_effect=version):
                with self.assertRaises(RuntimeError) as raised:
                    environment.check_environment(path)
            message = str(raised.exception)
            for expected in ("Missing: missing", "Version mismatch: outdated", "Version mismatch: python",
                             "conda env update", "add it first"):
                self.assertIn(expected, message)

    def test_user_added_package_is_checked_without_a_code_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.manifest(directory, "  - pip:\n      - user-extension==4.5.6\n")
            with patch.object(environment.importlib.metadata, "version", return_value="4.5.6") as version:
                environment.check_environment(path)
            version.assert_called_once_with("user-extension")

    def test_invalid_specs_and_duplicate_packages_are_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            for dependencies in ("  - pip:\n      - example>=1.0\n", "  - example\n  - Example\n"):
                path = self.manifest(directory, dependencies)
                with self.subTest(dependencies=dependencies), self.assertRaises(ValueError):
                    environment.environment_requirements(path)

    def test_source_requirement_absent_from_manifest_is_reported(self):
        source = SimpleNamespace(requirements={"example-source": "example_source"})
        with patch.object(environment, "environment_requirements", return_value={
                environment.normalize_name(name): (name, None, True) for name in environment.COMMON_REQUIREMENTS}), \
                patch.object(environment, "missing_requirements", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "absent from src/environment.yml: example-source"):
                environment.ensure_requirements(source)

    def test_unavailable_source_import_is_reported_even_when_distribution_exists(self):
        source = SimpleNamespace(requirements={"example-source": "example_source"})
        with patch.object(environment, "environment_requirements", return_value={
                environment.normalize_name(name): (name, None, True)
                for name in (*environment.COMMON_REQUIREMENTS, "example-source")}), \
                patch.object(environment, "missing_requirements", return_value=["example-source"]):
            with self.assertRaisesRegex(RuntimeError, "Missing or unavailable packages: example-source"):
                environment.ensure_requirements(source, allow_install=True)

    def test_complete_source_reports_versions(self):
        source = SimpleNamespace(requirements={})
        with patch.object(environment, "missing_requirements", return_value=[]), \
                patch.object(environment.importlib.metadata, "version", return_value="1.0"):
            versions = environment.ensure_requirements(source)
        self.assertEqual(set(versions), set(environment.COMMON_REQUIREMENTS))

    def test_download_requirements_are_checked_only_for_download(self):
        source = SimpleNamespace(requirements={}, download_requirements={"example-s3": "example_s3"})
        with patch.object(environment, "missing_requirements", return_value=[]), \
                patch.object(environment.importlib.metadata, "version", return_value="1.0"), \
                patch.object(environment, "environment_requirements", return_value={
                    environment.normalize_name(name): None
                    for name in [*environment.COMMON_REQUIREMENTS, "example-s3"]}):
            self.assertNotIn("example-s3", environment.ensure_requirements(source))
            self.assertIn("example-s3", environment.ensure_requirements(source, download=True))

    def test_missing_requirements_checks_both_metadata_and_import(self):
        with patch.object(environment.importlib.metadata, "distribution"), \
                patch.object(environment.importlib.util, "find_spec", return_value=None):
            self.assertEqual(environment.missing_requirements({"example": "example"}), ["example"])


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
            with patch.object(environment.sys, "prefix", str(venv)):
                self.assertFalse(environment.is_cafamore_environment())


if __name__ == "__main__":
    unittest.main()
