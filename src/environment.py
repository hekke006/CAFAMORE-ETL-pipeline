"""Use the cafamore Conda environment or the isolated project fallback."""

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


COMMON_REQUIREMENTS = {
    "PyYAML": "yaml",
    "xarray": "xarray",
    "pandas": "pandas",
    "netCDF4": "netCDF4",
    "rasterio": "rasterio",
}


def is_cafamore_environment():
    """Recognize the running Conda interpreter, not inherited activation variables."""
    prefix = Path(sys.prefix)
    return prefix.name.lower() == "cafamore" and (prefix / "conda-meta").is_dir()


def missing_requirements(requirements):
    """Check distribution metadata and import locations without importing adapters."""
    missing = []
    for package, module in requirements.items():
        try:
            importlib.metadata.distribution(package)
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, importlib.metadata.PackageNotFoundError):
            available = False
        if not available:
            missing.append(package)
    return missing


def install_missing(python, packages):
    """Install missing packages with pip in the specified project interpreter."""
    if packages:
        print("Installing required packages: " + ", ".join(packages), flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                        *packages], check=True)


def bootstrap(action, script, arguments, allow_install=True):
    """Use cafamore when active; otherwise retain the project-environment fallback.

    PyYAML and Rasterio are needed to read and validate the configured CRS and
    bounds. Other dependencies are resolved after configuration validation.
    Return a subprocess exit code when execution was delegated, otherwise None.
    """
    root = script.parent / ".pipeline-venv"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    in_project = Path(sys.prefix).resolve() == root.resolve()
    bootstrap_requirements = {"PyYAML": "yaml", "rasterio": "rasterio"}
    if in_project or is_cafamore_environment():
        missing = missing_requirements(bootstrap_requirements)
        if missing:
            if action == "plan" or not allow_install:
                raise RuntimeError("Missing packages: " + ", ".join(missing)
                                   + ". Run: python pipeline.py setup")
            install_missing(sys.executable, missing)
            importlib.invalidate_caches()
        return None
    if not python.is_file():
        if action == "plan":
            # An existing external environment may already support reading YAML.
            if not missing_requirements(bootstrap_requirements):
                return None
            raise RuntimeError("Run 'python pipeline.py setup' once before viewing the plan.")
        if not allow_install:
            raise RuntimeError("Project environment is missing. Run: python pipeline.py setup")
        if root.exists():
            raise RuntimeError(f"Incomplete project environment at {root}; it will not be overwritten.")
        print(f"Creating project environment: {root}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(root)], check=True)
        install_missing(python, list(bootstrap_requirements))
    if not (root / "pyvenv.cfg").is_file():
        raise RuntimeError(f"Not a virtual environment: {root}")
    child_environment = os.environ.copy()
    child_environment["VIRTUAL_ENV"] = str(root)
    child_environment["PATH"] = str(python.parent) + os.pathsep + child_environment.get("PATH", "")
    # Activation is unnecessary: run the managed interpreter explicitly.
    return subprocess.run([str(python), str(script), *arguments],
                          env=child_environment, check=False).returncode


def ensure_requirements(source, allow_install=True, output_format=None, resampling=False):
    """Resolve common packages plus the dependencies declared by the chosen source."""
    requirements = {**COMMON_REQUIREMENTS, **source.requirements}
    missing = missing_requirements(requirements)
    if missing:
        if not allow_install:
            raise RuntimeError("Missing packages: " + ", ".join(missing)
                               + ". Run: python pipeline.py setup")
        root = Path(__file__).resolve().parent / ".pipeline-venv"
        if Path(sys.prefix).resolve() != root and not is_cafamore_environment():
            raise RuntimeError("Automatic installation is restricted to the project environment "
                               "or the cafamore Conda environment.")
        install_missing(sys.executable, missing)
        importlib.invalidate_caches()
        remaining = missing_requirements(requirements)
        if remaining:
            raise RuntimeError("Packages remain unavailable after installation: " + ", ".join(remaining))
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    return {package: importlib.metadata.version(package) for package in requirements}
