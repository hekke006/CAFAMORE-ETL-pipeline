"""Validate the explicit cafamore Conda environment without changing it."""

import importlib.metadata
import importlib.util
from pathlib import Path
import re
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


def update_instructions():
    """Describe explicit user actions, relative to the repository root."""
    return ("Run from the repository root:\n"
            "  conda env update -n cafamore -f src/environment.yml\n"
            "  conda activate cafamore\n"
            "  python src/pipeline.py setup\n"
            "If a required package is absent from src/environment.yml, add it first "
            "with a tested version under dependencies or its pip list. "
            "The pipeline never installs packages automatically.")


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


def normalize_name(name):
    """Compare distribution names independently of spelling separators and case."""
    return re.sub(r"[-_.]+", "-", name).lower()


def environment_requirements(path):
    """Read bare or pinned packages from the project Conda manifest.

    Conda uses name=version (a version prefix); pip uses name==version.
    Reject other specifications explicitly rather than silently skipping checks.
    """
    import yaml

    with path.open(encoding="utf-8") as stream:
        manifest = yaml.safe_load(stream)
    if not isinstance(manifest, dict) or manifest.get("name") != "cafamore":
        raise ValueError("environment.yml must define the cafamore environment.")
    dependencies = manifest.get("dependencies")
    if not isinstance(dependencies, list):
        raise ValueError("environment.yml dependencies must be a list.")
    requirements = []
    for entry in dependencies:
        if isinstance(entry, str):
            requirements.append((entry, False))
        elif isinstance(entry, dict) and set(entry) == {"pip"} and isinstance(entry["pip"], list):
            requirements.extend((item, True) for item in entry["pip"])
        else:
            raise ValueError("Unsupported environment.yml dependency entry.")
    parsed = {}
    for entry, pip in requirements:
        operator = "==" if pip else "="
        pattern = r"([A-Za-z0-9][A-Za-z0-9_.-]*)(?:" + operator + r"([0-9][A-Za-z0-9_.+!-]*))?"
        match = re.fullmatch(pattern, entry) if isinstance(entry, str) else None
        if match is None:
            raise ValueError(f"Unsupported dependency {entry!r}: use a package name or name{operator}version.")
        name, version = match.groups()
        key = normalize_name(name)
        if key in parsed:
            raise ValueError(f"Duplicate dependency in environment.yml: {name}")
        parsed[key] = (name, version, pip)
    return parsed


def check_environment(path):
    """Report missing packages and version differences against environment.yml."""
    requirements = environment_requirements(path)
    problems = []
    versions = {}
    for name, required, pip in requirements.values():
        try:
            installed = (".".join(map(str, sys.version_info[:3])) if name.lower() == "python"
                         else importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"Missing: {name}" + (f" (required: {required})" if required else ""))
            continue
        versions[name] = installed
        if required:
            matches = (installed == required if pip else
                       installed == required or installed.startswith(required + "."))
            if not matches:
                problems.append(f"Version mismatch: {name} (installed: {installed}, required: {required})")
    if problems:
        raise RuntimeError("Environment check failed:\n  " + "\n  ".join(problems)
                           + "\n" + update_instructions())
    return requirements, versions


def bootstrap(action, script, arguments, allow_install=False):
    """Check Conda without creating environments, installing or delegating.

    Keep the former arguments for compatibility with existing callers.
    """
    if not is_cafamore_environment():
        raise RuntimeError("Activate the cafamore Conda environment:\n"
                           "  conda activate cafamore\n"
                           "If it does not exist, create it from the repository root:\n"
                           "  conda env create -f src/environment.yml")
    if missing_requirements({"PyYAML": "yaml"}):
        raise RuntimeError("Missing or unavailable package: PyYAML\n" + update_instructions())
    check_environment(script.with_name("environment.yml"))


def ensure_requirements(source, allow_install=False, output_format=None, resampling=False,
                        download=False):
    """Check source imports and manifest declarations without installing anything.

    Adapters may declare download_requirements, needed only by download (and setup).
    """
    requirements = {**COMMON_REQUIREMENTS, **source.requirements}
    if download:
        requirements.update(getattr(source, "download_requirements", {}))
    declared = environment_requirements(Path(__file__).with_name("environment.yml"))
    undeclared = [name for name in requirements if normalize_name(name) not in declared]
    missing = missing_requirements(requirements)
    problems = []
    if undeclared:
        problems.append("Required packages absent from src/environment.yml: " + ", ".join(undeclared))
    if missing:
        problems.append("Missing or unavailable packages: " + ", ".join(missing))
    if problems:
        raise RuntimeError("\n".join(problems) + "\n" + update_instructions())
    return {package: importlib.metadata.version(package) for package in requirements}
