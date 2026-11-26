"""Download and read AgERA5 data through agera5tools."""

from contextlib import contextmanager, ExitStack
from datetime import date, timedelta
import copy
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

from spatial import transform_selection_bounds
from resample import prepare_spatial_grid, required_source_bounds, validate_source_coverage


download_description = "AgERA5 downloads cover complete calendar months, including partially selected months."
requirements = {"agera5tools": "agera5tools"}
source_resolution = (0.1, 0.1)  # AgERA5 native longitude/latitude cell size in degrees.


def validate(config):
    """Check AgERA5 settings and supported dates."""
    settings = config["source"]["settings"]
    if str(settings["version"]) != "2.0":
        raise ValueError("The AgERA5 adapter requires version 2.0.")
    if date.fromisoformat(str(config["selection"]["period"]["start_date"])).year < 1979:
        raise ValueError("AgERA5 coverage starts in 1979.")
    for key in ("max_tries", "concurrent_downloads"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"source.settings.{key} must be a positive integer.")
    for key in ("netcdf", "temporary", "logs"):
        if not isinstance(settings["paths"][key], str) or not settings["paths"][key]:
            raise ValueError(f"source.settings.paths.{key} must be a non-empty path.")


def placeholders(config):
    """AgERA5 uncertainty layers are not implemented."""
    return [] if config["selection"]["types"] == ["value"] else ["AgERA5 uncertainty"]


def source_boundingbox(config, target_grid=None):
    """Translate any selection CRS to the longitude/latitude envelope AgERA5 expects."""
    bounds = (required_source_bounds(target_grid, "EPSG:4326", source_resolution)
              if target_grid is not None else
              transform_selection_bounds(config["selection"]["spatial_extent"], "EPSG:4326"))
    west, south, east, north = bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("AgERA5 requires a longitude/latitude bounding box within valid limits.")
    # agera5tools requires a longitude span strictly greater than 0.5 degrees.
    # Expand only the source request, keeping the required area and target grid intact.
    minimum_width = 0.6
    if east - west < minimum_width:
        west = max(-180., min((west + east) / 2 - minimum_width / 2, 180. - minimum_width))
        east = west + minimum_width
    return {"lon_min": west, "lat_min": south, "lon_max": east, "lat_max": north}


def tool_config(config, path, target_grid=None):
    """Translate the central configuration to native agera5tools settings."""
    settings = config["source"]["settings"]
    selection = config["selection"]
    start = date.fromisoformat(str(selection["period"]["start_date"]))
    end = date.fromisoformat(str(selection["period"]["end_date"]))
    paths = {key: (path.parent / value).resolve() for key, value in settings["paths"].items()}
    return {
        "version": 2.0,
        "region": {"name": selection["spatial_extent"]["name"],
                   "boundingbox": source_boundingbox(config, target_grid)},
        "temporal_range": {"start_year": start.year, "end_year": end.year},
        "variables": {name: True for name in selection["variables"]},
        "misc": {"agera5_version": str(settings["version"]),
                 "grid_search_radius": 0.2, "kelvin_to_celsius": False},
        "cdsapi": {"url": "https://cds.climate.copernicus.eu/api", "key": None,
                   "max_tries": settings["max_tries"],
                   "concurrent_downloads": settings["concurrent_downloads"]},
        # No database is initialized; these settings satisfy the tool configuration.
        "database": {"dsn": "duckdb:///" + (paths["temporary"] / "agera5.ddb").as_posix(),
                     "agera5_table_name": "weather_grid_agera5", "grid_table_name": "grid_agera5",
                     "chunk_size": 10000},
        "data_storage": {"netcdf_path": str(paths["netcdf"]), "keep_netcdf": True,
                         "tmp_path": str(paths["temporary"]),
                         "csv_path": str(paths["temporary"] / "csv")},
        "logging": {"log_path": str(paths["logs"]), "log_fname": "agera5tools.log",
                    "log_level_console": "WARNING", "log_level_file": "INFO"},
    }


@contextmanager
def tool_environment(config, path, target_grid=None):
    """Supply a temporary internal config without requiring another user config."""
    import yaml

    native = tool_config(config, path, target_grid)
    for key in ("netcdf_path", "tmp_path", "csv_path"):
        Path(native["data_storage"][key]).mkdir(parents=True, exist_ok=True)
    Path(native["logging"]["log_path"]).mkdir(parents=True, exist_ok=True)
    previous = os.environ.get("AGERA5TOOLS_CONFIG")
    with tempfile.TemporaryDirectory(prefix="agera5_config_") as directory:
        native_path = Path(directory) / "agera5tools.yaml"
        native_path.write_text(yaml.safe_dump(native), encoding="utf-8")
        os.environ["AGERA5TOOLS_CONFIG"] = str(native_path)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("AGERA5TOOLS_CONFIG", None)
            else:
                os.environ["AGERA5TOOLS_CONFIG"] = previous


def validate_cached_file(filename, target_grid):
    """Check existing source geometry without changing a downloaded file."""
    import xarray as xr

    with xr.open_dataset(filename) as dataset:
        try:
            source_grid = prepare_spatial_grid(dataset.assign_attrs(crs="EPSG:4326"))
            validate_source_coverage(source_grid, target_grid)
        except ValueError as exc:
            raise ValueError(f"Insufficient spatial coverage in {filename}. "
                             "Run download without --keep-existing to fetch validated replacement files, "
                             "or choose a new empty source.settings.paths.netcdf directory to keep the old inputs.") from exc


def replace_insufficient_sources(config, path, target_grid):
    """Validate all staged downloads before atomically replacing individual inputs."""
    from calendar import monthrange
    import xarray as xr

    directory = (path.parent / config["source"]["settings"]["paths"]["netcdf"]).resolve()
    expected = []
    with tool_environment(config, path, target_grid):
        from agera5tools.util import create_target_fname

        period = config["selection"]["period"]
        month = date.fromisoformat(str(period["start_date"])).replace(day=1)
        end = date.fromisoformat(str(period["end_date"]))
        while month <= end:
            for name in config["selection"]["variables"]:
                for day in range(1, monthrange(month.year, month.month)[1] + 1):
                    day = month.replace(day=day)
                    filename = create_target_fname(name, day, directory,
                                                  version=str(config["source"]["settings"]["version"]))
                    expected.append((filename, name, day))
            month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    replacements = []
    for filename, name, day in expected:
        if not filename.is_file():
            replacements.append(filename)
        elif target_grid is not None:
            try:
                validate_cached_file(filename, target_grid)
            except (ValueError, OSError):
                replacements.append(filename)
    if not replacements:
        print("Existing source files cover the requested target grid; no replacement needed.")
        return
    print(f"Downloading a wider region to staging; {len(replacements)} source files need replacement or creation.",
          flush=True)
    # Keep staging on the destination filesystem so each final replacement is atomic.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agera5_download_", dir=directory.parent) as temporary:
        staging = Path(temporary).resolve()
        if not staging.is_relative_to(directory.parent):
            raise ValueError("Staging directory must remain within the source parent directory.")
        staged = copy.deepcopy(config)
        staged["source"]["settings"]["paths"].update(
            netcdf=str(staging / "netcdf"), temporary=str(staging / "tmp"), logs=str(staging / "logs"))
        download(staged, path, target_grid=target_grid, replace_insufficient=False)
        # Validate content for the whole request before replacing any existing input.
        for filename, name, day in expected:
            candidate = staging / "netcdf" / filename.relative_to(directory)
            with xr.open_dataset(candidate) as dataset:
                if (name not in dataset.data_vars or dataset.sizes.get("time") != 1
                        or str(dataset.time.values[0])[:10] != day.isoformat()):
                    raise ValueError(f"Unexpected variable or date in staged download: {candidate}")
                if set(dataset[name].dims) != {"time", "lat", "lon"} or dataset[name].dtype.kind not in "fiu":
                    raise ValueError(f"Invalid raster variable in staged download: {candidate}")
                dataset[name].load()  # Read all data to catch truncated/corrupt files before replacement.
            if target_grid is not None:
                validate_cached_file(candidate, target_grid)
        moves = []
        for filename in replacements:
            destination = filename.resolve()
            candidate = (staging / "netcdf" / filename.relative_to(directory)).resolve()
            if not destination.is_relative_to(directory) or not candidate.is_relative_to(staging):
                raise ValueError("Source replacement paths must remain within their planned directories.")
            moves.append((candidate, destination))
        for candidate, destination in moves:
            destination.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(destination)
        print(f"Validated and installed {len(moves)} source files in {directory}.", flush=True)


def download(config, path, target_grid=None, replace_insufficient=True):
    """Stage and validate downloads, replacing insufficient inputs by default."""
    executable = Path(sysconfig.get_path("scripts")) / ("agera5tools.exe" if os.name == "nt" else "agera5tools")
    if not executable.is_file():
        raise RuntimeError("agera5tools is not installed in the active environment.")
    if not (Path.home() / ".cdsapirc").is_file():
        raise RuntimeError("Configure CDS access in ~/.cdsapirc before downloading.")
    if replace_insufficient:
        return replace_insufficient_sources(config, path, target_grid)
    period = config["selection"]["period"]
    month = date.fromisoformat(str(period["start_date"])).replace(day=1)
    end = date.fromisoformat(str(period["end_date"]))
    with tool_environment(config, path, target_grid):
        from calendar import monthrange
        from agera5tools.util import create_target_fname

        directory = (path.parent / config["source"]["settings"]["paths"]["netcdf"]).resolve()
        months = []
        while month <= end:
            months.append(month)
            month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
        # Check every requested month before downloading: the tool replaces an entire
        # variable/month when any daily file is missing, so partial caches are unsafe.
        for month in months:
            for name in config["selection"]["variables"]:
                files = [create_target_fname(name, month.replace(day=day), directory,
                                             version=str(config["source"]["settings"]["version"]))
                         for day in range(1, monthrange(month.year, month.month)[1] + 1)]
                existing = [filename for filename in files if filename.exists()]
                if existing and len(existing) != len(files):
                    raise FileExistsError("Partially populated AgERA5 month; downloading would overwrite "
                                          "existing inputs. Run download without --keep-existing for staged "
                                          "replacement, or choose a new empty source.settings.paths.netcdf directory.")
                if target_grid is not None:
                    for filename in existing:
                        validate_cached_file(filename, target_grid)
        for month in months:
            subprocess.run([str(executable), "buildym", str(month.year), str(month.month)],
                           cwd=path.parent, env=os.environ.copy(), check=True)
            if target_grid is not None:
                for name in config["selection"]["variables"]:
                    for day in range(1, monthrange(month.year, month.month)[1] + 1):
                        filename = create_target_fname(name, month.replace(day=day), directory,
                                                       version=str(config["source"]["settings"]["version"]))
                        if not filename.is_file():
                            raise FileNotFoundError(f"Download did not provide expected file: {filename}")
                        validate_cached_file(filename, target_grid)


def clip_dataset(day, bbox, config, path):
    """Open daily files and normalize coordinate order before spatial selection."""
    import xarray as xr
    from agera5tools.util import create_agera5_fnames

    directory = (path.parent / config["source"]["settings"]["paths"]["netcdf"]).resolve()
    filenames = create_agera5_fnames(directory, list(config["selection"]["variables"]), day,
                                    str(config["source"]["settings"]["version"]))
    source = xr.open_mfdataset(filenames, join="outer", combine="by_coords")
    try:
        selected = source.sortby("lon").sortby("lat", ascending=False).sel(
            lon=slice(bbox.lon_min, bbox.lon_max), lat=slice(bbox.lat_max, bbox.lat_min))
        selected.set_close(source.close)
        return selected
    except Exception:
        source.close()
        raise


@contextmanager
def open_dataset(config, path, target_grid=None):
    """Yield native-grid AgERA5 data while keeping source files open."""
    pending = placeholders(config)
    if pending:
        raise NotImplementedError("Requested source features: " + "; ".join(pending))
    with tool_environment(config, path, target_grid), ExitStack() as stack:
        from agera5tools.util import BoundingBox
        import xarray as xr

        selection = config["selection"]
        bbox = BoundingBox(**source_boundingbox(config, target_grid))
        day = date.fromisoformat(str(selection["period"]["start_date"]))
        end = date.fromisoformat(str(selection["period"]["end_date"]))
        daily = []
        while day <= end:
            source = clip_dataset(day, bbox, config, path)
            if source is None:
                raise ValueError(f"No AgERA5 data returned for {day}.")
            stack.callback(source.close)
            selected = source[list(selection["variables"])]
            if any(size == 0 for size in selected.sizes.values()):
                raise ValueError(f"Empty AgERA5 data for {day}.")
            if selected.sizes.get("time") != 1 or str(selected.time.values[0])[:10] != day.isoformat():
                raise ValueError(f"Unexpected AgERA5 time coordinate for {day}.")
            if any(name not in selected.coords for name in ("time", "lat", "lon")):
                raise ValueError("AgERA5 data must provide time, lat and lon coordinates.")
            if target_grid is not None:
                try:
                    validate_source_coverage(prepare_spatial_grid(selected.assign_attrs(crs="EPSG:4326")),
                                             target_grid)
                except ValueError as exc:
                    raise ValueError(f"Insufficient AgERA5 coverage for {day}. Run download to fetch "
                                     "validated replacement files, then export again. Use a new source directory "
                                     "if you want to retain the old inputs.") from exc
            daily.append(selected)
            day += timedelta(days=1)
        dataset = xr.concat(daily, dim="time", join="exact", combine_attrs="override")
        stack.callback(dataset.close)
        dataset.attrs.update(
            source="Copernicus AgERA5 version " + str(config["source"]["settings"]["version"]),
            source_url="https://doi.org/10.24381/cds.6c68c9bb", crs="EPSG:4326",
        )
        yield dataset


def provenance(config):
    """Return source-specific provenance to the shared exporter."""
    return {
        "name": "AgERA5", "version": str(config["source"]["settings"]["version"]),
        "url": "https://doi.org/10.24381/cds.6c68c9bb",
        "agera5tools_version": importlib.metadata.version("agera5tools"),
        "download_time": "Not recorded; source files may have been downloaded earlier.",
        "time_convention": "Source daily definitions retained; aggregates need not follow UTC days.",
    }
