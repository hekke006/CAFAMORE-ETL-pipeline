"""Handle target grids, coordinate systems and aggregation across soil layers."""

from datetime import datetime, timezone
import math
from datetime import date, timedelta

from spatial import coordinate_units, parse_crs, spatial_dimensions, transform_selection_bounds


def temporal_period(day, frequency):
    """Return inclusive start and exclusive end for a calendar month or dekad."""
    next_month = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
    if frequency == "month":
        return day.replace(day=1), next_month
    start = day.replace(day=1 if day.day <= 10 else 11 if day.day <= 20 else 21)
    end = start.replace(day=start.day + 10) if start.day < 21 else next_month
    return start, end


def validate_temporal(config):
    """Validate explicit source frequencies and supported daily aggregations."""
    variables = config["selection"].get("variables", {})
    if isinstance(variables, dict):
        for name, settings in variables.items():
            if not isinstance(settings, dict) or set(settings) != {"frequency"}:
                raise ValueError(f"selection.variables.{name} must contain frequency.")
            if settings["frequency"] != "day":
                raise ValueError(f"Only source frequency day is supported: {name}.")
    settings = config["processing"].get("temporal")
    if settings is None:
        return
    if not isinstance(settings, dict) or type(settings.get("enabled")) is not bool:
        raise ValueError("processing.temporal.enabled must be true or false.")
    if not settings["enabled"]:
        return
    if set(settings) != {"enabled", "frequency", "variables"}:
        raise ValueError("processing.temporal must contain enabled, frequency and variables.")
    if settings["frequency"] not in ("month", "dekad"):
        raise ValueError("Temporal output frequency must be month or dekad.")
    if not isinstance(variables, dict) or not variables:
        raise ValueError("Temporal aggregation requires frequency: day per selection.variables entry.")
    methods = settings["variables"]
    if not isinstance(methods, dict) or set(methods) != set(variables):
        raise ValueError("Temporal methods must be provided for every selected variable.")
    if any(method not in ("mean", "sum") for method in methods.values()):
        raise ValueError("Temporal methods must be mean or sum.")
    period = config["selection"]["period"]
    start = date.fromisoformat(str(period["start_date"]))
    end = date.fromisoformat(str(period["end_date"]))
    if (start != temporal_period(start, settings["frequency"])[0]
            or end + timedelta(days=1) != temporal_period(end, settings["frequency"])[1]):
        raise ValueError("Temporal aggregation requires complete calendar months or dekads.")


def temporal_resample(dataset, config):
    """Aggregate complete daily periods; any missing cell value propagates."""
    validate_temporal(config)
    settings = config["processing"].get("temporal", {})
    if not settings.get("enabled", False):
        return dataset
    import numpy as np
    import xarray as xr

    if "time" not in dataset.coords or dataset.time.dims != ("time",):
        raise ValueError("Temporal aggregation requires a one-dimensional time coordinate.")
    if not np.issubdtype(dataset.time.dtype, np.datetime64):
        raise ValueError("Temporal aggregation currently requires Gregorian datetime64 dates.")
    dates = dataset.time.values.astype("datetime64[D]")
    period = config["selection"]["period"]
    expected = np.arange(np.datetime64(str(period["start_date"]), "D"),
                         np.datetime64(str(period["end_date"]), "D") + np.timedelta64(1, "D"))
    if not np.array_equal(np.sort(dates), expected):
        raise ValueError("Temporal aggregation requires exactly one value for every selected day.")
    dataset = dataset.sortby("time")
    if set(dataset.data_vars) != set(settings["variables"]):
        raise ValueError("Dataset variables must match configured temporal methods.")
    pieces, starts, ends = [], [], []
    offset = 0
    while offset < len(expected):
        start, end = temporal_period(date.fromisoformat(str(expected[offset])), settings["frequency"])
        count = (end - start).days
        piece = xr.Dataset(attrs=dict(dataset.attrs))
        for name, method in settings["variables"].items():
            variable = dataset[name]
            if "time" not in variable.dims or variable.dtype.kind not in "fiu":
                raise ValueError(f"Temporal variable {name} must be numeric and include time.")
            block = variable.isel(time=slice(offset, offset + count))
            block = block.where(np.isfinite(block))
            value = getattr(block, method)(dim="time", skipna=False, keep_attrs=True)
            attrs = dict(variable.attrs)
            for key in ("temporal_aggregation", "cell_methods"):
                if key in attrs:
                    attrs["source_" + key] = attrs.pop(key)
            for key in ("actual_range", "valid_range", "valid_min", "valid_max"):
                attrs.pop(key, None)
            value.attrs = dict(attrs, temporal_aggregation=f"{method} over {settings['frequency']}",
                               cell_methods=f"time: {method}", source_frequency="day")
            value.encoding = {}
            piece[name] = value
        pieces.append(piece.expand_dims(time=[np.datetime64(start, "ns")]))
        starts.append(np.datetime64(start, "ns"))
        ends.append(np.datetime64(end, "ns"))
        offset += count
    result = xr.concat(pieces, dim="time")
    result = result.assign_coords(period_start=("time", starts), period_end=("time", ends))
    result.period_start.attrs["description"] = "Inclusive start date in the source day convention"
    result.period_end.attrs["description"] = "Exclusive end date in the source day convention"
    result.attrs["temporal_frequency"] = settings["frequency"]
    result.attrs["history"] = (str(result.attrs.get("history", "")) +
        f"\n{datetime.now(timezone.utc).isoformat()}: daily values aggregated to {settings['frequency']}; "
        f"methods {settings['variables']}; complete periods; missing values propagate; units retained.").strip()
    return result


def validate_resampling(config):
    """Validate the configured target CRS, cell size and alignment.

    The target grid is used by resampling (processing.spatial) and by aggregation
    (processing.aggregate, see aggregate.py); it must be null when both are disabled.
    """
    from aggregate import enabled as aggregation_enabled

    target = config["target"]
    spatial = config["processing"]["spatial"]
    if target["reference_grid"] is not None:
        return  # Report the unsupported reference-grid request through placeholders.
    if not spatial["enabled"] and not aggregation_enabled(config):
        if any(target.get(key) is not None for key in ("crs", "resolution", "grid_origin")):
            raise ValueError("Target grid settings require processing.spatial.enabled: true "
                             "or processing.aggregate.enabled: true.")
        return
    if spatial["enabled"] and spatial["method"] != "nearest_neighbour":
        raise ValueError("Only nearest_neighbour resampling is supported.")
    parse_crs(target["crs"])
    resolution = target["resolution"]
    if type(resolution) not in (int, float) or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("target.resolution must be a positive finite cell size in target CRS units.")
    origin = target.get("grid_origin")
    if (not isinstance(origin, (list, tuple)) or len(origin) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in origin)):
        raise ValueError("target.grid_origin must contain two finite coordinates [x, y].")


def prepare_spatial_grid(dataset):
    """Validate regular cell centers and return a north-up raster geometry."""
    import numpy as np
    from rasterio.transform import from_origin

    if not dataset.attrs.get("crs"):
        raise ValueError("Raster processing requires a source CRS in dataset attributes.")
    crs = parse_crs(dataset.attrs["crs"])
    y_name, x_name = spatial_dimensions(crs)
    spacing = {}
    for name in (y_name, x_name):
        if name not in dataset.coords or dataset[name].dims != (name,):
            raise ValueError(f"Raster processing requires a one-dimensional {name} coordinate.")
        values = np.asarray(dataset[name].values, dtype="float64")
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"Raster processing requires finite {name} cell centers.")
        if values.size == 1:
            step = dataset.attrs.get("grid_resolution")
            if type(step) not in (int, float) or not math.isfinite(step) or step <= 0:
                raise ValueError(f"At least two {name} cell centers are required to infer resolution.")
        else:
            differences = np.diff(values)
            if not ((differences > 0).all() or (differences < 0).all()):
                raise ValueError(f"Raster processing requires strictly monotonic {name} coordinates.")
            step = abs(float(differences.mean()))
            if not np.allclose(abs(differences), step, rtol=1e-4, atol=1e-8):
                raise ValueError(f"Raster processing requires regularly spaced {name} coordinates.")
        spacing[name] = step
    dataset = dataset.sortby(x_name).sortby(y_name, ascending=False)
    transform = from_origin(float(dataset[x_name].values[0]) - spacing[x_name] / 2,
                            float(dataset[y_name].values[0]) + spacing[y_name] / 2,
                            spacing[x_name], spacing[y_name])
    return dataset, crs, transform, y_name, x_name


def prepare_target_grid(target, extent):
    """Project selection bounds and snap cell edges to the configured origin."""
    from rasterio.transform import from_origin

    crs = parse_crs(target["crs"])
    bounds = transform_selection_bounds(extent, crs)
    resolution = target["resolution"]
    origin_x, origin_y = target["grid_origin"]
    indices = [(value - origin) / resolution
               for value, origin in zip(bounds, (origin_x, origin_y, origin_x, origin_y))]
    # Avoid an extra cell when floating-point arithmetic moves an exact grid edge.
    indices = [round(value) if math.isclose(value, round(value), rel_tol=0, abs_tol=1e-9)
               else value for value in indices]
    left_index, bottom_index = (math.floor(value) for value in indices[:2])
    right_index, top_index = (math.ceil(value) for value in indices[2:])
    width, height = right_index - left_index, top_index - bottom_index
    if width <= 0 or height <= 0:
        raise ValueError("Target grid must contain at least one cell.")
    left, top = origin_x + left_index * resolution, origin_y + top_index * resolution
    destination_transform = from_origin(left, top, resolution, resolution)
    return crs, destination_transform, width, height


def required_source_bounds(target_grid, source_crs, source_resolution):
    """Cover the final output rectangle in source coordinates, plus one source cell."""
    from rasterio.transform import array_bounds

    crs, transform, width, height = target_grid
    west, south, east, north = array_bounds(height, width, transform)
    extent = {"crs": crs, "boundingbox": {
        "x_min": west, "y_min": south, "x_max": east, "y_max": north}}
    west, south, east, north = transform_selection_bounds(extent, source_crs)
    dx, dy = source_resolution
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (dx, dy)):
        raise ValueError("Source resolution must contain positive finite cell sizes.")
    return west - dx, south - dy, east + dx, north + dy


def validate_source_coverage(source_grid, target_grid):
    """Reject geometric gaps independently of missing measurement values."""
    import numpy as np
    from rasterio.warp import Resampling, reproject

    dataset, source_crs, source_transform, y_name, x_name = source_grid
    crs, transform, width, height = target_grid
    coverage = np.zeros((height, width), dtype="uint8")
    reproject(np.ones((dataset.sizes[y_name], dataset.sizes[x_name]), dtype="uint8"), coverage,
              src_transform=source_transform, src_crs=source_crs, src_nodata=0,
              dst_transform=transform, dst_crs=crs, dst_nodata=0,
              resampling=Resampling.nearest, tolerance=0.0)
    missing = int(np.count_nonzero(coverage == 0))
    if missing:
        raise ValueError(f"Source grid does not cover {missing} target cells. "
                         "Download a wider source area covering the full target grid.")


def nearest_neighbour(dataset, target, extent, target_grid=None):
    """Use Rasterio/GDAL nearest-neighbour reprojection and retain xarray metadata."""
    import numpy as np
    import xarray as xr
    from rasterio.warp import Resampling, reproject

    source_grid = prepare_spatial_grid(dataset)
    dataset, source_crs, source_transform, y_name, x_name = source_grid
    if (not dataset.data_vars or "time" not in dataset.coords
            or dataset.time.dims != ("time",) or not dataset.sizes["time"]):
        raise ValueError("Resampling requires raster variables and a non-empty time coordinate.")
    for name, variable in dataset.data_vars.items():
        if set(variable.dims) != {"time", y_name, x_name} or variable.dtype.kind not in "fiu":
            raise ValueError(f"Resampling variable {name} must be numeric with time, {y_name}, {x_name} dimensions.")
    if target_grid is None:
        target_grid = prepare_target_grid(target, extent)
    validate_source_coverage(source_grid, target_grid)
    crs, destination_transform, width, height = target_grid
    target_y, target_x = spatial_dimensions(crs)
    resolution = target["resolution"]
    origin_x, origin_y = target["grid_origin"]
    result = xr.Dataset(coords={"time": dataset.time,
                                target_x: destination_transform.c + (np.arange(width) + 0.5) * resolution,
                                target_y: destination_transform.f - (np.arange(height) + 0.5) * resolution},
                        attrs=dict(dataset.attrs))
    for name in ("period_start", "period_end"):
        if name in dataset.coords:
            result = result.assign_coords({name: dataset[name]})
    units = coordinate_units(crs)
    result[target_x].attrs = {
        "standard_name": "longitude" if crs.is_geographic else "projection_x_coordinate",
        "units": "degrees_east" if crs.is_geographic else units, "axis": "X"}
    result[target_y].attrs = {
        "standard_name": "latitude" if crs.is_geographic else "projection_y_coordinate",
        "units": "degrees_north" if crs.is_geographic else units, "axis": "Y"}
    result.coords["spatial_ref"] = xr.DataArray(0, attrs={
        "crs_wkt": crs.to_wkt(), "spatial_ref": crs.to_wkt(),
        "GeoTransform": " ".join(str(v) for v in destination_transform.to_gdal())})
    for name, variable in dataset.data_vars.items():
        values = np.full((dataset.sizes["time"], height, width), np.nan, dtype="float64")
        for index in range(dataset.sizes["time"]):
            source = variable.isel(time=index).transpose(y_name, x_name).values
            too_large = source.dtype.kind in "iu" and np.any(source > 2**53)
            too_small = source.dtype.kind == "i" and np.any(source < -(2**53))
            if too_large or too_small:
                raise ValueError(f"Integer values in {name} exceed exact float64 representation.")
            source = np.asarray(source, dtype="float64")
            source = np.where(np.isfinite(source), source, np.nan)
            # Exact coordinate transforms avoid approximate-warp shifts at cell boundaries.
            reproject(source, values[index], src_transform=source_transform, src_crs=source_crs,
                      src_nodata=np.nan, dst_transform=destination_transform, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.nearest, tolerance=0.0)
        attrs = dict(variable.attrs, grid_mapping="spatial_ref")
        for key in ("actual_range", "valid_range", "valid_min", "valid_max"):
            attrs.pop(key, None)  # Source ranges may no longer describe the selected output.
        result[name] = xr.DataArray(values, dims=("time", target_y, target_x), attrs=attrs)
    description = (f"Nearest-neighbour resampling to {crs.to_string()}; {resolution} {units} cells; "
                   f"grid origin ({origin_x}, {origin_y}); selection bounds rounded outwards.")
    result.attrs.update(crs=crs.to_string(), grid_resolution=resolution, grid_description=description)
    now = datetime.now(timezone.utc).isoformat()
    result.attrs["history"] = (str(result.attrs.get("history", "")) + f"\n{now}: {description}").strip()
    return result


def placeholders(config):
    """List spatial and vertical operations awaiting implementation."""
    processing = config["processing"]
    pending = ["soil_layers"] if processing["soil_layers"]["enabled"] else []
    if config["target"]["reference_grid"] is not None:
        pending.append("target.reference_grid is not implemented yet")
    return pending


def resample(dataset, config, target_grid=None):
    """Dispatch spatial processing, preserving the source when scaling is disabled."""
    validate_resampling(config)
    pending = placeholders(config)
    if pending:
        raise NotImplementedError("Requested resampling: " + "; ".join(pending))
    if not config["processing"]["spatial"]["enabled"]:
        return dataset
    return nearest_neighbour(dataset, config["target"], config["selection"]["spatial_extent"], target_grid)
