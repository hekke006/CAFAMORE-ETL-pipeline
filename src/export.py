"""Export datasets and their configuration and provenance."""

from datetime import date, datetime, timezone
import json
import re

from resample import prepare_spatial_grid
from spatial import spatial_dimensions


def prepare_geotiff(dataset):
    """Validate period rasters and derive a north-up transform from cell centers."""
    dataset, crs, transform, y_name, x_name = prepare_spatial_grid(dataset)
    if "time" not in dataset.coords or dataset.time.dims != ("time",) or not dataset.sizes["time"]:
        raise ValueError("GeoTIFF requires a non-empty time coordinate.")
    dates = []
    for value in dataset.time.values:
        label = str(value)[:10]
        # Validate filenames and require a calendar date for every time slice.
        date.fromisoformat(label)
        dates.append(label)
    if len(dates) != len(set(dates)):
        raise ValueError("GeoTIFF export currently supports one time slice per calendar day.")
    names = []
    if not dataset.data_vars:
        raise ValueError("GeoTIFF export requires at least one raster variable.")
    for name, variable in dataset.data_vars.items():
        if set(variable.dims) != {"time", y_name, x_name}:
            raise ValueError(f"GeoTIFF variable {name} must have exactly time, {y_name} and {x_name} dimensions.")
        if variable.dtype.kind not in "fiu":
            raise ValueError(f"GeoTIFF variable {name} must contain real numeric values.")
        filename = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        if not filename or filename.lower() in names:
            raise ValueError("Variable names must produce unique GeoTIFF filenames.")
        names.append(filename.lower())
    return dataset, crs, transform, dates


def export_geotiff(prepared, destination, source_metadata):
    """Write one single-band GeoTIFF per variable and period start date."""
    import numpy as np
    import rasterio

    dataset, crs, transform, dates = prepared
    y_name, x_name = spatial_dimensions(crs)
    for name, variable in dataset.data_vars.items():
        filename = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        for index, day in enumerate(dates):
            values = variable.isel(time=index).transpose(y_name, x_name).values
            # Float64 preserves float32/64 values and represents missing cells as NaN.
            # Large integers are rejected rather than silently losing precision.
            too_large = values.dtype.kind in "iu" and np.any(values > 2**53)
            too_small = values.dtype.kind == "i" and np.any(values < -(2**53))
            if too_large or too_small:
                raise ValueError(f"Integer values in {name} exceed exact float64 representation.")
            values = np.asarray(values, dtype="float64")
            values = np.where(np.isfinite(values), values, np.nan)
            path = destination / f"{filename}_{day}.tif"
            with rasterio.open(path, "w", driver="GTiff", height=values.shape[0],
                               width=values.shape[1], count=1, dtype="float64", crs=crs,
                               transform=transform, nodata=np.nan, compress="deflate") as raster:
                raster.write(values, 1)
                raster.set_band_description(1, name)
                if variable.attrs.get("units"):
                    raster.set_band_unit(1, str(variable.attrs["units"]))
                raster.update_tags(variable=name, date=day,
                                   source=json.dumps(source_metadata, default=str),
                                   units=str(variable.attrs.get("units", "")),
                                   history=str(dataset.attrs.get("history", "")),
                                   AREA_OR_POINT="Area")
                if "period_start" in dataset.coords:
                    raster.update_tags(
                        period_start=str(dataset.period_start.values[index])[:10],
                        period_end_exclusive=str(dataset.period_end.values[index])[:10],
                        temporal_aggregation=str(variable.attrs.get("temporal_aggregation", "")))


def output_path(config, path):
    """Resolve the destination relative to the central configuration file."""
    return path.parent / config["output"]["directory"] / config["output"]["run_name"]


def export(dataset, config, path, source_metadata):
    """Write NetCDF, CSV or period GeoTIFFs with metadata; never overwrite results."""
    destination = output_path(config, path)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Choose another run_name.")
    dataset = dataset.copy(deep=False)
    now = datetime.now(timezone.utc).isoformat()
    history = dataset.attrs.get("history", "")
    dataset.attrs.update(config["metadata"])
    grid_description = dataset.attrs.get("grid_description", "Native source grid; no resampling or reprojection.")
    dataset.attrs["history"] = (
        f"{history}\n{now}: export of regional extraction; {grid_description}"
    ).strip()
    output_format = config["output"]["format"]
    if output_format not in ("NetCDF", "CSV", "GeoTIFF"):
        raise ValueError("Output format must be NetCDF, CSV or GeoTIFF.")
    geotiff = prepare_geotiff(dataset) if output_format == "GeoTIFF" else None
    metadata = {
        "created_utc": now, "source": source_metadata, "configuration": config,
        "variable_metadata": {name: dict(dataset[name].attrs) for name in dataset.data_vars},
        "global_metadata": dict(dataset.attrs),
        "output_conventions": {
            "grid": grid_description,
            "missing_values": "Decoded from source metadata by xarray; empty fields in CSV.",
            "units": "Output units recorded per variable in variable_metadata; conversions recorded in history.",
            "uncertainty": "Not included.",
        },
    }
    if geotiff is not None:
        metadata["output_conventions"]["geotiff"] = {
            "files": "One single-band GeoTIFF per variable and time period; filenames use the start date.",
            "layout": "North-up; coordinate values represent cell centers.",
            "dtype": "float64", "nodata": "NaN", "compression": "DEFLATE",
        }
    if "period_start" in dataset.coords:
        metadata["output_conventions"]["temporal"] = {
            "frequency": dataset.attrs["temporal_frequency"],
            "periods": [{"start": str(start)[:10], "end_exclusive": str(end)[:10]}
                        for start, end in zip(dataset.period_start.values, dataset.period_end.values)],
            "day_convention": "Source day convention retained; no UTC conversion.",
            "units": "Source or converted units retained; interpretation is the user's responsibility.",
            "missing_values": "Any missing daily cell value produces a missing period value.",
        }
    metadata_text = json.dumps(metadata, indent=2, default=str)
    destination.mkdir(parents=True, exist_ok=False)
    if output_format == "NetCDF":
        dataset.to_netcdf(destination / "data.nc")
    elif output_format == "CSV":
        dataset.to_dataframe().reset_index().to_csv(destination / "data.csv", index=False)
    else:
        export_geotiff(geotiff, destination, source_metadata)
    (destination / "metadata.json").write_text(metadata_text, encoding="utf-8")
    print(f"Output written to {destination}")
