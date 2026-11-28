"""Select source adapters for the shared pipeline.

Adapters declare a requirements mapping of package names to import names and provide
validate, placeholders, download, open_dataset and provenance.
download and open_dataset accept an optional target_grid tuple (CRS, affine
transform, width, height), prepared before source access. When provided, adapters
request the entire target footprint in source coordinates with a source-cell
margin, and check cached coverage before yielding data. Source-specific resolution
and download/cache behavior belong to the adapter. Input files are not silently
replaced when their coverage is insufficient.
download also accepts replace_insufficient=True. Adapters stage and validate
downloads before replacing insufficient inputs by default; --keep-existing passes
False to forbid replacing existing input files.
open_dataset is a context manager yielding an xarray.Dataset with a one-dimensional
time coordinate and regular cell-center coordinates: lat/lon for geographic CRS,
y/x for projected CRS. Dataset attrs['crs'] identifies the source CRS; coordinate
values use x/y (longitude/latitude or easting/northing) order. Adapters decode source
packing and missing values, retain variable units, and translate the configured
selection to their source-specific format. A singleton spatial axis requires a
positive grid_resolution dataset attribute in source CRS units.
Each raster variable has time and both spatial dimensions. Each adapter owns and closes
its source resources. Processing and export finish before leaving that context.

Tiled adapters (module attribute tiled = True, e.g. 10 m EO products) provide
list_tiles and variable_info instead of open_dataset and are usable only with
processing.aggregate (see aggregate.py). Adapters may also declare
download_requirements, checked only by the download and setup actions.
"""

from importlib import import_module


def get_source(name):
    """Return a registered adapter and reject unsupported sources explicitly."""
    adapters = {"agera5": "sources.agera5", "hrl_croptypes": "sources.hrl_croptypes"}
    if name not in adapters:
        raise ValueError(f"Unsupported source: {name}. Available sources: {', '.join(adapters)}")
    return import_module(adapters[name])
