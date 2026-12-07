"""Shared CRS and selection conventions independent of any source adapter."""

import math
import re

# EEA reference grid tiles of 100 km in EPSG:3035, e.g. E40N32 = lower-left corner (4000 km, 3200 km).
EEA_TILE_PATTERN = re.compile(r"^E(\d{2,3})N(\d{2,3})$")
EEA_TILE_SIZE = 100000


def parse_crs(value):
    """Accept two-dimensional geographic or projected coordinate systems."""
    from rasterio.crs import CRS
    from rasterio.errors import CRSError

    try:
        crs = CRS.from_user_input(value)
    except (CRSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid CRS: {value!r}.") from exc
    if not (crs.is_geographic or crs.is_projected):
        raise ValueError("Raster processing requires a geographic or projected CRS.")
    return crs


def spatial_dimensions(crs):
    """Return the row and column names required by the common raster contract."""
    return ("lat", "lon") if crs.is_geographic else ("y", "x")


def coordinate_units(crs):
    """Return geographic degrees or the projected CRS's native linear unit."""
    if crs.is_geographic:
        return "degrees"
    return "m" if crs.linear_units in ("metre", "meter") else crs.linear_units


def extent_crs(extent):
    """CRS of a selection; EEA tile selections are always in EPSG:3035."""
    return parse_crs(extent.get("crs", "EPSG:3035") if "tiles" in extent else extent["crs"])


def selection_tiles(extent):
    """Return the selected EEA 100 km tile names (e.g. {'E40N32'}), or None for a bounding box."""
    if "tiles" not in extent:
        return None
    tiles = extent["tiles"]
    if (not isinstance(tiles, list) or not tiles or len(tiles) != len(set(tiles))
            or any(not isinstance(name, str) or not EEA_TILE_PATTERN.match(name) for name in tiles)):
        raise ValueError("spatial_extent.tiles must be a non-empty list of unique EEA 100 km tile names "
                         "such as E40N32.")
    return set(tiles)


def tile_bounds(name):
    """x_min, y_min, x_max, y_max in EPSG:3035 of an EEA 100 km tile name."""
    match = EEA_TILE_PATTERN.match(name)
    x, y = int(match.group(1)) * EEA_TILE_SIZE, int(match.group(2)) * EEA_TILE_SIZE
    return x, y, x + EEA_TILE_SIZE, y + EEA_TILE_SIZE


def selection_bounds(extent):
    """Validate and return x_min, y_min, x_max, y_max without changing the config.

    Coordinates always use x/y order, independently of the CRS's formal axis order.
    Legacy longitude/latitude keys remain accepted for geographic selections.
    Instead of a boundingbox, a selection may list EEA 100 km tiles (tiles: [E40N32, ...]);
    its bounds are then the envelope of those tiles in EPSG:3035.
    """
    if "tiles" in extent:
        if "boundingbox" in extent:
            raise ValueError("spatial_extent takes either boundingbox or tiles, not both.")
        if extent_crs(extent).to_epsg() != 3035:
            raise ValueError("spatial_extent.tiles requires crs EPSG:3035 (or no crs).")
        corners = [tile_bounds(name) for name in sorted(selection_tiles(extent))]
        return (min(c[0] for c in corners), min(c[1] for c in corners),
                max(c[2] for c in corners), max(c[3] for c in corners))
    crs = parse_crs(extent["crs"])
    bbox = extent["boundingbox"]
    keys = ("x_min", "y_min", "x_max", "y_max")
    legacy = ("lon_min", "lat_min", "lon_max", "lat_max")
    if not isinstance(bbox, dict):
        raise ValueError("boundingbox must be a mapping.")
    if set(bbox) == set(legacy):
        if not crs.is_geographic:
            raise ValueError("Longitude/latitude boundingbox keys require a geographic CRS; use x/y keys.")
        keys = legacy
    elif set(bbox) != set(keys):
        raise ValueError("boundingbox must contain exactly x_min, y_min, x_max, y_max.")
    west, south, east, north = (bbox[key] for key in keys)
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (west, south, east, north)):
        raise ValueError("Bounding box coordinates must be finite numbers.")
    if not (west < east and south < north):
        raise ValueError("Bounding box minima must be smaller than maxima; antimeridian crossing is unsupported.")
    if crs.is_geographic and not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Geographic bounding box coordinates must be within longitude/latitude limits.")
    return west, south, east, north


def transform_selection_bounds(extent, target_crs):
    """Return a rectangular envelope of the selection in another CRS."""
    from rasterio.warp import transform_bounds

    source_crs = extent_crs(extent)
    target_crs = parse_crs(target_crs)
    bounds = transform_bounds(source_crs, target_crs, *selection_bounds(extent), densify_pts=21)
    if (not all(math.isfinite(v) for v in bounds)
            or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
        raise ValueError("Selection cannot form a finite target bounding box; antimeridian crossing is unsupported.")
    return bounds
