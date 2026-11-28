"""Read (and optionally download) the CLMS HRL Vegetated Land Cover Characteristics crop types.

The product is a set of yearly 10 m tiles (100 km, EPSG:3035) with a matching confidence
layer. This adapter does not open the tiles as one dataset; it lists them for
aggregate.py, which reduces them to a coarse target grid tile by tile.

Data access
-----------
The adapter reads local GeoTIFFs below ``source.settings.root``. That directory can be a
shared mount (network drive, HPC thematic store) maintained by one person, or a local
copy made with ``python pipeline.py download``. Downloading uses the Copernicus Data Space
Ecosystem (CDSE) S3 interface and personal S3 keys, which are never stored in the YAML:
they are read from an s3cmd-style file (default ``~/.s3cfg``, section [default] with
access_key, secret_key and optionally host_base) or from the AWS_ACCESS_KEY_ID and
AWS_SECRET_ACCESS_KEY environment variables.

Layout below settings.root (identical to what the download action writes):
    <product>/<year>/<tile folder>/<tile folder>.tif
e.g. clms_vlcc_crop-types_europe_10m_yearly_v1/2021/CLMS_HRLVLCC_CTY_S2021_R10m_E40N30_03035_V01_R00/

Adding another HRL layer (grassland, secondary crops, ...) means adding an entry to
VARIABLES with its legend (categorical) or units (continuous) and its product folders.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import configparser
from datetime import date
import os
from pathlib import Path, PurePosixPath
import re

from spatial import transform_selection_bounds

requirements = {}
download_requirements = {"boto3": "boto3"}  # only for the download (and setup) action
tiled = True
TILE_SIZE = 100000  # metres; E40N30 is the tile whose lower-left corner is (4000000, 3000000).
FIRST_YEAR, LAST_YEAR = 2017, 2024
TILE_PATTERN = re.compile(r"_E(\d{2,3})N(\d{2,3})_")
YEAR_PATTERN = re.compile(r"^(?:19|20)\d{2}$")
EPSG_TAG = "_03035_"  # mainland LAEA Europe; overseas tiles use other projections
CROP_TYPE_DIR = "clms_vlcc_crop-types_europe_10m_yearly_v1"
CONFIDENCE_DIR = "clms_vlcc_crop-types-confidence-layer_europe_10m_yearly_v1"
DOWNLOAD_DEFAULTS = {"tile_lists": [], "path_column": "s3_path", "credentials": "~/.s3cfg",
                     "endpoint": None, "bucket": "eodata", "workers": 3}
DEFAULT_ENDPOINT = "https://eodata.dataspace.copernicus.eu"

LEGEND = [
    (0, "No Cropland", True), (1110, "Wheat", False), (1120, "Barley", False),
    (1130, "Maize", False), (1140, "Rice", False), (1150, "Other Cereals", False),
    (1210, "Fresh Vegetables", False), (1220, "Dry Pulses", False), (1310, "Potatoes", False),
    (1320, "Sugar Beet", False), (1410, "Sunflower", False), (1420, "Soybeans", False),
    (1430, "Rapeseed", False), (1440, "Flax cotton and hemp", False), (2100, "Grapes", False),
    (2200, "Olives", False), (2310, "Fruits", False), (2320, "Nuts", False),
    (3100, "Unclassified arable crop", False), (3200, "Unclassified permanent crop", False)]
# Code 65535 ("outside area") and any unknown code are treated as invalid (not counted).
VARIABLES = {
    "crop_type": {
        "kind": "categorical",
        "legend": [{"code": code, "label": label, "background": background}
                   for code, label, background in LEGEND],
        "foreground_name": "cropland",
        "uncertainty": {"name": "confidence", "valid_min": 0, "valid_max": 100, "units": "%",
                        "long_name": "crop type confidence (CTYCL, 0-100; 253/255 are no data)"},
        "products": {"value": CROP_TYPE_DIR, "uncertainty": CONFIDENCE_DIR},
    },
}


def variable_info(name):
    if name not in VARIABLES:
        raise ValueError(f"Unknown HRL variable {name!r}. Available: {', '.join(VARIABLES)}")
    return VARIABLES[name]


def settings(config):
    return config["source"]["settings"]


def download_settings(config):
    return {**DOWNLOAD_DEFAULTS, **(settings(config).get("download") or {})}


def years(config):
    start = date.fromisoformat(str(config["selection"]["period"]["start_date"])).year
    end = date.fromisoformat(str(config["selection"]["period"]["end_date"])).year
    return range(start, end + 1)


def roles(config):
    """Layers needed for the selected types: value always, uncertainty on request."""
    return ["value"] + (["uncertainty"] if "uncertainty" in config["selection"]["types"] else [])


def validate(config):
    options = settings(config)
    if not isinstance(options, dict):
        raise ValueError("source.settings must be a mapping.")
    unknown = set(options) - {"root", "download"}
    if unknown:
        raise ValueError("Unknown source.settings for hrl_croptypes: " + ", ".join(sorted(unknown)))
    root = options.get("root")
    if not isinstance(root, str) or not root:
        raise ValueError("source.settings.root must be the local or mounted HRL directory.")
    for name in config["selection"]["variables"]:
        variable_info(name)
    for year in years(config):
        if not FIRST_YEAR <= year <= LAST_YEAR:
            raise ValueError(f"HRL crop types are available for {FIRST_YEAR}-{LAST_YEAR}; requested {year}.")
    processing = config["processing"]
    if not (processing.get("aggregate") or {}).get("enabled"):
        raise ValueError("The HRL adapter requires processing.aggregate.enabled: true.")
    # Tiles are aggregated directly from disk, without transform or temporal_resample.
    if processing["unit_conversions"]["enabled"]:
        raise ValueError("processing.unit_conversions is not available for HRL tiles; disable it.")
    if (processing.get("temporal") or {}).get("enabled"):
        raise ValueError("processing.temporal is not available for yearly HRL tiles; disable it.")
    block = options.get("download")
    if block is not None:
        if not isinstance(block, dict):
            raise ValueError("source.settings.download must be a mapping.")
        unknown = set(block) - set(DOWNLOAD_DEFAULTS)
        if unknown:
            raise ValueError("Unknown source.settings.download keys: " + ", ".join(sorted(unknown)))
        lists = download_settings(config)["tile_lists"]
        if not isinstance(lists, list) or any(not isinstance(item, str) or not item for item in lists):
            raise ValueError("source.settings.download.tile_lists must be a list of CSV paths.")
        workers = download_settings(config)["workers"]
        if type(workers) is not int or workers < 1:
            raise ValueError("source.settings.download.workers must be a positive integer.")


def placeholders(config):
    return []


# ---------------------------------------------------------------------------
# Tiles on disk
# ---------------------------------------------------------------------------

def data_root(config, path):
    root = Path(os.path.expanduser(settings(config)["root"]))
    return root if root.is_absolute() else (path.parent / root).resolve()


def tile_id(name):
    """'..._E40N30_...' -> 'E40N30', or None."""
    match = TILE_PATTERN.search(name)
    return f"E{int(match.group(1)):02d}N{int(match.group(2)):02d}" if match else None


def tile_origin(name):
    match = TILE_PATTERN.search(name)
    if not match:
        return None
    return int(match.group(1)) * TILE_SIZE, int(match.group(2)) * TILE_SIZE


def grid_bounds_3035(target_grid):
    """Envelope of the target grid in EPSG:3035 (the HRL tiling CRS)."""
    crs, transform, width, height = target_grid
    west, north = transform.c, transform.f
    east, south = west + width * transform.a, north + height * transform.e
    if crs.to_epsg() != 3035:
        west, south, east, north = transform_selection_bounds(
            {"crs": crs, "boundingbox": {"x_min": west, "y_min": south, "x_max": east, "y_max": north}},
            "EPSG:3035")
    return west, south, east, north


def intersects(name, bounds):
    origin = tile_origin(name)
    if origin is None:
        return False
    west, south, east, north = bounds
    x, y = origin
    return x < east and x + TILE_SIZE > west and y < north and y + TILE_SIZE > south


def product_file(folder):
    """Return the GeoTIFF of a tile folder: the one named after the folder, or the only one."""
    files = [item for item in sorted(folder.glob("*.tif")) if item.is_file()]
    exact = [item for item in files if item.stem == folder.name]
    if exact:
        return str(exact[0])
    if len(files) == 1:
        return str(files[0])
    if files:
        raise ValueError(f"Several GeoTIFFs in {folder}; cannot tell which one is the product.")
    return None


def tile_folders(directory):
    """Map tile ids (E40N30) to mainland tile folders in a product/year directory."""
    if not directory.is_dir():
        return {}
    return {tile_id(entry.name): entry for entry in sorted(directory.iterdir())
            if entry.is_dir() and EPSG_TAG in entry.name and tile_id(entry.name)}


def list_tiles(config, path, target_grid):
    """List tiles intersecting the target grid for every selected year and variable."""
    root = data_root(config, path)
    bounds = grid_bounds_3035(target_grid)
    tiles = []
    for variable in config["selection"]["variables"]:
        products = variable_info(variable)["products"]
        for year in years(config):
            value_dir = root / products["value"] / str(year)
            if not value_dir.is_dir():
                raise FileNotFoundError(f"HRL directory not found: {value_dir}. Point source.settings.root "
                                        "to the mounted data or run: python pipeline.py download")
            uncertainty = {}
            if "uncertainty" in roles(config) and products.get("uncertainty"):
                uncertainty = tile_folders(root / products["uncertainty"] / str(year))
            for tid, folder in tile_folders(value_dir).items():
                if not intersects(folder.name, bounds):
                    continue
                value = product_file(folder)
                if value is None:
                    continue
                confidence = product_file(uncertainty[tid]) if tid in uncertainty else None
                tiles.append({"year": year, "variable": variable, "tile": tid,
                              "value": value, "uncertainty": confidence})
    return tiles


# ---------------------------------------------------------------------------
# Download from CDSE S3
# ---------------------------------------------------------------------------

def to_key(path):
    """Normalise 's3://eodata/...', '/eodata/...' or 'eodata/...' to a bucket key."""
    return re.sub(r"^(s3://)?/?eodata/", "", str(path).strip())


def parse_key(key):
    """Return product, year, tile folder and tile id from an S3 key, or None if unknown."""
    parts = [part for part in PurePosixPath(key).parts if part]
    known = {product for info in VARIABLES.values() for product in info["products"].values()}
    product = next((part for part in parts if part in known), None)
    year = next((int(part) for part in parts if YEAR_PATTERN.match(part)), None)
    folders = [part for part in parts if TILE_PATTERN.search(part) and not part.lower().endswith(".tif")]
    if product is None or year is None or not folders:
        return None
    return {"product": product, "year": year, "folder": folders[-1], "tile": tile_id(folders[-1])}


def read_tile_list(csv_path, column):
    import pandas as pd

    table = pd.read_csv(csv_path, sep=None, engine="python")
    if column not in table.columns:
        raise ValueError(f"{csv_path}: column {column!r} not found; available: {', '.join(table.columns)}. "
                         "Set source.settings.download.path_column.")
    return [to_key(value) for value in table[column].dropna()]


def download_jobs(config, path, target_grid):
    """Select the S3 prefixes needed for the selected variables, types, years and area."""
    options = download_settings(config)
    if not options["tile_lists"]:
        raise ValueError("source.settings.download.tile_lists must list the CLMS tile-list CSVs "
                         "(with the S3 path of every tile).")
    root = data_root(config, path)
    bounds = grid_bounds_3035(target_grid)
    wanted = {variable_info(variable)["products"][role]
              for variable in config["selection"]["variables"] for role in roles(config)
              if variable_info(variable)["products"].get(role)}
    selected_years = set(years(config))
    jobs = {}
    for csv_path in options["tile_lists"]:
        csv_path = Path(os.path.expanduser(csv_path))
        if not csv_path.is_absolute():
            csv_path = path.parent / csv_path
        for key in read_tile_list(csv_path, options["path_column"]):
            parsed = parse_key(key)
            if (parsed is None or parsed["product"] not in wanted or parsed["year"] not in selected_years
                    or EPSG_TAG not in parsed["folder"] or not intersects(parsed["folder"], bounds)):
                continue
            jobs[key] = root / parsed["product"] / str(parsed["year"]) / parsed["folder"]
    found = {(part.parent.parent.name, int(part.parent.name)) for part in jobs.values()}
    missing = sorted((product, year) for product in wanted for year in selected_years
                     if (product, year) not in found)
    if missing:
        raise ValueError("The tile lists contain no tiles for: "
                         + ", ".join(f"{product} {year}" for product, year in missing))
    return jobs


def s3_client(config, path):
    """Create a CDSE S3 client from environment variables or an s3cmd-style file."""
    import boto3
    from botocore.config import Config

    options = download_settings(config)
    access, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    endpoint = options["endpoint"]
    credentials = Path(os.path.expanduser(options["credentials"]))
    if not credentials.is_absolute():
        credentials = path.parent / credentials
    if not (access and secret) and credentials.is_file():
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(credentials)
        section = parser["default"] if parser.has_section("default") else {}
        access, secret = section.get("access_key"), section.get("secret_key")
        if not endpoint and section.get("host_base"):
            endpoint = "https://" + re.sub(r"^https?://", "", section["host_base"])
    if not (access and secret):
        raise RuntimeError(f"No CDSE S3 credentials found in {credentials} or AWS_ACCESS_KEY_ID/"
                           "AWS_SECRET_ACCESS_KEY. Create S3 keys for your CDSE account and store them "
                           "outside the repository.")
    return boto3.client("s3", endpoint_url=endpoint or DEFAULT_ENDPOINT, aws_access_key_id=access,
                        aws_secret_access_key=secret, region_name="default",
                        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))


def download_prefix(client, bucket, prefix, out_dir, replace_insufficient=True):
    """Download every object below prefix into out_dir; return (downloaded, kept)."""
    downloaded = kept = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            if item["Key"].endswith("/"):
                continue
            destination = out_dir / PurePosixPath(item["Key"]).name
            if destination.exists():
                if destination.stat().st_size == item["Size"]:
                    kept += 1
                    continue
                if not replace_insufficient:
                    raise FileExistsError(f"{destination} differs from s3://{bucket}/{item['Key']}; "
                                          "rerun without --keep-existing to replace it.")
            out_dir.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(destination.name + ".part")
            client.download_file(bucket, item["Key"], str(partial))
            if partial.stat().st_size != item["Size"]:
                partial.unlink()
                raise OSError(f"Incomplete download of s3://{bucket}/{item['Key']}.")
            os.replace(partial, destination)  # atomic per file
            downloaded += 1
    if not downloaded + kept:
        raise FileNotFoundError(f"No objects found under s3://{bucket}/{prefix}.")
    return downloaded, kept


def download(config, path, target_grid=None, replace_insufficient=True):
    """Download the tiles needed for the configured area, years, variables and types."""
    if target_grid is None:
        raise ValueError("Downloading HRL tiles requires the aggregation target grid.")
    options = download_settings(config)
    jobs = download_jobs(config, path, target_grid)
    print(f"{len(jobs)} HRL tile folders needed below {data_root(config, path)}", flush=True)
    client = s3_client(config, path)
    downloaded = kept = 0
    failed = []
    with ThreadPoolExecutor(options["workers"]) as executor:
        futures = {executor.submit(download_prefix, client, options["bucket"], key, folder,
                                   replace_insufficient): key for key, folder in jobs.items()}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                new, existing = future.result()
                downloaded, kept = downloaded + new, kept + existing
            except Exception as exc:  # report every failure, then stop
                failed.append(f"{futures[future]}: {exc}")
            if done % 10 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} tile folders", flush=True)
    print(f"Downloaded {downloaded} files; {kept} complete files kept.")
    if failed:
        raise RuntimeError(f"{len(failed)} tile folders failed (rerun to retry; complete files are "
                           "skipped):\n  " + "\n  ".join(failed[:20]))


def provenance(config):
    return {
        "name": "CLMS HRL Vegetated Land Cover Characteristics - Crop Types (CTY) and confidence (CTYCL)",
        "version": "V01 yearly 10 m",
        "url": "https://land.copernicus.eu/en/products/high-resolution-layer-vegetated-land-cover-characteristics",
        "access": "Local or mounted copy of the CDSE S3 tiles (bucket eodata)",
        "root": settings(config)["root"],
        "years": list(years(config)),
        "time_convention": "Yearly product (season year); time coordinate is 1 January of that year.",
    }
