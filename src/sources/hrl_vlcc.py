"""Read (and optionally download) CLMS HRL Vegetated Land Cover Characteristics (VLCC) layers.

Supported variables (yearly 10 m tiles of 100 km in EPSG:3035, 2017-2024):

* crop_type                 main crop type (CTY), categorical; confidence layer CTYCL
* secondary_crop_type       cover crop type (CPSCT), categorical
* main_crop_emergence       main crop emergence date (CPMCE), YYDOY
* secondary_crop_emergence  cover crop emergence date (CPSCE), YYDOY

This adapter does not open the tiles as one dataset; it lists them for aggregate.py,
which reduces them to a coarse target grid tile by tile. Crop types use class_fraction;
emergence dates use date_statistics per class of their crop type layer (main crop
emergence per arable main crop, cover crop emergence per cover crop type), so each
emergence tile is listed with the matching crop type tile, which is downloaded with it.

Data access
-----------
The adapter reads local GeoTIFFs below ``source.settings.root``, by default ``data/hrl``
next to the configuration file, filled by ``python pipeline.py download``. ``root`` may
instead point to a shared copy with the same layout (network drive, HPC thematic store).
Downloading uses the Copernicus Data Space Ecosystem (CDSE) S3 interface and personal S3
keys, which are never stored in the YAML: they are read from an s3cmd-style file (default
``~/.s3cfg``, section [default] with access_key, secret_key and optionally host_base) or
from the AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY environment variables.

Layout below settings.root (the theme and product folders of the CDSE S3 keys):
    <theme>/<product>/<year>/<tile folder>/<tile folder>.tif
e.g. crop_types/clms_vlcc_crop-types_europe_10m_yearly_v1/2021/CLMS_HRLVLCC_CTY_S2021_R10m_E40N30_03035_V01_R00/

Adding another VLCC layer (grassland, ploughing, ...) means adding its product folder to
PRODUCTS and an entry to VARIABLES with its legend (categorical) or units.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import configparser
from datetime import date
import os
from pathlib import Path, PurePosixPath
import re
import time

from spatial import selection_tiles, transform_selection_bounds

requirements = {}
download_requirements = {"boto3": "boto3"}  # only for the download (and setup) action
tiled = True
TILE_SIZE = 100000  # metres; E40N30 is the tile whose lower-left corner is (4000000, 3000000).
FIRST_YEAR, LAST_YEAR = 2017, 2024
TILE_PATTERN = re.compile(r"_E(\d{2,3})N(\d{2,3})_")
YEAR_PATTERN = re.compile(r"^(?:19|20)\d{2}$")
EPSG_TAG = "_03035_"  # mainland LAEA Europe; overseas tiles use other projections
DEFAULT_ROOT = "data/hrl"  # relative to the configuration file
CROP_TYPE_DIR = "clms_vlcc_crop-types_europe_10m_yearly_v1"
CONFIDENCE_DIR = "clms_vlcc_crop-types-confidence-layer_europe_10m_yearly_v1"
SECONDARY_TYPE_DIR = "clms_vlcc_secondary-crop-types_europe_10m_yearly_v1"
MAIN_EMERGENCE_DIR = "clms_vlcc_main-crop-emergence_europe_10m_yearly_v1"
SECONDARY_EMERGENCE_DIR = "clms_vlcc_secondary-crop-emergence_europe_10m_yearly_v1"
# Product folder -> theme folder, as in the CDSE S3 keys (CLMS/landcover_landuse/<theme>/<product>/...).
PRODUCTS = {CROP_TYPE_DIR: "crop_types", CONFIDENCE_DIR: "crop_types",
            SECONDARY_TYPE_DIR: "cropping_patterns", MAIN_EMERGENCE_DIR: "cropping_patterns",
            SECONDARY_EMERGENCE_DIR: "cropping_patterns"}
TILE_LIST_DIR = Path(__file__).with_name("hrl_list")  # CLMS tile lists: <product>_cog.csv
# tile_lists: [] = the list shipped for each product in TILE_LIST_DIR; credentials: None =
# <repository>/.s3cfg, else ~/.s3cfg; files: file suffixes to download per tile, or "all".
DOWNLOAD_DEFAULTS = {"tile_lists": [], "path_column": "s3_path", "credentials": None,
                     "endpoint": None, "bucket": "eodata", "workers": 3, "files": [".tif"]}
DEFAULT_ENDPOINT = "https://eodata.dataspace.copernicus.eu"

# Legends: (code, label, background). Code 65535 ("outside area") and any code absent
# from a legend are treated as no data (not counted).
CROP_TYPE_LEGEND = [
    (0, "No Cropland", True), (1110, "Wheat", False), (1120, "Barley", False),
    (1130, "Maize", False), (1140, "Rice", False), (1150, "Other Cereals", False),
    (1210, "Fresh Vegetables", False), (1220, "Dry Pulses", False), (1310, "Potatoes", False),
    (1320, "Sugar Beet", False), (1410, "Sunflower", False), (1420, "Soybeans", False),
    (1430, "Rapeseed", False), (1440, "Flax cotton and hemp", False), (2100, "Grapes", False),
    (2200, "Olives", False), (2310, "Fruits", False), (2320, "Nuts", False),
    (3100, "Unclassified arable crop", False), (3200, "Unclassified permanent crop", False)]
SECONDARY_TYPE_LEGEND = [
    (0, "No annual cropland", True), (1, "Short summer cover crop", False),
    (2, "Long summer cover crop", False), (3, "Short winter cover crop", False),
    (4, "Long winter cover crop", False),
    (65526, "Fallow", False),          # fallow land occurrence
    (65530, "No cover crop", False)]   # no cover crop season beyond the main growing season
# Cropping-pattern flags for annual cropland whose status could not be determined. They are
# reported as a share of the cell and excluded from the class fractions (see aggregate.py).
# 65534 appears in the CPSCT style files but is undocumented: treated as no data.
UNDETERMINED_FLAGS = [
    (65527, "No field geometry"),        # no delineated field overlaps the annual cropland location
    (65531, "Too few observations"),     # not enough observations for emergence/harvest detection
    (65532, "No season delineation"),    # no season from the emergence/harvest detection
    (65533, "Season outside main period")]  # seasonality extends beyond the main season time frame


def legend(entries, flags=()):
    return ([{"code": code, "label": label, "background": background} for code, label, background in entries]
            + [{"code": code, "label": label, "background": True, "excluded": True} for code, label in flags])


VARIABLES = {
    "crop_type": {
        "kind": "categorical",
        "legend": legend(CROP_TYPE_LEGEND),
        "foreground_name": "cropland",
        "uncertainty": {"name": "confidence", "valid_min": 0, "valid_max": 100, "units": "%",
                        "long_name": "crop type confidence (CTYCL, 0-100; 253/255 are no data)"},
        "products": {"value": CROP_TYPE_DIR, "uncertainty": CONFIDENCE_DIR},
        "long_name": "main crop type (CTY)",
    },
    "secondary_crop_type": {
        "kind": "categorical",
        "legend": legend(SECONDARY_TYPE_LEGEND, UNDETERMINED_FLAGS),
        "foreground_name": "annual_cropland",
        "uncertainty": None,
        "products": {"value": SECONDARY_TYPE_DIR},
        "long_name": "secondary (cover) crop type (CPSCT)",
    },
    # Emergence dates: YYDOY (YY = last two digits of the year, DOY = day of year; dates
    # may fall in the year before the season year). 0 and the flags (65526-65535) are no date.
    "main_crop_emergence": {
        "kind": "date", "encoding": "YYDOY", "stratify_by": "crop_type",
        # Arable classes only: permanent crops (2100-2320, 3200) have no emergence date.
        "stratify_codes": [code for code, _, background in CROP_TYPE_LEGEND
                           if not background and code < 2000 or code == 3100],
        "uncertainty": None,
        "products": {"value": MAIN_EMERGENCE_DIR},
        "long_name": "main crop emergence date (CPMCE)",
    },
    "secondary_crop_emergence": {
        "kind": "date", "encoding": "YYDOY", "stratify_by": "secondary_crop_type",
        "uncertainty": None,
        "products": {"value": SECONDARY_EMERGENCE_DIR},
        "long_name": "secondary (cover) crop emergence date (CPSCE)",
        "stratify_codes": [1, 2, 3, 4]
    },
}


def variable_info(name):
    if name not in VARIABLES:
        raise ValueError(f"Unknown HRL variable {name!r}. Available: {', '.join(VARIABLES)}")
    return VARIABLES[name]


def settings(config):
    return config["source"].get("settings") or {}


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
        raise ValueError("Unknown source.settings for hrl_vlcc: " + ", ".join(sorted(unknown)))
    root = options.get("root", DEFAULT_ROOT)
    if not isinstance(root, str) or not root:
        raise ValueError(f"source.settings.root must be a directory path (default: {DEFAULT_ROOT}).")
    for name in config["selection"]["variables"]:
        variable_info(name)
    for year in years(config):
        if not FIRST_YEAR <= year <= LAST_YEAR:
            raise ValueError(f"HRL VLCC layers are available for {FIRST_YEAR}-{LAST_YEAR}; requested {year}.")
    processing = config["processing"]
    if not (processing.get("aggregate") or {}).get("enabled"):
        raise ValueError("The HRL adapter requires processing.aggregate.enabled: true.")
    # Tiles are aggregated directly from disk, without transform or temporal_resample.
    if processing["unit_conversions"]["enabled"]:
        raise ValueError("processing.unit_conversions is not available for HRL tiles; disable it.")
    if (processing.get("temporal") or {}).get("enabled"):
        raise ValueError("processing.temporal is not available for yearly HRL tiles; disable it.")
    from aggregate import check_kinds
    check_kinds(config, variable_info)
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
        files = download_settings(config)["files"]
        if files != "all" and (not isinstance(files, list) or not files
                               or any(not isinstance(item, str) or not item for item in files)):
            raise ValueError('source.settings.download.files must be a list of file suffixes '
                             '(e.g. [".tif", ".xml"]) or "all".')
        credentials = download_settings(config)["credentials"]
        if credentials is not None and (not isinstance(credentials, str) or not credentials):
            raise ValueError("source.settings.download.credentials must be a file path.")


def placeholders(config):
    return [] if config["selection"]["types"] == ["value"] else ["hrl_vlcc uncertainty"]


# ---------------------------------------------------------------------------
# Tiles on disk
# ---------------------------------------------------------------------------

def data_root(config, path):
    root = Path(os.path.expanduser(settings(config).get("root", DEFAULT_ROOT)))
    return root if root.is_absolute() else (path.parent / root).resolve()


def product_dir(root, product):
    """<root>/<theme>/<product>, the local layout of every product folder."""
    return root / PRODUCTS[product] / product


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
    selected_tiles = selection_tiles(config["selection"]["spatial_extent"])
    tiles = []
    for variable in config["selection"]["variables"]:
        info = variable_info(variable)
        products = info["products"]
        for year in years(config):
            value_dir = product_dir(root, products["value"]) / str(year)
            if not value_dir.is_dir():
                raise FileNotFoundError(f"HRL directory not found: {value_dir}. Run: python pipeline.py "
                                        "download (or point source.settings.root to a shared copy).")
            uncertainty = strata = {}
            if "uncertainty" in roles(config) and products.get("uncertainty"):
                uncertainty = tile_folders(product_dir(root, products["uncertainty"]) / str(year))
            if info.get("stratify_by"):
                strata_product = variable_info(info["stratify_by"])["products"]["value"]
                strata = tile_folders(product_dir(root, strata_product) / str(year))
            for tid, folder in tile_folders(value_dir).items():
                if not intersects(folder.name, bounds) or (selected_tiles is not None
                                                           and tid not in selected_tiles):
                    continue
                value = product_file(folder)
                if value is None:
                    continue
                confidence = product_file(uncertainty[tid]) if tid in uncertainty else None
                tile = {"year": year, "variable": variable, "tile": tid, "value": value, "uncertainty": confidence}
                if info.get("stratify_by"):
                    tile["strata"] = product_file(strata[tid]) if tid in strata else None
                    if tile["strata"] is None:
                        raise FileNotFoundError(f"{variable} {year} {tid} needs the {info['stratify_by']} tile "
                                                "of the same year; run: python pipeline.py download")
                tiles.append(tile)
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
    product = next((part for part in parts if part in PRODUCTS), None)
    year = next((int(part) for part in parts if YEAR_PATTERN.match(part)), None)
    folders = [part for part in parts if TILE_PATTERN.search(part) and not part.lower().endswith(".tif")]
    if product is None or year is None or not folders:
        return None
    return {"product": product, "year": year, "folder": folders[-1], "tile": tile_id(folders[-1])}


def product_label(product):
    """Short name of a product folder for messages, e.g. 'crop_type' or 'crop_type (uncertainty)'."""
    for name, info in VARIABLES.items():
        for role, folder in info["products"].items():
            if folder == product:
                return name if role == "value" else f"{name} ({role})"
    return product


def wanted_products(config):
    """Product folders for the selected variables and types, plus their stratifying layers."""
    wanted = set()
    for variable in config["selection"]["variables"]:
        info = variable_info(variable)
        wanted |= {info["products"][role] for role in roles(config) if info["products"].get(role)}
        if info.get("stratify_by"):
            wanted.add(variable_info(info["stratify_by"])["products"]["value"])
    return wanted


def tile_list_paths(config, path, products):
    """CSV tile lists to read: the configured ones, or the CLMS list shipped for each product."""
    configured = download_settings(config)["tile_lists"]
    if configured:
        paths = []
        for item in configured:
            item = Path(os.path.expanduser(item))
            paths.append(item if item.is_absolute() else path.parent / item)
        return paths
    paths = [TILE_LIST_DIR / f"{product}_cog.csv" for product in sorted(products)]
    missing = [str(item) for item in paths if not item.is_file()]
    if missing:
        raise FileNotFoundError("Tile list not found: " + ", ".join(missing) + ". Add the CLMS tile-list CSV "
                                "(with the S3 path of every tile) there, or set "
                                "source.settings.download.tile_lists.")
    return paths


def read_tile_list(csv_path, column):
    """Return [(S3 key, size in bytes or None)] from a CLMS tile-list CSV.

    content_length is the size of the whole tile folder (GeoTIFF and sidecar files).
    """
    import pandas as pd

    table = pd.read_csv(csv_path, sep=None, engine="python")
    if column not in table.columns:
        raise ValueError(f"{csv_path}: column {column!r} not found; available: {', '.join(table.columns)}. "
                         "Set source.settings.download.path_column.")
    table = table.dropna(subset=[column])
    sizes = table["content_length"] if "content_length" in table.columns else [None] * len(table)
    return [(to_key(key), None if pd.isna(size) else int(size)) for key, size in zip(table[column], sizes)]


def download_jobs(config, path, target_grid):
    """Select the tile folders needed for the selected variables, types, years and area.

    Return {S3 prefix: {"folder", "product", "year", "tile", "size"}}.
    """
    options = download_settings(config)
    root = data_root(config, path)
    bounds = grid_bounds_3035(target_grid)
    selected_tiles = selection_tiles(config["selection"]["spatial_extent"])
    wanted = wanted_products(config)
    selected_years = set(years(config))
    jobs = {}
    for csv_path in tile_list_paths(config, path, wanted):
        for key, size in read_tile_list(csv_path, options["path_column"]):
            parsed = parse_key(key)
            if (parsed is None or parsed["product"] not in wanted or parsed["year"] not in selected_years
                    or EPSG_TAG not in parsed["folder"] or not intersects(parsed["folder"], bounds)
                    or (selected_tiles is not None and parsed["tile"] not in selected_tiles)):
                continue
            jobs[key] = {"folder": product_dir(root, parsed["product"]) / str(parsed["year"]) / parsed["folder"],
                         "product": parsed["product"], "year": parsed["year"], "tile": parsed["tile"],
                         "size": size}
    found = {(job["product"], job["year"]) for job in jobs.values()}
    missing = sorted((product, year) for product in wanted for year in selected_years
                     if (product, year) not in found)
    if missing:
        raise ValueError("The tile lists contain no tiles for: "
                         + ", ".join(f"{product_label(product)} {year}" for product, year in missing))
    if selected_tiles is not None:
        for product in sorted(wanted):
            for year in sorted(selected_years):
                absent = selected_tiles - {job["tile"] for job in jobs.values()
                                           if job["product"] == product and job["year"] == year}
                if absent:
                    print(f"Note: no {product_label(product)} {year} tile for {', '.join(sorted(absent))} "
                          "(outside the product coverage, e.g. sea).", flush=True)
    return jobs


def is_wanted_file(name, files):
    return files == "all" or any(name.endswith(suffix) for suffix in files)


def local_status(job, files):
    """'present' when the folder already holds the product GeoTIFF (size checked only on download)."""
    folder = job["folder"]
    if folder.is_dir() and (files == "all" or ".tif" in files) and product_file(folder):
        return "present"
    return "missing"


def credentials_file(config, path):
    """The configured s3cmd-style file, else the first of <repository>/.s3cfg and ~/.s3cfg."""
    configured = download_settings(config)["credentials"]
    if configured:
        item = Path(os.path.expanduser(configured))
        return [item if item.is_absolute() else path.parent / item]
    return [Path(__file__).resolve().parents[2] / ".s3cfg", Path.home() / ".s3cfg"]


def s3_client(config, path):
    """Create a CDSE S3 client from environment variables or an s3cmd-style file."""
    import boto3
    from botocore.config import Config

    options = download_settings(config)
    access, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    endpoint = options["endpoint"]
    candidates = credentials_file(config, path)
    found = next((item for item in candidates if item.is_file()), None)
    if not (access and secret) and found is not None:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(found)
        section = parser["default"] if parser.has_section("default") else {}
        access, secret = section.get("access_key"), section.get("secret_key")
        if not endpoint and section.get("host_base"):
            endpoint = "https://" + re.sub(r"^https?://", "", section["host_base"])
    if not (access and secret):
        raise RuntimeError("No CDSE S3 credentials found in AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or "
                           + " or ".join(str(item) for item in candidates) + " (section [default] with "
                           "access_key and secret_key). Create S3 keys for your CDSE account and keep "
                           "the file out of version control.")
    return boto3.client("s3", endpoint_url=endpoint or DEFAULT_ENDPOINT, aws_access_key_id=access,
                        aws_secret_access_key=secret, region_name="default",
                        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))


def download_prefix(client, bucket, prefix, out_dir, files=(".tif",), replace_insufficient=True):
    """Download the wanted objects below prefix into out_dir.

    Return (downloaded files, kept files, downloaded bytes).
    """
    downloaded = kept = nbytes = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            name = PurePosixPath(item["Key"]).name
            if item["Key"].endswith("/") or not is_wanted_file(name, files):
                continue
            destination = out_dir / name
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
            nbytes += item["Size"]
    if not downloaded + kept:
        raise FileNotFoundError(f"No matching objects found under s3://{bucket}/{prefix} (files: {files}).")
    return downloaded, kept, nbytes


def megabytes(nbytes):
    return f"{nbytes / 1e6:,.0f} MB" if nbytes >= 1e7 else f"{nbytes / 1e6:,.1f} MB"


def summarize(jobs, files):
    """Print tiles per product and year, what is already local and the estimated size."""
    rows = {}
    for job in jobs.values():
        row = rows.setdefault((job["product"], job["year"]), {"tiles": 0, "present": 0, "size": 0})
        row["tiles"] += 1
        if local_status(job, files) == "present":
            row["present"] += 1
        else:
            row["size"] += job["size"] or 0
    width = max(len(product_label(product)) for product, _ in rows)
    for (product, year), row in sorted(rows.items(), key=lambda item: (product_label(item[0][0]), item[0][1])):
        print(f"  {product_label(product):{width}s} {year}: {row['tiles']:4d} tiles, {row['present']:4d} already "
              f"present, {megabytes(row['size'])} to download", flush=True)
    total = sum(row["size"] for row in rows.values())
    print(f"  Total: {len(jobs)} tiles, about {megabytes(total)} to download "
          "(size of the full tile folders from the CLMS lists).", flush=True)
    return total


def download(config, path, target_grid=None, replace_insufficient=True, dry_run=False):
    """Download the tiles needed for the configured area, years, variables and types.

    With dry_run, only report what would be downloaded (no credentials or network needed).
    """
    if target_grid is None:
        raise ValueError("Downloading HRL tiles requires the aggregation target grid.")
    options = download_settings(config)
    files = options["files"]
    jobs = download_jobs(config, path, target_grid)
    root = data_root(config, path)
    print(f"HRL VLCC tiles below {root} (files: {files if files == 'all' else ', '.join(files)}):", flush=True)
    estimate = summarize(jobs, files)
    if dry_run:
        print("Dry run: nothing downloaded. Tiles already present are size-checked against S3 "
              "when downloading.")
        return
    client = s3_client(config, path)
    downloaded = kept = nbytes = 0
    failed = []
    start = time.monotonic()
    ordered = sorted(jobs.items(), key=lambda item: (item[1]["product"], item[1]["year"], item[1]["tile"]))
    with ThreadPoolExecutor(options["workers"]) as executor:
        futures = {executor.submit(download_prefix, client, options["bucket"], key, job["folder"], files,
                                   replace_insufficient): job for key, job in ordered}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            label = f"{product_label(job['product'])} {job['year']} {job['tile']}"
            try:
                new, existing, size = future.result()
                downloaded, kept, nbytes = downloaded + new, kept + existing, nbytes + size
                status = f"{new} downloaded ({megabytes(size)})" if new else "up to date"
            except Exception as exc:  # report every failure, then stop
                failed.append(f"{label}: {exc}")
                status = "FAILED"
            elapsed = time.monotonic() - start
            rate = nbytes / elapsed if elapsed > 0 else 0
            remaining = max(estimate - nbytes, 0)
            eta = f", ETA {remaining / rate / 60:.0f} min" if rate > 0 and remaining else ""
            print(f"  [{done}/{len(futures)}] {label}: {status} | {megabytes(nbytes)} in {elapsed / 60:.1f} min, "
                  f"{rate / 1e6:.2f} MB/s{eta}", flush=True)
    print(f"Downloaded {downloaded} files ({megabytes(nbytes)}) in {(time.monotonic() - start) / 60:.1f} min; "
          f"{kept} complete files kept.")
    if failed:
        raise RuntimeError(f"{len(failed)} tile folders failed (rerun to retry; complete files are "
                           "skipped):\n  " + "\n  ".join(failed[:20]))


def provenance(config):
    variables = config["selection"]["variables"]
    return {
        "name": "CLMS HRL Vegetated Land Cover Characteristics (VLCC)",
        "layers": {name: variable_info(name)["long_name"] for name in variables},
        "products": sorted({product for name in variables for role, product in
                            variable_info(name)["products"].items() if role in roles(config)}),
        "version": "V01 yearly 10 m",
        "url": "https://land.copernicus.eu/en/products/high-resolution-layer-vegetated-land-cover-characteristics",
        "access": "Local or mounted copy of the CDSE S3 tiles (bucket eodata)",
        "root": settings(config).get("root", DEFAULT_ROOT),
        "years": list(years(config)),
        "time_convention": "Yearly product (season year); time coordinate is 1 January of that year.",
    }
