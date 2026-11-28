#%%
"""
Download CLMS HRL VLCC crop types (+ confidence) from CDSE S3,
driven by the tile CSVs, keeping only mainland (EPSG:3035) tiles
and the years you need.
"""

import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import configparser

import boto3
import pandas as pd
from botocore.config import Config

# ----------------------------------------------------------------- config
cfg = configparser.ConfigParser(interpolation=None)  
cfg.read(Path.home() /"CAFAMORE/.s3cfg")
c = cfg["default"]

YEARS = set(range(2017, 2025))
KEEP_EPSG = {"03035"}  # mainland LAEA Europe
BUCKET = "eodata"
OUT_ROOT = Path("/export/thematic/EUR_HRL/")
MAX_WORKERS = 3  # keep modest, CDSE applies quotas

# product short name -> CSV with tile list. Add grasslands /
# secondary crops here later, nothing else needs to change.

PRODUCTS = {
    # "crop_types": "BASELINES/hrl_download/list/clms_vlcc_crop-types_europe_10m_yearly_v1_cog.csv",
    # "crop_types_confidence": "BASELINES/hrl_download/list/clms_vlcc_crop-types-confidence-layer_europe_10m_yearly_v1_cog.csv",
    # "main-crop-emergence-confidence": "BASELINES/hrl_download/list/clms_vlcc_main-crop-emergence-confidence-layer_europe_10m_yearly_v1_cog.csv",
    "main_crop_emergence": "BASELINES/hrl_download/list/clms_vlcc_main-crop-emergence_europe_10m_yearly_v1_cog.csv",

    # "grassland_status": "BASELINES/hrl_download/list/clms_vlcc_grassland_europe_10m_yearly_v1_cog.csv",
    # "grassland_confidence": "BASELINES/hrl_download/list/clms_vlcc_grassland-confidence-layer_europe_10m_yearly_v1_cog.csv",
    # "ploughing": "BASELINES/hrl_download/list/clms_vlcc_ploughing-indicator_europe_10m_yearly_v1_cog.csv",
    
    # "secondary_crop_emergence": "BASELINES/hrl_download/list/clms_vlcc_secondary-crop-emergence_europe_10m_yearly_v1_cog.csv",

}
PATH_COL = 's3_path'

# ------------------------------------------------------------------ s3
s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{c['host_base']}",
    aws_access_key_id=c["access_key"],
    aws_secret_access_key=c["secret_key"],
    region_name="default",
    config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
)

TILE_RE = re.compile(r"_E(\d{2,3})N(\d{2,3})_(\d{5})_")
YEAR_RE = re.compile(r"/(20\d{2})/")


def to_key(path: str) -> str:
    """Normalise 's3://eodata/...' or '/eodata/...' to a bucket key."""
    return re.sub(r"^(s3://)?/?eodata/", "", str(path).strip())


def parse(key: str):
    t, y = TILE_RE.search(key), YEAR_RE.search(key)
    return {
        "epsg": t.group(3) if t else None,
        "tile": f"E{t.group(1)}N{t.group(2)}" if t else None,
        "year": int(y.group(1)) if y else None,
    }


def load_keys(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path,  sep=';')
    if PATH_COL is None:
        print(f"{csv_path} columns: {list(df.columns)}")
        print(df.head(3).to_string())
        raise SystemExit("Set PATH_COL to the S3 path column and rerun.")
    df["key"] = df[PATH_COL].map(to_key)
    meta = df["key"].map(parse).apply(pd.Series)
    meta["year"] = meta["year"].astype("Int64")  # nullable integer, keeps NA
    return pd.concat([df, meta], axis=1)


def download_prefix(prefix: str, out_dir: Path) -> int:
    """Download every object under prefix into out_dir, skipping complete files."""
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith("/"):
                continue
            dest = out_dir / Path(obj["Key"]).name
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            s3.download_file(BUCKET, obj["Key"], str(tmp))
            tmp.rename(dest)
            n += 1
    return n


# ----------------------------------------------------------------- run
#%%
for short, csv_path in PRODUCTS.items():
    df = load_keys(csv_path)

    # what's in the CSV before filtering
    print(f"\n[{short}] EPSG codes: {dict(Counter(df['epsg']))}")
    print(f"[{short}] years:      {dict(sorted(Counter(df['year']).items()))}")

    sel = df[df["year"].isin(YEARS) & df["epsg"].isin(KEEP_EPSG)]
    print(f"[{short}] {len(sel)} / {len(df)} rows selected")

    jobs = {}
    with ThreadPoolExecutor(MAX_WORKERS) as ex:
        for _, r in sel.iterrows():
            main_product = r["key"].split("/")[2]
            product = r["key"].split("/")[3]
            tile = r["key"].split("/")[7]
            yr = str(int(r["year"]))
            out_dir = OUT_ROOT / main_product / product / yr / tile 
            jobs[ex.submit(download_prefix, r["key"], out_dir)] = r["key"]
        failed = []
        for f in as_completed(jobs):
            try:
                f.result()
            except Exception as e:
                failed.append((jobs[f], repr(e)))

    if failed:
        pd.DataFrame(failed, columns=["key", "error"]).to_csv(
            OUT_ROOT / f"failed_{short}.csv", index=False)
        print(f"[{short}] {len(failed)} failed -> rerun to retry (completed files are skipped)")

# %%