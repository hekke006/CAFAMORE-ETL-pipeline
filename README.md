# CAFAMORE ETL pipeline

Download data from a source database (currently only AgERA5 and High Resolution Layer Croplands (HRL VLCC) are implemented), apply configured processing, and export to NetCDF, CSV or GeoTIFF.

## 1. Create and activate the environment

If Conda is not installed yet, follow the
[Conda installation instructions](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).

Open a terminal where the `conda` command is available, navigate to the
`CATAMORE-ELT-pipeline` directory, and run the commands below.

```bat
cd /d C:\path\to\CAFAMORE-ETL-pipeline
conda env create -f src/environment.yml
conda activate cafamore
```

**Run all commands below from this repository root.** Activate `cafamore` again when opening a new prompt.
The pipeline checks the environment; it never installs packages or creates environments automatically.

## 2. Configure Data Sources

### 2.1. Configure CDS access

For AgERA5 downloads, configure your Copernicus Climate Data Store (CDS) account credentials in:

```text
%USERPROFILE%\.cdsapirc
```
as:
```text
url: https://cds.climate.copernicus.eu/api
key: <KEY>
```


Use the API configuration supplied by your CDS account and accept the required dataset terms before downloading. Keep credentials outside the repository.

How to set up the CDS API: https://cds.climate.copernicus.eu/how-to-api

### 2.2. Configure S3 access

HRL VLCC downloads from the Copernicus Data Space Ecosystem S3 interface (CDSE). Generate S3 keys in your CDSE account (see [Access to EO data via S3](https://documentation.dataspace.copernicus.eu/APIs/S3.html)) and store them in an `s3cmd`-style `.s3cfg` file (section `[default]` with `access_key` and `secret_key`) at:

```text
%USERPROFILE%/.s3cfg
```
as:
```text
[default]
access_key = <ACCESS KEY>
secret_key = <SECRET KEY>
```

Alternatively, set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in your environment, or point `source.settings.download.credentials` to another file. Keep credentials outside the repository.

## 3. Configure `pipeline.yml`

Edit the existing file in the repository root. Preserve its structure and use spaces for YAML indentation.

| Section | What to set |
| --- | --- |
| `source` | Data source (`agera5` or `hrl_vlcc`). Keep AgERA5 version `"2.0"`; adjust download settings and storage paths if needed. |
| `selection.spatial_extent` | Region name, selection CRS and bounding box (`x_min`, `y_min`, `x_max`, `y_max`). Coordinates must use the selection CRS. Alternatively, `tiles: [E40N32, ...]` selects EEA 100 km tiles in EPSG:3035 (tiled sources then use only those tiles). |
| `selection.period` | Inclusive start and end dates in `"YYYY-MM-DD"` format. For `hrl_vlcc`, complete calendar years are selected. |
| `selection.variables` | Source variable names, each with `frequency: day` (`agera5`). The supplied file includes temperature and precipitation. For `hrl_vlcc`, it is a plain list of yearly layer names. Currently supported: `crop_type`, `secondary_crop_type`, `main_crop_emergence`, `secondary_crop_emergence`. The download of any emergence dates layer triggers the download of its matching crop-type layer. |
| `selection.types` | Keep `[value]`; uncertainty is not implemented. |
| `processing.unit_conversions` | Enable or disable conversions. Currently supported: `kelvin_to_celsius`, assigned per variable. |
| `processing.temporal` | Optional aggregation to `dekad` (10 day period) or `month`, with `mean` or `sum` per variable. Select complete periods. |
| `processing.spatial` | Enable resampling with `method: nearest_neighbour`, or disable it to retain the source grid. |
| `processing.aggregate` | Optional, instead of `processing.spatial`: summarise fine source pixels (e.g. 10 m EO maps) into coarse target cells, without reprojection. Methods: `class_fraction` (categorical), `statistics` (continuous) and `date_statistics` (dates, per class of a stratifying layer); one method for all variables or one per variable. See `src/aggregate.py`, and `pipeline_hrl_example.yml` for the CLMS HRL VLCC crop layers (source `hrl_vlcc`). |
| `target` | For resampling or aggregation: target CRS, positive resolution in that CRS's units, and grid origin. Keep `reference_grid: null`. When both are disabled, set `crs`, `resolution` and `grid_origin` to `null`. |
| `output` | Output directory, unique `run_name`, and format: `NetCDF`, `CSV` or `GeoTIFF`. |
| `metadata` | Output title, description and author. |

Keep placeholder operations disabled: corrections, filter and soil layers.
The selection CRS describes your input bounding box; the target CRS describes the output grid.

**NOTE that currently, when using HRL VLCC as source, only processing.aggregate can be used while processing.unit_conversions, processing.temporal and processing.spatial should be disabled. And vice versa when AgERA5 is used as source.** 

**Paths are relative to `pipeline.yml`, not to the command prompt's working directory.** With the supplied configuration:

| Content | Location |
| --- | --- |
| Downloaded source data | `src/data/netcdf/` (for `agera5`) or `src/data/hrl/` (for `hrl_vlcc`) |
| Temporary files | `src/data/tmp/` |
| Download logs | `src/data/logs/` |
| Exported results | `output/<run_name>/` |

Required data directories are created during download. Generated data and output are excluded by `.gitignore`.

## 4. Check and run

Run these commands in order:

| Step | Command | Result |
| --- | --- | --- |
| Check environment | `python src/pipeline.py setup` | Checks required packages and versions. Does not install anything. |
| Review configuration | `python src/pipeline.py plan` | Shows the selection, processing, output and unsupported requests without downloading or writing files. |
| Download source data | `python src/pipeline.py download` | Downloads and validates source files. AgERA5 downloads cover complete calendar months. |
| Process and export | `python src/pipeline.py export` | Reads downloaded files, applies processing and writes results plus metadata. Does not download missing files. |

- Resolve any unsupported requests reported by `plan` before downloading or exporting.
- By default, `download` replaces incomplete or insufficient source data after staging and validation.
- Sources that support it (currently `hrl_vlcc`) can list what would be downloaded, and its size, without downloading:

  ```bat
  python src/pipeline.py download --dry-run --config pipeline_hrl_example.yml
  ```

- An existing export folder is never overwritten. Choose a new `output.run_name` for another export.
- After changing the region, period or variables, run `plan` and `download` again before exporting.

To use another configuration file, add `--config` to each command, for example:

```bat
python src/pipeline.py plan --config my_pipeline.yml
```

## 5. Update or extend the environment

If packages are missing or versions differ from `src/environment.yml`, run:

```bat
conda env update -n cafamore -f src/environment.yml
conda activate cafamore
python src/pipeline.py setup
```

If a required package is not yet in `environment.yml`, you can add it yourself before updating:

| Package location | Entry format |
| --- | --- |
| Under `dependencies` | `package=version` for a Conda Python package |
| Under the existing `pip:` list | `package==version` for a PyPI package |

Choose and test a compatible version. Keep the environment name `cafamore`.
Bare package names are accepted, but do not pin a version; other specification formats are currently unsupported by the checker.
`setup` checks declared versions and required imports, but does not guarantee that all package combinations are compatible.

## Optional: run the tests

From the repository root, with `cafamore` activated:

```bat
cd src
python -B -m unittest discover -s tests -v
cd ..
```
