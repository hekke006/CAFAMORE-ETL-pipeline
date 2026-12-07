"""Run a configurable extraction, transformation and export pipeline."""

import argparse
import inspect
from pathlib import Path
import subprocess
import sys

from aggregate import (aggregate, aggregate_dataset, describe as describe_aggregation,
                       enabled as aggregation_enabled)
from config import load_config, placeholders
from environment import bootstrap, ensure_requirements
from export import export, output_path
from resample import prepare_target_grid, resample, temporal_resample
from sources import get_source
from transform import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "setup", "download", "export"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "pipeline.yml")
    parser.add_argument("--no-install", action="store_true",
                        help="Compatibility option: all commands now check dependencies without installing.")
    download_options = parser.add_mutually_exclusive_group()
    download_options.add_argument("--keep-existing", action="store_true",
                                  help="For download only: stop rather than replace insufficient existing inputs.")
    download_options.add_argument("--replace-insufficient", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true",
                        help="For download only: list what would be downloaded, without downloading.")
    args = parser.parse_args()
    path = args.config.resolve()
    try:
        if (args.keep_existing or args.replace_insufficient) and args.action != "download":
            raise ValueError("--keep-existing and --replace-insufficient are available only with download.")
        if args.dry_run and args.action != "download":
            raise ValueError("--dry-run is available only with download.")
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        status = bootstrap(args.action, Path(__file__).resolve(), sys.argv[1:],
                           allow_install=False)
        if status is not None:
            raise SystemExit(status)
        config, start, end = load_config(path)
        source = get_source(config["source"]["name"])
        source.validate(config)
        pending = placeholders(config) + source.placeholders(config)
        aggregating = aggregation_enabled(config)
        resampling = config["processing"]["spatial"]["enabled"]
        if args.action == "plan":
            print(f"Configuration: {path}\nSource: {config['source']['name']}")
            print(f"Region: {config['selection']['spatial_extent']['name']}\nPeriod: {start} to {end}")
            conversions = config["processing"]["unit_conversions"]
            print("Variables:")
            for name in config["selection"]["variables"]:
                conversion = conversions.get("variables", {}).get(name) if conversions["enabled"] else None
                print(f"  {name}: conversion: {conversion or 'none'}")
            if config["processing"].get("temporal", {}).get("enabled", False):
                print("Temporal aggregation: " + str(config["processing"]["temporal"]))
            print("Output: " + str(output_path(config, path)))
            print("Format: " + config["output"]["format"])
            if aggregating:
                print("Spatial aggregation: " + describe_aggregation(config))
            elif resampling:
                target = config["target"]
                print(f"Resampling: {config['processing']['spatial']['method']}; "
                      f"CRS: {target['crs']}; resolution: {target['resolution']}; "
                      f"grid origin: {target.get('grid_origin')}")
            print("Pending: " + "; ".join(pending) if pending else "All requested operations are supported.")
            print("Plan only: no download or file changes.")
            return
        if args.action == "setup":
            versions = ensure_requirements(source, allow_install=False,
                                           output_format=config["output"]["format"],
                                           resampling=resampling, download=True)
            print(f"Environment ready for source: {config['source']['name']}")
            for package, version in versions.items():
                print(f"  {package}: {version}")
            return
        if pending:
            raise NotImplementedError("Requested placeholders: " + "; ".join(pending))
        target_grid = (prepare_target_grid(config["target"], config["selection"]["spatial_extent"])
                       if resampling or aggregating else None)
        if args.action == "export" and output_path(config, path).exists():
            raise FileExistsError(f"Output already exists: {output_path(config, path)}. Choose another run_name.")
        ensure_requirements(source, allow_install=False,
                            output_format=config["output"]["format"],
                            resampling=resampling, download=args.action == "download")
        if args.action == "download":
            options = {}
            if args.dry_run:
                if "dry_run" not in inspect.signature(source.download).parameters:
                    raise ValueError(f"Source {config['source']['name']} does not support --dry-run.")
                options["dry_run"] = True
            source.download(config, path, target_grid=target_grid,
                            replace_insufficient=not args.keep_existing, **options)
            return
        destination = output_path(config, path)
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}. Choose another run_name.")
        if aggregating and getattr(source, "tiled", False):
            # Tiled sources (e.g. 10 m EO tiles) are reduced tile by tile from disk and
            # never opened as one dataset; the adapter rejects transformations it cannot apply.
            dataset = aggregate(source, config, path, target_grid)
            export(dataset, config, path, source.provenance(config))
            return
        with source.open_dataset(config, path, target_grid=target_grid) as dataset:
            dataset = transform(dataset, config)
            dataset = temporal_resample(dataset, config)
            if aggregating:
                dataset = aggregate_dataset(dataset, config, target_grid,
                                            getattr(source, "variable_info", None))
            else:
                dataset = resample(dataset, config, target_grid=target_grid)
            export(dataset, config, path, source.provenance(config))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
