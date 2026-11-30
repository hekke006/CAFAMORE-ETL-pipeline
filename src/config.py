"""Load and validate source-independent pipeline configuration."""

from datetime import date
from spatial import selection_bounds


def load_config(path):
    """Read YAML without writing files or contacting services."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required in the active Python environment.") from exc
    with path.open(encoding="utf-8") as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML: {exc}") from exc
    start, end = validate_config(config)
    return config, start, end


def validate_config(config):
    """Validate common selections, processing flags and output choices."""
    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping.")
    if "etl" in config or "region" in config:
        raise ValueError("Use the source/selection/processing/target/output configuration layout.")
    if not isinstance(config["source"]["name"], str):
        raise ValueError("source.name must be a string.")
    selection = config["selection"]
    start = date.fromisoformat(str(selection["period"]["start_date"]))
    end = date.fromisoformat(str(selection["period"]["end_date"]))
    if start > end:
        raise ValueError("start_date must be on or before end_date.")
    extent = selection["spatial_extent"]
    selection_bounds(extent)
    variables = selection["variables"]
    if (not isinstance(variables, (list, dict)) or not variables
            or any(not isinstance(name, str) or not name for name in variables)
            or len(variables) != len(set(variables))):
        raise ValueError("variables must be a non-empty mapping of variable settings or a list of unique names.")
    types = selection["types"]
    if (not isinstance(types, list) or not types
            or any(item not in ("value", "uncertainty") for item in types)
            or len(types) != len(set(types))):
        raise ValueError("types must select value and/or uncertainty without duplicates.")
    processing = config["processing"]
    allowed = {"unit_conversions", "corrections", "filter", "spatial", "soil_layers"}
    optional = {"temporal", "aggregate"}
    if set(processing) - optional != allowed:
        raise ValueError("processing must contain exactly: " + ", ".join(sorted(allowed))
                         + " (optional: " + ", ".join(sorted(optional)) + ")")
    for name in ("unit_conversions", "filter", "spatial", "soil_layers"):
        if type(processing[name]["enabled"]) is not bool:
            raise ValueError(f"processing.{name}.enabled must be true or false.")
    for name, settings in processing["corrections"].items():
        if type(settings["enabled"]) is not bool:
            raise ValueError(f"processing.corrections.{name}.enabled must be true or false.")
    from transform import validate_unit_conversions
    validate_unit_conversions(config)
    output = config["output"]
    if output["format"] not in ("NetCDF", "CSV", "GeoTIFF"):
        raise ValueError("Output format must be NetCDF, CSV or GeoTIFF.")
    name = output["run_name"]
    if not isinstance(name, str) or not name or any(c not in
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("run_name may contain only letters, numbers, '_' and '-'.")
    if not isinstance(output["directory"], str) or not output["directory"]:
        raise ValueError("output.directory must be a non-empty path.")
    for key in ("title", "description", "author"):
        if not isinstance(config["metadata"][key], str):
            raise ValueError(f"metadata.{key} must be a string.")
    for key in ("crs", "resolution", "reference_grid"):
        if key not in config["target"]:
            raise ValueError(f"Missing target.{key}.")
    from resample import validate_resampling
    validate_resampling(config)
    from resample import validate_temporal
    validate_temporal(config)
    from aggregate import validate_aggregation
    validate_aggregation(config)
    return start, end


def placeholders(config):
    """Collect unimplemented processing requests before accessing source data."""
    from resample import placeholders as resampling_placeholders
    from transform import placeholders as transformation_placeholders

    return transformation_placeholders(config) + resampling_placeholders(config)
