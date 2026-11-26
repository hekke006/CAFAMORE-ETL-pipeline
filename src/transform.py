"""Apply unit conversions, corrections and filters to a common dataset."""

from datetime import datetime, timezone


def kelvin_to_celsius(variable):
    """Validate and convert an absolute-temperature DataArray, including metadata."""
    import numpy as np

    if variable.attrs.get("units") != "K":
        raise ValueError(f"Unit conversion for {variable.name} requires source units K; "
                         f"found {variable.attrs.get('units')!r}.")
    if variable.dtype.kind not in "fiu":
        raise ValueError(f"Unit conversion variable {variable.name} must contain real numeric values.")
    converted = variable - 273.15
    converted.attrs = dict(variable.attrs, units="degC")
    for key in ("actual_range", "valid_range", "valid_min", "valid_max"):
        if key in converted.attrs:
            converted.attrs[key] = np.asarray(converted.attrs[key]) - 273.15
    # Do not reuse source packing for the converted values.
    converted.encoding = {}
    return converted


UNIT_CONVERSIONS = {"kelvin_to_celsius": kelvin_to_celsius}


def get_unit_conversion(conversion):
    """Resolve a configured method name to its conversion function."""
    if isinstance(conversion, str) and conversion in UNIT_CONVERSIONS:
        return UNIT_CONVERSIONS[conversion]
    raise ValueError(f"Unknown unit conversion: {conversion!r}.")


def validate_unit_conversions(config):
    """Validate per-variable conversion names; None disables a conversion."""
    settings = config["processing"]["unit_conversions"]
    if not settings["enabled"]:
        return
    if set(settings) != {"enabled", "variables"}:
        raise ValueError("unit_conversions must contain exactly enabled and variables.")
    variables = settings.get("variables")
    if not isinstance(variables, dict):
        raise ValueError("unit_conversions.variables must be a mapping.")
    for name, conversion in variables.items():
        if name not in config["selection"]["variables"]:
            raise ValueError(f"Unit conversion variable {name} must be selected.")
        if conversion is not None:
            get_unit_conversion(conversion)


def placeholders(config):
    """List transformations awaiting implementation."""
    processing = config["processing"]
    pending = [name for name in ("filter",) if processing[name]["enabled"]]
    pending.extend(f"corrections.{name}" for name, settings in
                   processing["corrections"].items() if settings["enabled"])
    return pending


def transform(dataset, config):
    """Preserve data unless a supported transformation is requested."""
    pending = placeholders(config)
    if pending:
        raise NotImplementedError("Requested transformations: " + "; ".join(pending))
    validate_unit_conversions(config)
    settings = config["processing"]["unit_conversions"]
    if not settings["enabled"]:
        return dataset
    requested = [(name, conversion) for name, conversion in settings["variables"].items()
                 if conversion is not None]
    if not requested:
        return dataset
    for name, conversion in requested:
        if name not in dataset.data_vars:
            raise ValueError(f"Unit conversion variable {name} is missing from the dataset.")
    dataset = dataset.copy(deep=False)
    now = datetime.now(timezone.utc).isoformat()
    history = [str(dataset.attrs.get("history", ""))]
    for name, conversion in requested:
        method = get_unit_conversion(conversion)
        source_units = dataset[name].attrs.get("units")
        dataset[name] = method(dataset[name])
        history.append(f"{now}: unit conversion {source_units} to {dataset[name].attrs.get('units')} "
                       f"using {method.__name__}: {name}")
    dataset.attrs["history"] = "\n".join(history).strip()
    return dataset
