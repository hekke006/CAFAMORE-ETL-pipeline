"""Aggregate fine-resolution rasters to a coarser target grid.

This module complements resample.py. Resampling maps a source grid onto a target grid
of similar resolution; aggregation summarises many fine source pixels (e.g. 10 m Earth
observation maps or 250 m soil maps) into each coarse target cell (e.g. 1-50 km).

Design
------
Every aggregation method is a *reducer* with two steps:

* ``update``: reduce a block of source pixels to additive statistics per target cell
  (class counts, sums, sums of squares, minima, maxima). Each statistic is a "plane"
  combined with ``sum``, ``min`` or ``max``, so partial results from tiles, strips or
  worker processes can be merged in any order.
* ``finalize``: derive output layers (fractions, means, standard deviations) only after
  all partial results have been merged.

Source pixels are assigned to the target cell containing their centre. This is exact
when target cell edges coincide with source pixel edges (e.g. 10 m pixels and an
EPSG:3035 grid with origin [0, 0] and any multiple of 10 m as resolution). Pixels whose
centre falls outside the target grid are ignored. Aggregation never reprojects: the
source must already be in the target CRS. To obtain another output CRS, aggregate in
the source CRS and resample the coarse result in a second run.

Two kinds of sources can be aggregated:

* Tiled adapters (module attribute ``tiled = True``), whose tiles are read from disk tile
  by tile, optionally in parallel. Besides the common adapter contract they provide
    - ``variable_info(name)`` -> dict with
        kind: "categorical" or "continuous",
        legend (categorical): list of {"code", "label", "background", "excluded"} entries;
          excluded codes (e.g. "status could not be determined" flags) are reported as
          a share of the cell but left out of every other fraction and denominator,
          codes absent from the legend are treated as no data,
        foreground_name (categorical, optional): name of the non-background group,
        units, long_name, valid_min, valid_max (continuous, optional),
        uncertainty: None or {"name", "valid_min", "valid_max", "units", "long_name"}.
    - ``list_tiles(config, path, target_grid)`` -> list of dicts with
        year, variable, value (GeoTIFF path) and uncertainty (GeoTIFF path or None).
* Regular adapters, whose ``open_dataset`` result is aggregated in memory with
  ``aggregate_dataset`` (one output slice per time step). Variables are treated as
  continuous unless the adapter provides ``variable_info``.

Available methods (``processing.aggregate.method``: one name for all variables, or a
mapping {variable: method} naming every selected variable):

* ``class_fraction`` (categorical): share of each class per cell, the foreground share
  and, with the uncertainty type selected, the mean of the uncertainty layer per class.
* ``statistics`` (continuous): any of mean, std, min, max and sum per cell.
* ``date_statistics`` (date, e.g. YYDOY emergence dates): median, percentiles, mean and
  std of the date per cell, per class of a stratifying layer (variable_info "stratify_by",
  given to list_tiles as the tile's "strata" layer) and for all those classes together.

Output layers are named <variable>_<layer>, e.g. crop_type_fraction_wheat or
main_crop_emergence_median_maize.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import math
import os
import re

from spatial import coordinate_units, parse_crs, spatial_dimensions


COMMON_DEFAULTS = {"method": "class_fraction", "min_valid_fraction": 0.0, "workers": 1,
                   "strip_rows": 1000, "cell_codes": False}
MEMORY_WARNING_BYTES = 2 * 1024 ** 3
MAX_PIXELS_PER_CELL = 2 ** 32 - 1  # counts are accumulated as uint32 on the target grid
LOCAL_DTYPES = {"count": "int64", "float": "float64"}
GLOBAL_DTYPES = {"count": "uint32", "float": "float64"}


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


# ---------------------------------------------------------------------------
# Reducers
# ---------------------------------------------------------------------------

class Reducer:
    """Base class. Subclasses define kind, OPTIONS, planes, update and finalize."""

    kind = None
    OPTIONS = {}

    def __init__(self, variable, info, options, roles):
        self.variable = variable
        self.info = info
        self.options = options
        self.roles = set(roles)

    @classmethod
    def validate(cls, options):
        """Validate method-specific options (common options are checked elsewhere)."""

    @classmethod
    def describe(cls, options):
        return cls.__name__

    def required_layers(self):
        """Roles besides value (and optional uncertainty) that every tile must provide."""
        return set()

    def planes(self):
        """Return {name: (dtype kind "count"|"float", depth, combine "sum"|"min"|"max")}."""
        raise NotImplementedError

    def update(self, sums, cell, layers):
        """Add one block. cell: int array of local cell indices (-1 = outside the grid);
        layers: {role: (array, nodata)} with arrays of the same shape as cell."""
        raise NotImplementedError

    def finalize(self, sums, pixels_per_cell):
        """Return {layer name: (2-D array, attrs)} from merged planes of shape (h, w, depth)."""
        raise NotImplementedError

    # Shared helpers -------------------------------------------------------

    def empty(self, ncell, local=True):
        """Allocate flat (local) or 3-D (global, ncell = (h, w)) arrays for every plane."""
        import numpy as np

        arrays = {}
        for name, (kind, depth, combine) in self.planes().items():
            dtype = (LOCAL_DTYPES if local else GLOBAL_DTYPES)[kind]
            shape = ncell * depth if local else (*ncell, depth)
            fill = {"sum": 0, "min": np.inf, "max": -np.inf}[combine]
            arrays[name] = np.full(shape, fill, dtype=dtype)
        return arrays

    def merge(self, target, part, rows, cols):
        """Merge a reshaped local result into the global planes (in place)."""
        import numpy as np

        for name, (kind, depth, combine) in self.planes().items():
            local = part[name].reshape(rows.stop - rows.start, cols.stop - cols.start, depth)
            view = target[name][rows, cols]
            if combine == "sum":
                view += local.astype(view.dtype, copy=False)
            elif combine == "min":
                np.minimum(view, local, out=view)
            else:
                np.maximum(view, local, out=view)

    @staticmethod
    def keep_mask(n_valid, pixels_per_cell, min_valid_fraction):
        valid_fraction = n_valid / pixels_per_cell
        return valid_fraction, valid_fraction >= min_valid_fraction

    @staticmethod
    def uncertainty_values(layers, valid, unc):
        """Return (usable mask, float values) of the uncertainty layer, or None."""
        import numpy as np

        if "uncertainty" not in layers:
            return None
        values, nodata = layers["uncertainty"]
        values = np.asarray(values, dtype="float64")
        usable = valid & np.isfinite(values)
        if nodata is not None:
            usable &= values != nodata
        if unc.get("valid_min") is not None:
            usable &= values >= unc["valid_min"]
        if unc.get("valid_max") is not None:
            usable &= values <= unc["valid_max"]
        return usable, values


class ClassFraction(Reducer):
    """Share of each class per target cell (categorical sources)."""

    kind = "categorical"
    OPTIONS = {"denominator": "valid"}
    DENOMINATORS = ("valid", "foreground", "cell")

    def __init__(self, variable, info, options, roles):
        import numpy as np

        super().__init__(variable, info, options, roles)
        legend = info["legend"]
        codes = [int(entry["code"]) for entry in legend]
        if len(codes) != len(set(codes)) or min(codes) < 0:
            raise ValueError(f"Legend of {variable} must contain unique non-negative codes.")
        self.nclass = len(codes)
        self.lut = np.full(max(max(codes) + 1, 256), self.nclass, dtype="int64")
        self.lut[codes] = np.arange(self.nclass)
        self.unc = info.get("uncertainty") if "uncertainty" in self.roles else None

    @classmethod
    def validate(cls, options):
        if options["denominator"] not in cls.DENOMINATORS:
            raise ValueError("processing.aggregate.denominator must be one of: " + ", ".join(cls.DENOMINATORS))

    @classmethod
    def describe(cls, options):
        return (f"class_fraction (denominator: {options['denominator']}, "
                f"min valid fraction: {options['min_valid_fraction']})")

    def planes(self):
        planes = {"counts": ("count", self.nclass, "sum")}
        if self.unc:
            planes["unc_sum"] = ("float", self.nclass, "sum")
            planes["unc_count"] = ("count", self.nclass, "sum")
        return planes

    def classes(self, codes, nodata):
        """Map codes to class indices; nodata, unknown and non-integer codes -> nclass."""
        import numpy as np

        codes = np.asarray(codes)
        if codes.dtype.kind == "f":
            integral = np.isfinite(codes) & (codes == np.round(codes))
            codes = np.where(integral, codes, -1)
        codes = codes.astype("int64")
        inside = (codes >= 0) & (codes < self.lut.size)
        classes = np.where(inside, self.lut[np.clip(codes, 0, self.lut.size - 1)], self.nclass)
        if nodata is not None and math.isfinite(nodata):
            classes = np.where(codes == int(nodata), self.nclass, classes)
        return classes

    def update(self, sums, cell, layers):
        import numpy as np

        codes, nodata = layers["value"]
        classes = self.classes(codes, nodata)
        valid = (classes < self.nclass) & (cell >= 0)
        index = (cell * self.nclass + classes)[valid]
        sums["counts"] += np.bincount(index, minlength=sums["counts"].size)
        if self.unc:
            found = self.uncertainty_values(layers, valid, self.unc)
            if found is not None:
                usable, values = found
                index = (cell * self.nclass + classes)[usable]
                sums["unc_sum"] += np.bincount(index, weights=values[usable], minlength=sums["unc_sum"].size)
                sums["unc_count"] += np.bincount(index, minlength=sums["unc_count"].size)

    def finalize(self, sums, pixels_per_cell):
        import numpy as np

        counts = sums["counts"]
        legend = self.info["legend"]
        denominator_name = self.options["denominator"]
        excluded = np.array([bool(entry.get("excluded")) for entry in legend])
        background = np.array([bool(entry.get("background")) for entry in legend]) | excluded
        foreground_name = slug(self.info.get("foreground_name", "foreground"))
        n_valid = counts[:, :, ~excluded].sum(axis=2)
        n_foreground = counts[:, :, ~background].sum(axis=2)
        valid_fraction, keep = self.keep_mask(n_valid, pixels_per_cell, self.options["min_valid_fraction"])
        denominator = {"valid": n_valid, "foreground": n_foreground,
                       "cell": np.full(n_valid.shape, pixels_per_cell)}[denominator_name]
        usable = keep & (denominator > 0)
        scale = np.where(usable, 1.0 / np.where(denominator > 0, denominator, 1), np.nan)
        layers = {
            "valid_fraction": (valid_fraction.astype("float32"), {
                "units": "1", "long_name": "share of the cell covered by valid source pixels"}),
            f"{foreground_name}_fraction": (
                np.where(keep & (n_valid > 0), n_foreground / np.where(n_valid > 0, n_valid, 1),
                         np.nan).astype("float32"),
                {"units": "1", "long_name": f"{foreground_name} share of valid pixels"}),
            "n_valid": (n_valid.astype("uint32"), {
                "units": "1", "long_name": "number of valid source pixels in the cell"}),
        }
        for index, entry in enumerate(legend):
            if excluded[index]:
                # Share of the whole cell, so it reads alongside valid_fraction.
                layers[f"fraction_{slug(entry['label'])}"] = (
                    (counts[:, :, index] / pixels_per_cell).astype("float32"), {
                        "units": "1", "class_code": int(entry["code"]), "class_label": entry["label"],
                        "long_name": f"{entry['label']} share of the cell (all pixels)",
                        "comment": "Excluded from the other class fractions and from valid_fraction."})
                continue
            if denominator_name == "foreground" and background[index]:
                continue
            layers[f"fraction_{slug(entry['label'])}"] = ((counts[:, :, index] * scale).astype("float32"), {
                "units": "1", "class_code": int(entry["code"]), "class_label": entry["label"],
                "long_name": f"{entry['label']} share of the cell ({denominator_name} pixels)"})
        if self.unc:
            unc = self.unc
            note = ("Mean of the source uncertainty/confidence layer over the pixels of the class. "
                    "A map-quality indicator, not an uncertainty of the class fraction.")
            unc_sum, unc_count = sums["unc_sum"], sums["unc_count"]
            fg_sum = unc_sum[:, :, ~background].sum(axis=2)
            fg_count = unc_count[:, :, ~background].sum(axis=2)
            mean = np.where(keep & (fg_count > 0), fg_sum / np.where(fg_count > 0, fg_count, 1), np.nan)
            layers[f"{unc['name']}_mean_{foreground_name}"] = (mean.astype("float32"), {
                "units": unc["units"], "comment": note,
                "long_name": f"mean {unc['long_name']} over {foreground_name} pixels"})
            for index, entry in enumerate(legend):
                if background[index]:
                    continue
                count = unc_count[:, :, index]
                mean = np.where(keep & (count > 0), unc_sum[:, :, index] / np.where(count > 0, count, 1), np.nan)
                layers[f"{unc['name']}_mean_{slug(entry['label'])}"] = (mean.astype("float32"), {
                    "units": unc["units"], "class_code": int(entry["code"]), "class_label": entry["label"],
                    "comment": note, "long_name": f"mean {unc['long_name']} of {entry['label']} pixels"})
        return layers


class Statistics(Reducer):
    """Mean, standard deviation, minimum, maximum and/or sum per cell (continuous sources)."""

    kind = "continuous"
    STATISTICS = ("mean", "std", "min", "max", "sum")
    OPTIONS = {"statistics": ["mean"]}

    @classmethod
    def validate(cls, options):
        stats = options["statistics"]
        if (not isinstance(stats, list) or not stats or len(stats) != len(set(stats))
                or any(item not in cls.STATISTICS for item in stats)):
            raise ValueError("processing.aggregate.statistics must be a non-empty list of: "
                             + ", ".join(cls.STATISTICS))

    @classmethod
    def describe(cls, options):
        return (f"statistics ({', '.join(options['statistics'])}; "
                f"min valid fraction: {options['min_valid_fraction']})")

    def __init__(self, variable, info, options, roles):
        super().__init__(variable, info, options, roles)
        self.stats = options["statistics"]
        self.unc = info.get("uncertainty") if "uncertainty" in self.roles else None

    def planes(self):
        planes = {"n": ("count", 1, "sum")}
        if {"mean", "std", "sum"} & set(self.stats):
            planes["sum"] = ("float", 1, "sum")
        if "std" in self.stats:
            planes["sumsq"] = ("float", 1, "sum")
        if "min" in self.stats:
            planes["min"] = ("float", 1, "min")
        if "max" in self.stats:
            planes["max"] = ("float", 1, "max")
        if self.unc:
            planes["unc_sum"] = ("float", 1, "sum")
            planes["unc_n"] = ("count", 1, "sum")
        return planes

    def update(self, sums, cell, layers):
        import numpy as np

        values, nodata = layers["value"]
        values = np.asarray(values, dtype="float64")
        valid = (cell >= 0) & np.isfinite(values)
        if nodata is not None:
            valid &= values != nodata
        if self.info.get("valid_min") is not None:
            valid &= values >= self.info["valid_min"]
        if self.info.get("valid_max") is not None:
            valid &= values <= self.info["valid_max"]
        index, data = cell[valid], values[valid]
        size = sums["n"].size
        sums["n"] += np.bincount(index, minlength=size)
        if "sum" in sums:
            sums["sum"] += np.bincount(index, weights=data, minlength=size)
        if "sumsq" in sums:
            sums["sumsq"] += np.bincount(index, weights=data * data, minlength=size)
        if "min" in sums:
            np.minimum.at(sums["min"], index, data)
        if "max" in sums:
            np.maximum.at(sums["max"], index, data)
        if self.unc:
            found = self.uncertainty_values(layers, valid, self.unc)
            if found is not None:
                usable, unc_values = found
                sums["unc_sum"] += np.bincount(cell[usable], weights=unc_values[usable], minlength=size)
                sums["unc_n"] += np.bincount(cell[usable], minlength=size)

    def finalize(self, sums, pixels_per_cell):
        import numpy as np

        units = self.info.get("units", "")
        long_name = self.info.get("long_name", self.variable)
        n = sums["n"][:, :, 0].astype("float64")
        valid_fraction, keep = self.keep_mask(n, pixels_per_cell, self.options["min_valid_fraction"])
        ok = keep & (n > 0)
        safe_n = np.where(n > 0, n, 1)
        prefix = self.variable
        layers = {
            f"{prefix}_valid_fraction": (valid_fraction.astype("float32"), {
                "units": "1", "long_name": f"share of the cell covered by valid {long_name} pixels"}),
            f"{prefix}_n_valid": (n.astype("uint32"), {
                "units": "1", "long_name": f"number of valid {long_name} pixels in the cell"}),
        }
        mean = sums["sum"][:, :, 0] / safe_n if "sum" in sums else None
        for stat in self.stats:
            if stat == "mean":
                values = mean
            elif stat == "sum":
                values = sums["sum"][:, :, 0]
            elif stat == "std":
                variance = sums["sumsq"][:, :, 0] / safe_n - mean * mean
                values = np.sqrt(np.maximum(variance, 0.0))
            else:
                values = sums[stat][:, :, 0]
            attrs = {"units": units, "cell_methods": f"area: {stat if stat != 'std' else 'standard_deviation'}",
                     "long_name": f"{stat} of {long_name} over valid pixels in the cell"}
            if stat == "std":
                attrs["comment"] = "Population standard deviation (ddof=0) of source pixel values."
            layers[f"{prefix}_{stat}"] = (np.where(ok, values, np.nan).astype("float32"), attrs)
        if self.unc:
            unc_n = sums["unc_n"][:, :, 0]
            mean_unc = np.where(keep & (unc_n > 0), sums["unc_sum"][:, :, 0] / np.where(unc_n > 0, unc_n, 1), np.nan)
            layers[f"{prefix}_{self.unc['name']}_mean"] = (mean_unc.astype("float32"), {
                "units": self.unc["units"], "long_name": f"mean {self.unc['long_name']} over valid pixels",
                "comment": "Average of per-pixel uncertainty; not propagated to the cell statistic."})
        return layers


class DateStatistics(Reducer):
    """Date statistics per cell and per class of a stratifying categorical layer.

    Dates are converted to days relative to 1 January of the season year (``info["season"]``;
    negative = previous year), a linear scale on which means and quantiles are valid. With
    ``info["strata"]`` (variable_info of the stratifying layer, e.g. the crop type for the
    main crop emergence), statistics are computed for every selected class and for their
    union; only dates on pixels of a selected class are counted. Median and percentiles
    come from a per-cell histogram (resolution ``bin_days``), which can be merged across
    tiles; mean and standard deviation are exact. Quantiles are grouped-data quantiles (where
    the cumulative distribution, linear within bins, reaches q); for few pixels with gaps
    they can differ from numpy's sample quantiles. min_valid_fraction is not applied: use
    min_pixels.
    """

    kind = "date"
    OPTIONS = {"date_statistics": ["median", "p25", "p75", "mean"], "bin_days": 5, "min_pixels": 1}
    STATISTICS = ("mean", "std", "median", "p10", "p25", "p75", "p90")
    RANGE = (-184, 366)  # days relative to 1 January of the season year: 1 July (year - 1) to 31 Dec
    ENCODINGS = ("YYDOY",)

    @classmethod
    def validate(cls, options):
        stats = options["date_statistics"]
        if (not isinstance(stats, list) or not stats or len(stats) != len(set(stats))
                or any(item not in cls.STATISTICS for item in stats)):
            raise ValueError("processing.aggregate.date_statistics must be a non-empty list of: "
                             + ", ".join(cls.STATISTICS))
        if type(options["bin_days"]) is not int or not 1 <= options["bin_days"] <= 31:
            raise ValueError("processing.aggregate.bin_days must be an integer from 1 to 31.")
        if type(options["min_pixels"]) is not int or options["min_pixels"] < 1:
            raise ValueError("processing.aggregate.min_pixels must be a positive integer.")

    @classmethod
    def describe(cls, options):
        return (f"date_statistics ({', '.join(options['date_statistics'])}; {options['bin_days']}-day "
                f"histogram; min pixels: {options['min_pixels']})")

    def __init__(self, variable, info, options, roles):
        import numpy as np

        super().__init__(variable, info, options, roles)
        if info.get("encoding") not in self.ENCODINGS:
            raise ValueError(f"Date encoding {info.get('encoding')!r} of {variable} is not supported; "
                             f"available: {', '.join(self.ENCODINGS)}.")
        self.season = int(info["season"])
        self.stats = options["date_statistics"]
        self.width = options["bin_days"]
        self.nbins = math.ceil((self.RANGE[1] - self.RANGE[0]) / self.width)
        strata = info.get("strata")
        if strata:
            legend = {int(entry["code"]): entry for entry in strata["legend"]}
            codes = info.get("stratify_codes") or [code for code, entry in legend.items()
                                                   if not entry.get("background") and not entry.get("excluded")]
            if any(code not in legend for code in codes):
                raise ValueError(f"stratify_codes of {variable} must be codes of the {info['stratify_by']} legend.")
            self.labels = [slug(legend[code]["label"]) for code in codes]
            self.lut = np.full(max(max(codes) + 1, 256), len(codes), dtype="int64")
            self.lut[codes] = np.arange(len(codes))
            self.labels.append(slug(strata.get("foreground_name", "all")))
        else:
            self.lut = None
            self.labels = ["all"]
        self.ngroup = len(self.labels)  # selected classes, then their union

    def required_layers(self):
        return {"strata"} if self.lut is not None else set()

    def planes(self):
        planes = {"hist": ("count", self.ngroup * self.nbins, "sum")}
        if {"mean", "std"} & set(self.stats):
            planes["sum"] = ("float", self.ngroup, "sum")
        if "std" in self.stats:
            planes["sumsq"] = ("float", self.ngroup, "sum")
        return planes

    def decode(self, values):
        """YYDOY -> (days relative to 1 January of the season year, usable mask)."""
        import numpy as np

        values = np.asarray(values)
        if values.dtype.kind == "f":
            values = np.where(np.isfinite(values), values, -1)
        values = values.astype("int64")
        year, doy = 2000 + values // 1000, values % 1000
        leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
        usable = (values > 0) & (doy >= 1) & (doy <= 365 + leap) & (year >= 2000) & (year <= 2099)
        year = np.where(usable, year, self.season)
        start = (year - 1970).astype("datetime64[Y]").astype("datetime64[D]")
        days = (start - np.datetime64(f"{self.season}-01-01", "D")).astype("int64") + doy - 1
        usable &= (days >= self.RANGE[0]) & (days < self.RANGE[1])
        return days, usable

    def update(self, sums, cell, layers):
        import numpy as np

        days, usable = self.decode(layers["value"][0])
        usable &= cell >= 0
        last = self.ngroup - 1
        if self.lut is not None:
            codes = np.asarray(layers["strata"][0])
            if codes.dtype.kind == "f":
                codes = np.where(np.isfinite(codes), codes, -1)
            codes = codes.astype("int64")
            inside = (codes >= 0) & (codes < self.lut.size)
            group = np.where(inside, self.lut[np.clip(codes, 0, self.lut.size - 1)], last)
            usable &= group < last
            groups = (group, np.full(group.shape, last))
        else:
            groups = (np.zeros(cell.shape, dtype="int64"),)
        bins = (days - self.RANGE[0]) // self.width
        for group in groups:
            slot = (cell * self.ngroup + group)[usable]
            sums["hist"] += np.bincount(slot * self.nbins + bins[usable], minlength=sums["hist"].size)
            if "sum" in sums:
                sums["sum"] += np.bincount(slot, weights=days[usable], minlength=sums["sum"].size)
            if "sumsq" in sums:
                sums["sumsq"] += np.bincount(slot, weights=days[usable] ** 2, minlength=sums["sumsq"].size)

    def quantile(self, hist, n, q):
        """Linear interpolation within histogram bins; days follow the day-number convention."""
        import numpy as np

        cum = hist.cumsum(axis=-1)
        target = q * n
        index = np.argmax(cum >= target[..., None], axis=-1)
        before = np.take_along_axis(cum, np.maximum(index - 1, 0)[..., None], axis=-1)[..., 0]
        before = np.where(index > 0, before, 0)
        count = np.take_along_axis(hist, index[..., None], axis=-1)[..., 0]
        within = (target - before) / np.where(count > 0, count, 1)
        return self.RANGE[0] + (index + within) * self.width - 0.5

    def finalize(self, sums, pixels_per_cell):
        import numpy as np

        h, w = sums["hist"].shape[:2]
        hist = sums["hist"].reshape(h, w, self.ngroup, self.nbins).astype("int64")
        n = hist.sum(axis=-1)
        ok = n >= self.options["min_pixels"]
        safe = np.where(n > 0, n, 1)
        long_name = self.info.get("long_name", self.variable)
        reference = f"days relative to 1 January of the season year ({self.season}); negative = previous year"
        note = (f"Median and percentiles from a {self.width}-day histogram (resolution {self.width} days); "
                "mean and standard deviation are exact.")
        layers = {}
        for index, label in enumerate(self.labels):
            where = "all selected classes" if index == self.ngroup - 1 and self.lut is not None else label
            layers[f"n_{label}"] = (n[:, :, index].astype("uint32"), {
                "units": "1", "long_name": f"number of {long_name} pixels with a valid date ({where})"})
            for stat in self.stats:
                if stat == "mean":
                    values = sums["sum"][:, :, index] / safe[:, :, index]
                elif stat == "std":
                    mean = sums["sum"][:, :, index] / safe[:, :, index]
                    values = np.sqrt(np.maximum(sums["sumsq"][:, :, index] / safe[:, :, index] - mean * mean, 0))
                else:
                    q = 0.5 if stat == "median" else int(stat[1:]) / 100
                    values = self.quantile(hist[:, :, index], n[:, :, index], q)
                layers[f"{stat}_{label}"] = (np.where(ok[:, :, index], values, np.nan).astype("float32"), {
                    "units": "days", "long_name": f"{stat} of {long_name} ({where})",
                    "reference": reference, "comment": note, "season_year": self.season})
        return layers


METHODS = {"class_fraction": ClassFraction, "statistics": Statistics, "date_statistics": DateStatistics}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def settings(config):
    """Return aggregation settings with defaults; None when aggregation is disabled."""
    block = config["processing"].get("aggregate")
    # Malformed blocks count as disabled here; validate_aggregation reports them.
    if not isinstance(block, dict) or block.get("enabled") is not True:
        return None
    method_defaults = {}
    for name in sorted(method_names(block.get("method", COMMON_DEFAULTS["method"]))):
        method_defaults.update(METHODS[name].OPTIONS if name in METHODS else {})
    return {**COMMON_DEFAULTS, **method_defaults,
            **{key: value for key, value in block.items() if key != "enabled"}}


def method_names(method):
    """Method names used by a method setting (a name or a {variable: name} mapping)."""
    if isinstance(method, str):
        return {method}
    return set(method.values()) if isinstance(method, dict) else set()


def method_for(options, variable):
    method = options["method"]
    return method if isinstance(method, str) else method[variable]


def enabled(config):
    return settings(config) is not None


def check_kinds(config, variable_info):
    """Reject variables whose kind does not match their method (for adapters' validate)."""
    options = settings(config)
    if options is None:
        return
    for variable in config["selection"]["variables"]:
        method = method_for(options, variable)
        kind = variable_info(variable)["kind"]
        if METHODS[method].kind != kind:
            raise ValueError(f"Aggregation method {method} requires {METHODS[method].kind} data; {variable} is "
                             f"{kind}. Set processing.aggregate.method per variable, e.g. "
                             f"{{{variable}: {next(n for n, m in METHODS.items() if m.kind == kind)}}}.")


def validate_aggregation(config):
    """Validate the processing.aggregate block without touching data."""
    block = config["processing"].get("aggregate")
    if block is None:
        return
    if not isinstance(block, dict) or type(block.get("enabled")) is not bool:
        raise ValueError("processing.aggregate.enabled must be true or false.")
    if not block["enabled"]:
        return
    method = block.get("method", COMMON_DEFAULTS["method"])
    if isinstance(method, dict):
        if set(method) != set(config["selection"]["variables"]):
            raise ValueError("processing.aggregate.method as a mapping must name every selected variable "
                             "(and only those).")
    elif not isinstance(method, str):
        raise ValueError("processing.aggregate.method must be a method name or a {variable: method} mapping.")
    names = method_names(method)
    unknown_methods = sorted(str(name) for name in names if name not in METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown aggregation method {', '.join(unknown_methods)}. Available: {', '.join(METHODS)}")
    known = set(COMMON_DEFAULTS) | {"enabled"}
    for name in names:
        known |= set(METHODS[name].OPTIONS)
    unknown = set(block) - known
    if unknown:
        raise ValueError(f"Unknown processing.aggregate settings for method {', '.join(sorted(names))}: "
                         + ", ".join(sorted(unknown)))
    options = settings(config)
    value = options["min_valid_fraction"]
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("processing.aggregate.min_valid_fraction must be between 0 and 1.")
    for key in ("workers", "strip_rows"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"processing.aggregate.{key} must be a positive integer.")
    if type(options["cell_codes"]) is not bool:
        raise ValueError("processing.aggregate.cell_codes must be true or false.")
    for name in names:
        METHODS[name].validate(options)
    if config["processing"]["spatial"]["enabled"]:
        raise ValueError("Enable either processing.spatial (resampling) or processing.aggregate, not both.")
    if config["target"].get("reference_grid") is None:
        crs = parse_crs(config["target"]["crs"])
        if not crs.is_projected:
            raise ValueError("Aggregation requires a projected target CRS (e.g. EPSG:3035).")


def describe(config):
    """Human-readable description used in plan output and provenance."""
    options = settings(config)
    target = config["target"]
    method = options["method"]
    if isinstance(method, str):
        methods = METHODS[method].describe(options)
    else:
        methods = "; ".join(f"{variable}: {METHODS[name].describe(options)}" for variable, name in method.items())
    return (f"{methods}; to {target['crs']}; {target['resolution']} m cells; grid origin "
            f"{tuple(target['grid_origin'])}; source pixels assigned by cell centre; no reprojection")


# ---------------------------------------------------------------------------
# Reading blocks and assigning pixels to cells
# ---------------------------------------------------------------------------

def same_crs(first, second):
    """Compare CRSs by EPSG code when available (WKT round trips are not always equal)."""
    first, second = parse_crs(first), parse_crs(second)
    codes = (first.to_epsg(), second.to_epsg())
    if None not in codes:
        return codes[0] == codes[1]
    return first == second or first.to_dict() == second.to_dict()


class ArrayReader:
    """In-memory north-up raster with square pixels: geometry = (pixel, left, top)."""

    def __init__(self, array, pixel, left, top, nodata=None, name="array"):
        self.array, self.geometry, self.nodata, self.name = array, (pixel, left, top), nodata, name
        self.shape = array.shape

    def read(self, r0, r1, c0, c1):
        return self.array[r0:r1, c0:c1], self.nodata

    def close(self):
        pass


class FileReader:
    """Single-band raster file read in windows; checks CRS and pixel geometry."""

    def __init__(self, path, crs):
        import rasterio

        self.name = str(path)
        self.source = rasterio.open(path)
        try:
            if not same_crs(self.source.crs, crs):
                raise ValueError(f"{path}: CRS {self.source.crs} differs from target {crs}; "
                                 "aggregation does not reproject.")
            transform = self.source.transform
            if transform.b or transform.d or not math.isclose(transform.e, -transform.a, rel_tol=1e-9):
                raise ValueError(f"{path}: only north-up square pixels are supported.")
        except Exception:
            self.source.close()
            raise
        self.geometry = (transform.a, transform.c, transform.f)
        self.shape = self.source.shape
        self.nodata = self.source.nodata
        self.scaled = self.source.scales[0] != 1 or self.source.offsets[0] != 0

    def read(self, r0, r1, c0, c1):
        import numpy as np
        from rasterio.windows import Window

        values = self.source.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        if not self.scaled:
            return values, self.nodata
        values = values.astype("float64")
        if self.nodata is not None:
            values[values == self.nodata] = np.nan
        return values * self.source.scales[0] + self.source.offsets[0], None

    def close(self):
        self.source.close()


def cell_indices(geometry, shape, grid):
    """Assign pixel centres to target cells.

    Return (r0, r1, c0, c1, rows, cols) where [r0:r1, c0:c1] is the pixel window whose
    centres fall inside the target grid and rows/cols are the target cell indices of
    those pixel rows and columns, or None without overlap.
    """
    import numpy as np

    pixel, tile_left, tile_top = geometry
    left, top, resolution, width, height = grid
    nrows, ncols = shape
    cols = np.floor((tile_left + (np.arange(ncols) + 0.5) * pixel - left) / resolution).astype("int64")
    rows = np.floor((top - (tile_top - (np.arange(nrows) + 0.5) * pixel)) / resolution).astype("int64")
    inside_c = np.flatnonzero((cols >= 0) & (cols < width))
    inside_r = np.flatnonzero((rows >= 0) & (rows < height))
    if not inside_c.size or not inside_r.size:
        return None
    c0, c1 = int(inside_c[0]), int(inside_c[-1]) + 1
    r0, r1 = int(inside_r[0]), int(inside_r[-1]) + 1
    return r0, r1, c0, c1, rows[r0:r1], cols[c0:c1]


def reduce_layers(readers, reducer, grid, strip_rows=1000, pixel=None):
    """Reduce one set of co-registered layers ({role: reader}) to local additive planes."""
    import numpy as np

    value = readers["value"]
    for role, reader in readers.items():
        if reader.geometry != value.geometry or reader.shape != value.shape:
            raise ValueError(f"{reader.name} ({role}) does not match the grid of {value.name}.")
    size = value.geometry[0]
    if pixel is not None and not math.isclose(size, pixel, rel_tol=1e-9):
        raise ValueError(f"{value.name}: pixel size {size} differs from {pixel} of the other tiles.")
    if size > grid[2]:
        raise ValueError("Target resolution must be coarser than the source pixel size.")
    found = cell_indices(value.geometry, value.shape, grid)
    if found is None:
        return None
    r0, r1, c0, c1, rows, cols = found
    row_min, col_min = int(rows.min()), int(cols.min())
    nrows, ncols = int(rows.max()) - row_min + 1, int(cols.max()) - col_min + 1
    col_local = cols - col_min
    sums = reducer.empty(nrows * ncols)
    for start in range(r0, r1, strip_rows):
        stop = min(start + strip_rows, r1)
        layers = {role: reader.read(start, stop, c0, c1) for role, reader in readers.items()}
        cell = (rows[start - r0:stop - r0] - row_min)[:, None] * ncols + col_local[None, :]
        reducer.update(sums, np.ascontiguousarray(cell), layers)
    return {"row": row_min, "col": col_min, "shape": (nrows, ncols), "sums": sums}


def reduce_tile(task):
    """Worker entry point: open the task's layers and reduce them."""
    with ExitStack() as stack:
        readers = {}
        for role, layer in task["layers"].items():
            reader = layer if isinstance(layer, ArrayReader) else FileReader(layer, task["crs"])
            stack.callback(reader.close)
            readers[role] = reader
        return reduce_layers(readers, task["reducer"], task["grid"], task["strip_rows"], task.get("pixel"))


def accumulate(tasks, reducer, shape, workers, label):
    """Run reductions (optionally in parallel) and merge them on the target grid."""
    totals = reducer.empty(shape, local=False)
    total = len(tasks)
    step = max(1, total // 20)
    executor = None
    if workers == 1 or total == 1:
        results = map(reduce_tile, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1, total))
        results = executor.map(reduce_tile, tasks, chunksize=1)
    try:
        for done, part in enumerate(results, 1):
            if part is not None:
                (row, col), (nrows, ncols) = (part["row"], part["col"]), part["shape"]
                reducer.merge(totals, part["sums"], slice(row, row + nrows), slice(col, col + ncols))
            if done % step == 0 or done == total:
                print(f"  {label}: {done}/{total} tiles", flush=True)
    finally:
        if executor is not None:
            executor.shutdown()
    return totals


def check_grid_size(reducer, shape, pixels_per_cell):
    """Reject count overflow and warn about large in-memory target grids."""
    import numpy as np

    if pixels_per_cell > MAX_PIXELS_PER_CELL:
        raise ValueError("Too many source pixels per target cell for uint32 counts; use a finer target.")
    cells = shape[0] * shape[1]
    nbytes = sum(cells * depth * np.dtype(GLOBAL_DTYPES[kind]).itemsize
                 for kind, depth, _ in reducer.planes().values())
    if nbytes > MEMORY_WARNING_BYTES:
        print(f"Warning: aggregation of {reducer.variable} holds {nbytes / 1024 ** 3:.1f} GiB of "
              f"statistics for {shape[0]} x {shape[1]} target cells. Consider a smaller extent, a "
              "coarser resolution or fewer types.", flush=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def cell_code_array(target_grid):
    """EEA reference-grid cell codes (e.g. 1kmE4000N3000, 50kmE400N300)."""
    import numpy as np

    crs, transform, width, height = target_grid
    resolution = transform.a
    unit = 10 ** int(math.floor(math.log10(resolution)))
    label = f"{resolution / 1000:g}km" if resolution >= 1000 else f"{resolution:g}m"
    easting = ((transform.c + np.arange(width) * resolution) // unit).astype("int64")
    northing = ((transform.f - (np.arange(height) + 1) * resolution) // unit).astype("int64")
    east = np.char.add("E", easting.astype(str))
    north = np.char.add("N", northing.astype(str))
    return np.char.add(np.char.add(label, east[None, :]), north[:, None])


def grid_dataset(target_grid, times, time_attrs=None, attrs=None):
    """Empty dataset with time and cell-centre coordinates of the target grid."""
    import numpy as np
    import xarray as xr

    crs, transform, width, height = target_grid
    resolution = transform.a
    y_name, x_name = spatial_dimensions(crs)
    units = coordinate_units(crs)
    dataset = xr.Dataset(coords={
        "time": times,
        x_name: transform.c + (np.arange(width) + 0.5) * resolution,
        y_name: transform.f - (np.arange(height) + 0.5) * resolution}, attrs=dict(attrs or {}))
    dataset[x_name].attrs = {"standard_name": "projection_x_coordinate", "units": units, "axis": "X"}
    dataset[y_name].attrs = {"standard_name": "projection_y_coordinate", "units": units, "axis": "Y"}
    if time_attrs:
        dataset["time"].attrs = time_attrs
    dataset.coords["spatial_ref"] = xr.DataArray(0, attrs={
        "crs_wkt": crs.to_wkt(), "spatial_ref": crs.to_wkt(),
        "GeoTransform": " ".join(str(v) for v in transform.to_gdal())})
    return dataset


def stack_layers(stacked, layers, position, steps, shape):
    """Store one time step of finalized layers in (time, y, x) arrays."""
    import numpy as np

    for name, (values, attrs) in layers.items():
        if name not in stacked:
            fill = 0 if values.dtype.kind == "u" else np.nan
            stacked[name] = (np.full((steps, *shape), fill, dtype=values.dtype), attrs)
        stacked[name][0][position] = values


def add_layers(dataset, stacked, variable, crs):
    import xarray as xr

    y_name, x_name = spatial_dimensions(crs)
    for name, (values, attrs) in stacked.items():
        # Prefix every layer, so several variables in one run never collide.
        if not name.startswith(f"{variable}_"):
            name = f"{variable}_{name}"
        if name in dataset:
            raise ValueError(f"Duplicate output layer {name}.")
        dataset[name] = xr.DataArray(values, dims=("time", y_name, x_name),
                                     attrs=dict(attrs, grid_mapping="spatial_ref", source_variable=variable))


def finish(dataset, config, target_grid, extra_history=""):
    options = settings(config)
    crs, transform, width, height = target_grid
    if options["cell_codes"]:
        y_name, x_name = spatial_dimensions(crs)
        dataset.coords["cellcode"] = ((y_name, x_name), cell_code_array(target_grid))
    description = describe(config)
    now = datetime.now(timezone.utc).isoformat()
    history = str(dataset.attrs.get("history", ""))
    dataset.attrs.update(crs=crs.to_string(), grid_resolution=transform.a, grid_description=description,
                         history=(f"{history}\n{now}: {description}{extra_history}").strip())
    return dataset


def make_reducer(variable, info, options, roles):
    method = method_for(options, variable)
    reducer_class = METHODS[method]
    if reducer_class.kind != info["kind"]:
        raise ValueError(f"Method {method} requires {reducer_class.kind} data; {variable} is {info['kind']}.")
    return reducer_class(variable, info, options, roles)


def pixel_size(path):
    import rasterio

    with rasterio.open(path) as source:
        return source.transform.a


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def aggregate(source, config, path, target_grid):
    """Aggregate all selected years and variables of a tiled source."""
    import pandas as pd

    options = settings(config)
    crs, transform, width, height = target_grid
    grid = (transform.c, transform.f, transform.a, width, height)
    tiles = source.list_tiles(config, path, target_grid)
    if not tiles:
        raise ValueError("No source tiles intersect the selected area and period.")
    years = sorted({tile["year"] for tile in tiles})
    with_uncertainty = "uncertainty" in config["selection"]["types"]
    dataset = grid_dataset(target_grid, pd.to_datetime([f"{year}-01-01" for year in years]),
                           {"long_name": "reference year (1 January of the product season)"})
    per_variable, missing_uncertainty = {}, 0
    for variable in config["selection"]["variables"]:
        info = source.variable_info(variable)
        if info.get("stratify_by"):
            info = dict(info, strata=source.variable_info(info["stratify_by"]))
        roles = {"value"} | ({"uncertainty"} if with_uncertainty and info.get("uncertainty") else set())
        make_reducer(variable, dict(info, season=years[0]), options, roles)  # fail before reading tiles
        stacked = {}
        for position, year in enumerate(years):
            selected = [tile for tile in tiles if tile["year"] == year and tile["variable"] == variable]
            if not selected:
                continue
            # One reducer per year: date statistics are relative to the season year.
            reducer = make_reducer(variable, dict(info, season=year), options, roles)
            pixel = pixel_size(selected[0]["value"])
            pixels_per_cell = (transform.a / pixel) ** 2
            check_grid_size(reducer, (height, width), pixels_per_cell)
            tasks = []
            for tile in selected:
                layers = {"value": tile["value"]}
                for role in reducer.required_layers():
                    if not tile.get(role):
                        raise ValueError(f"{variable} {year} tile {tile.get('tile', tile['value'])} has no "
                                         f"{role} layer, which {method_for(options, variable)} requires.")
                    layers[role] = tile[role]
                if "uncertainty" in roles:
                    if tile.get("uncertainty"):
                        layers["uncertainty"] = tile["uncertainty"]
                    else:
                        missing_uncertainty += 1
                tasks.append({"layers": layers, "grid": grid, "crs": crs.to_string(), "reducer": reducer,
                              "strip_rows": options["strip_rows"], "pixel": pixel})
            sums = accumulate(tasks, reducer, (height, width), options["workers"], f"{variable} {year}")
            stack_layers(stacked, reducer.finalize(sums, pixels_per_cell), position, len(years), (height, width))
            del sums
        per_variable[variable] = sum(tile["variable"] == variable for tile in tiles)
        add_layers(dataset, stacked, variable, crs)
    dataset.attrs["tiles_used"] = ", ".join(f"{name}: {count}" for name, count in per_variable.items())
    extra = f"; tiles per variable: {per_variable}"
    if missing_uncertainty:
        extra += f"; {missing_uncertainty} tiles without uncertainty layer"
    return finish(dataset, config, target_grid, extra)


def aggregate_dataset(dataset, config, target_grid, variable_info=None):
    """Aggregate an in-memory xarray dataset (regular adapters) time step by time step.

    The dataset must follow the common raster contract (see resample.prepare_spatial_grid)
    and already be in the target CRS with square pixels finer than the target cells.
    """
    from resample import prepare_spatial_grid

    options = settings(config)
    crs, transform, width, height = target_grid
    grid = (transform.c, transform.f, transform.a, width, height)
    data, source_crs, source_transform, y_name, x_name = prepare_spatial_grid(dataset)
    if not same_crs(source_crs, crs):
        raise ValueError(f"Source CRS {source_crs} differs from target CRS {crs}; aggregation does not "
                         "reproject. Use processing.spatial, or a source in the target CRS.")
    pixel = source_transform.a
    if not math.isclose(-source_transform.e, pixel, rel_tol=1e-6):
        raise ValueError("Aggregation of in-memory datasets requires square source pixels.")
    if "time" not in data.coords or data.time.dims != ("time",) or not data.sizes["time"]:
        raise ValueError("Aggregation requires a non-empty time coordinate.")
    pixels_per_cell = (transform.a / pixel) ** 2
    result = grid_dataset(target_grid, data.time.values, dict(data.time.attrs), data.attrs)
    for attribute in ("actual_range", "valid_range"):
        result.attrs.pop(attribute, None)
    for variable in config["selection"]["variables"]:
        if variable not in data.data_vars:
            raise ValueError(f"Variable {variable} is missing from the source dataset.")
        array = data[variable]
        if set(array.dims) != {"time", y_name, x_name} or array.dtype.kind not in "fiu":
            raise ValueError(f"Aggregation variable {variable} must be numeric with time, {y_name}, {x_name} dimensions.")
        info = variable_info(variable) if variable_info else {
            "kind": "continuous", "units": array.attrs.get("units", ""),
            "long_name": array.attrs.get("long_name", variable)}
        reducer = make_reducer(variable, info, options, {"value"})
        check_grid_size(reducer, (height, width), pixels_per_cell)
        stacked = {}
        for position in range(data.sizes["time"]):
            values = array.isel(time=position).transpose(y_name, x_name).values
            reader = ArrayReader(values, pixel, source_transform.c, source_transform.f,
                                 name=f"{variable}[{position}]")
            task = {"layers": {"value": reader}, "grid": grid, "crs": crs.to_string(), "reducer": reducer,
                    "strip_rows": options["strip_rows"], "pixel": pixel}
            sums = accumulate([task], reducer, (height, width), 1, f"{variable} step {position + 1}")
            stack_layers(stacked, reducer.finalize(sums, pixels_per_cell), position,
                         data.sizes["time"], (height, width))
        add_layers(result, stacked, variable, crs)
    return finish(result, config, target_grid)
