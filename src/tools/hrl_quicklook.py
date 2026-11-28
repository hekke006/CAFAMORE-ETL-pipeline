"""Quick-look maps of an hrl_vlcc NetCDF export (optional tool, needs matplotlib).

Draws up to six panels for the first year of the export: cropland share, maize share,
cover-crop share of annual cropland, and median emergence of maize, wheat and cover crops.
Panels whose layers are not in the export are skipped.

    python src/tools/hrl_quicklook.py output/<run_name>/data.nc output/<run_name>/quicklook.png \
        --mark 4021500 3213500 Wageningen

matplotlib is not part of src/environment.yml; install it separately to use this tool.
"""

import argparse
import datetime
import json
from pathlib import Path

BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE = ["#fde3d3", "#fbc3a3", "#f89c6c", "#f47230", "#d95a1c", "#ad4513", "#7a300c"]
NODATA, TEXT, TEXT2 = "#efefef", "#191919", "#666666"
COVER_CROPS = ("short_summer_cover_crop", "long_summer_cover_crop", "short_winter_cover_crop",
               "long_winter_cover_crop")


def panels(ds):
    """(title, DataArray, ramp, kind) for every panel whose layers exist."""
    found = []
    if "crop_type_cropland_fraction" in ds:
        found.append(("Cropland share of cell", ds.crop_type_cropland_fraction, BLUE, "share"))
    if "crop_type_fraction_maize" in ds:
        found.append(("Maize share of cell", ds.crop_type_fraction_maize, BLUE, "share"))
    names = [f"secondary_crop_type_fraction_{name}" for name in COVER_CROPS]
    if all(name in ds for name in names) and "secondary_crop_type_annual_cropland_fraction" in ds:
        share = sum(ds[name] for name in names) / ds.secondary_crop_type_annual_cropland_fraction
        found.append(("Cover crops / annual cropland", share, BLUE, "share"))
    for title, name in (("Median maize emergence", "main_crop_emergence_median_maize"),
                        ("Median wheat emergence", "main_crop_emergence_median_wheat"),
                        ("Median cover-crop emergence", "secondary_crop_emergence_median_annual_cropland")):
        if name in ds:
            found.append((title, ds[name], ORANGE, "date"))
    return found


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as np
    import xarray as xr

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="data.nc written by pipeline.py export")
    parser.add_argument("output", type=Path, help="PNG file to write")
    parser.add_argument("--mark", nargs=3, metavar=("X", "Y", "LABEL"),
                        help="mark a location given in the output CRS")
    args = parser.parse_args()

    data = xr.open_dataset(args.data)
    year = int(str(data.time.values[0])[:4])
    ds = data.isel(time=0)
    found = panels(ds)
    if not found:
        raise SystemExit("No hrl_vlcc layers found in the export.")
    metadata = args.data.with_name("metadata.json")
    region = (json.loads(metadata.read_text())["configuration"]["selection"]["spatial_extent"].get("name", "")
              if metadata.is_file() else "")
    x, y = ds.x.values, ds.y.values
    res = float(abs(x[1] - x[0])) if x.size > 1 else float(ds.attrs.get("grid_resolution", 1))
    extent = (x.min() - res / 2, x.max() + res / 2, y.min() - res / 2, y.max() + res / 2)
    tile = 100000 if extent[1] - extent[0] <= 1500000 else 500000

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc"})
    columns = min(3, len(found))
    rows = (len(found) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.2 * rows), constrained_layout=True,
                             squeeze=False)
    for ax in axes.flat[len(found):]:
        ax.set_visible(False)
    for ax, (title, layer, ramp, kind) in zip(axes.flat, found):
        cmap = LinearSegmentedColormap.from_list(title, ramp)
        cmap.set_bad(NODATA)
        values = layer.values.astype(float)
        finite = values[np.isfinite(values)]
        if not finite.size:
            vmin, vmax = 0, 1
        elif kind == "share":
            vmin, vmax = 0, max(0.05, float(np.percentile(finite, 98)))
        else:
            vmin = float(np.floor(np.percentile(finite, 2) / 10) * 10)
            vmax = max(vmin + 10, float(np.ceil(np.percentile(finite, 98) / 10) * 10))
        image = ax.imshow(values, extent=extent, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax,
                          interpolation="nearest")
        if args.mark:
            point = (float(args.mark[0]), float(args.mark[1]))
            ax.plot(*point, marker="o", markersize=8, markerfacecolor="none", markeredgecolor=TEXT,
                    markeredgewidth=1.5)
            ax.annotate(args.mark[2], point, xytext=(6, 6), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xticks(np.arange(np.ceil(extent[0] / tile) * tile, extent[1] + 1, tile))
        ax.set_yticks(np.arange(np.ceil(extent[2] / tile) * tile, extent[3] + 1, tile))
        ax.set_xticklabels([f"{v / 1000:.0f}" for v in ax.get_xticks()])
        ax.set_yticklabels([f"{v / 1000:.0f}" for v in ax.get_yticks()])
        ax.grid(color="#ffffff", linewidth=0.8)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        bar.outline.set_visible(False)
        if kind == "date":
            ticks = np.linspace(vmin, vmax, 5)
            bar.set_ticks(ticks)
            bar.set_ticklabels([(datetime.date(year, 1, 1) + datetime.timedelta(days=float(t))).strftime("%d %b %Y")
                                for t in ticks])
        else:
            bar.set_label("fraction")
    crs = ds.attrs.get("crs", "")
    for ax in axes[-1]:
        ax.set_xlabel(f"easting (km, {crs})")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"northing (km, {crs})")
    fig.suptitle(f"CLMS HRL VLCC {year} aggregated to {res / 1000:g} km cells" + (f" - {region}" if region else ""),
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.01, -0.01, f"Grey: no value (outside product coverage, or too few dated pixels). White lines: "
             f"{tile / 1000:g} km grid. Dates are cell medians.", fontsize=8, color=TEXT2)
    fig.savefig(args.output, dpi=130, bbox_inches="tight", facecolor="#ffffff")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
