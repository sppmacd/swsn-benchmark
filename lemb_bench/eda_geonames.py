"""Exploratory data analysis of the GeoNames knowledge graph.

Statistics are computed on exactly the graph that export_geonames writes, plus
the dump columns that are candidate labels. Writes results.json, report.md and
figures to the output directory. See docs/eda/geonames.md for the discussion.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from lemb_bench.download_geonames import subset
from lemb_bench.geonames import (
    ADMIN_LEVELS,
    AS_WKT,
    DEFAULT_DATA_DIR,
    DEFAULT_SUBSETS,
    FEATURE_CLASSES,
    FEATURE_CODES_FILE,
    IRI_PREDICATES,
    PARENT_ADM,
    PARENT_COUNTRY,
    PARENT_FEATURE,
    PREDICATES,
    REPO_ROOT,
    SnapshotError,
    build_graph,
    compact,
    ensure_downloaded,
    read_feature_codes,
)

# Chart tokens from the reference palette of the dataviz method (light surface).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
ACCENT = "#2a78d6"
STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "font.size": 9,
}
DPI = 150
TOP_CODES = 20
# Metres per degree of latitude for 1-5 decimal places, to read precision.
PRECISION = {0: "~111 km", 1: "~11 km", 2: "~1.1 km", 3: "~110 m", 4: "~11 m", 5: "~1.1 m", 6: "~0.1 m"}


def pct(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 4) if whole else 0.0


def feature_frame(graph) -> pd.DataFrame:
    rows = []
    for feature, parents in graph.iter_rows():
        rows.append({
            **feature._asdict(),
            "parent_feature_source": parents.feature_source or "none",
            "parent_country": parents.country,
            **{f"parent_adm{level}": parents.adm.get(level) for level in ADMIN_LEVELS},
        })
    frame = pd.DataFrame(rows).drop(columns="alternatenames")
    # Empty cells become NaN.
    frame["lat"] = pd.to_numeric(frame["latitude"], errors="coerce")
    frame["lon"] = pd.to_numeric(frame["longitude"], errors="coerce")
    frame["population_value"] = pd.to_numeric(frame["population"], errors="coerce").fillna(0)
    frame["elevation_value"] = pd.to_numeric(frame["elevation"], errors="coerce")
    frame["dem_value"] = pd.to_numeric(frame["dem"], errors="coerce")
    frame["code"] = frame["feature_class"] + "." + frame["feature_code"]
    return frame


def graph_statistics(graph) -> dict:
    """Counts over the exported triples; nodes are identified by their label, as in triples.csv."""
    by_predicate = Counter()
    iris, literals = set(), set()
    children = Counter()
    for feature, parents in graph.iter_rows():
        for subject, predicate, obj in graph.feature_triples(feature, parents):
            by_predicate[predicate] += 1
            iris.add(subject)
            (iris if predicate in IRI_PREDICATES else literals).add(obj)
            if predicate == PARENT_FEATURE:
                children[obj] += 1
    features = len(graph.features)
    with_point = by_predicate[AS_WKT]
    child_counts = np.array(sorted(children.values())) if children else np.array([0])
    return {
        "triples": sum(by_predicate.values()),
        "triples_by_predicate": {compact(p): by_predicate[p] for p in PREDICATES if by_predicate[p]},
        "relation_types": len(by_predicate),
        "nodes": {
            "iri": len(iris),
            "literal": len(literals),
            "total": len(iris | literals),
            "feature": features,
            "other_iri": len(iris) - features,
        },
        "geographical_nodes": {
            "count": with_point,
            "pct_of_iri_nodes": pct(with_point, len(iris)),
            "distinct_points": len({value for value in literals if value.startswith("POINT (")}),
        },
        "parent_feature_children": {
            "parents": len(children),
            "median": float(np.median(child_counts)),
            "max": int(child_counts.max()),
        },
    }


def feature_statistics(frame: pd.DataFrame, graph, feature_codes: dict) -> dict:
    total = len(frame)
    classes = frame["feature_class"].value_counts()
    codes = frame.loc[frame["feature_code"] != "", "code"].value_counts()

    lat, lon = frame["lat"], frame["lon"]
    extremes = {}
    for label, index in (("north", lat.idxmax()), ("south", lat.idxmin()),
                         ("east", lon.idxmax()), ("west", lon.idxmin())):
        row = frame.loc[index]
        extremes[label] = {
            "geonameid": row["geonameid"], "name": row["name"], "code": row["code"],
            "latitude": row["latitude"], "longitude": row["longitude"],
        }
    decimals = np.minimum(
        frame["latitude"].str.partition(".")[2].str.len(),
        frame["longitude"].str.partition(".")[2].str.len(),
    )
    point_groups = frame.groupby(["latitude", "longitude"]).size()

    populated = frame[frame["feature_class"] == "P"]
    known = frame[frame["population_value"] > 0]
    known_places = populated[populated["population_value"] > 0]
    top = known_places.loc[known_places["population_value"].idxmax()] if len(known_places) else None

    dem = frame["dem_value"]
    dem_valid = dem[dem != -9999]

    admin_counts = frame[frame["feature_class"] == "A"]["feature_code"].value_counts()
    names = {feature.geonameid: feature.name for feature in graph.features}
    by_admin1 = Counter()
    for (country, admin1), size in frame.groupby(["country_code", "admin1_code"]).size().items():
        geonameid = graph.admins.get((country, admin1))
        if geonameid is not None:
            label = names[geonameid]
        elif admin1 in ("", "00"):  # '00': general features without a specific adm1
            label = "no first-order division"
        else:
            label = f"unresolved admin1 code {admin1}"
        if frame["country_code"].nunique() > 1:
            label = f"{label} ({country})"
        by_admin1[label] += int(size)

    years = frame["modification_date"].str.slice(0, 4)
    return {
        "count": total,
        "feature_classes": {
            cls: {"count": int(count), "pct": pct(int(count), total), "description": FEATURE_CLASSES.get(cls, "")}
            for cls, count in classes.items()
        },
        "feature_codes": {
            "distinct": int(codes.size),
            "missing": int((frame["feature_code"] == "").sum()),
            "top": {
                code: {"count": int(count), "pct": pct(int(count), total),
                       "name": feature_codes.get(code, ("", ""))[0]}
                for code, count in codes.head(TOP_CODES).items()
            },
        },
        "coordinates": {
            "bbox": {"lat_min": float(lat.min()), "lat_max": float(lat.max()),
                     "lon_min": float(lon.min()), "lon_max": float(lon.max())},
            "extremes": extremes,
            "decimal_places": {int(k): int(v) for k, v in decimals.value_counts().sort_index().items()},
            "features_sharing_a_point": int(point_groups[point_groups > 1].sum()),
            "distinct_points": int(point_groups.size),
        },
        "population": {
            "known": len(known),
            "known_by_class": {k: int(v) for k, v in known["feature_class"].value_counts().items()},
            "populated_places": len(populated),
            "populated_places_known": len(known_places),
            "largest_place": None if top is None else {
                "name": top["name"], "code": top["code"], "population": int(top["population_value"])},
        },
        "elevation": {
            "elevation_known": int(frame["elevation_value"].notna().sum()),
            "dem_nodata": int((dem == -9999).sum()),
            "dem_quantiles": {
                label: round(float(dem_valid.quantile(q)), 1)
                for label, q in (("min", 0.0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("q99", 0.99), ("max", 1.0))
            },
        },
        "admin": {
            "admin_features": {code: int(count) for code, count in admin_counts.items()},
            "features_with_parent": {
                compact(PARENT_COUNTRY): int(frame["parent_country"].notna().sum()),
                **{compact(PARENT_ADM[level]): int(frame[f"parent_adm{level}"].notna().sum())
                   for level in ADMIN_LEVELS},
            },
            "parent_feature_source": {k: int(v) for k, v in frame["parent_feature_source"].value_counts().sort_index().items()},
            "features_by_admin1": dict(by_admin1.most_common()),
        },
        "modification_years": {k: int(v) for k, v in years.value_counts().sort_index().items()},
    }


# --- figures ------------------------------------------------------------------


def save(figure, path: Path, title: str, subtitle: str | None = None) -> None:
    """Left-align the title block with the figure edge, lay out and save."""
    height = figure.get_figheight()
    figure.text(0.015, 1 - 0.12 / height, title, ha="left", va="top", color=INK, fontsize=11)
    if subtitle:
        figure.text(0.015, 1 - 0.40 / height, subtitle, ha="left", va="top", color=INK_SECONDARY)
    figure.tight_layout(rect=(0, 0, 1, 1 - (0.70 if subtitle else 0.45) / height))
    figure.savefig(path, dpi=DPI)
    plt.close(figure)


def share(count: int, total: int) -> str:
    value = 100 * count / total
    return "<0.1%" if 0 < value < 0.1 else f"{value:.1f}%"


def count_axis(ax) -> None:
    """Gridded count axis; compact ticks (5K, 10K) once it reaches 10,000."""
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("features")
    compact_ticks = ax.get_ylim()[1] >= 10000
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{value / 1000:g}K" if compact_ticks and value else f"{value:,.0f}"))


def ranked_bars(path: Path, labels: list[str], counts: list[int], total: int,
                title: str, subtitle: str | None = None) -> None:
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(7.5, 0.3 * len(labels) + (1.3 if subtitle else 1.05)))
        positions = np.arange(len(labels))
        ax.barh(positions, counts, height=0.5, color=ACCENT)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(counts) * 1.3)
        for position, count in zip(positions, counts):
            ax.annotate(f"{count:,} ({share(count, total)})", xy=(count, position), xytext=(4, 0),
                        textcoords="offset points", va="center", color=INK_SECONDARY, fontsize=8)
        # Every bar carries its value, so the value axis is left out.
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        save(figure, path, title, subtitle)


def columns(ax, values, bins) -> None:
    # The surface-coloured edge leaves a ~2px gap between touching columns.
    ax.hist(values, bins=bins, color=ACCENT, edgecolor=SURFACE, linewidth=1)
    count_axis(ax)


def population_histogram(path: Path, frame: pd.DataFrame, stats: dict) -> None:
    populated = frame[(frame["feature_class"] == "P") & (frame["population_value"] > 0)]
    values = np.log10(populated["population_value"].to_numpy())
    top = math.ceil(values.max()) if len(values) else 1
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(7.5, 3.6))
        columns(ax, values, np.arange(0, top + 0.25, 0.25))
        ticks = np.arange(0, top + 1)
        compact_number = {0: "", 3: "K", 6: "M", 9: "B"}
        ax.set_xticks(ticks, [f"{10 ** (int(t) % 3)}{compact_number[int(t) - int(t) % 3]}" for t in ticks])
        ax.set_xlabel("population (log scale)")
        save(figure, path, "Population of populated places (feature class P)",
             f"{stats['populated_places_known']:,} of {stats['populated_places']:,} populated places "
             "have a population; GeoNames stores unknown as 0")


def dem_histogram(path: Path, frame: pd.DataFrame, stats: dict) -> None:
    dem = frame["dem_value"]
    values = dem[dem != -9999].to_numpy()
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(7.5, 3.6))
        columns(ax, values, np.arange(math.floor(values.min() / 50) * 50, values.max() + 50, 50))
        ax.set_xlabel("terrain elevation at the point (m, 50 m bins)")
        save(figure, path, "Terrain elevation of features (dem column)",
             f"{stats['dem_nodata']:,} features have no DEM value; the elevation column is "
             f"filled for only {stats['elevation_known']:,}")


def modification_years(path: Path, years: dict) -> None:
    span = range(int(min(years)), int(max(years)) + 1)
    counts = [years.get(str(year), 0) for year in span]
    peaks = sorted(zip(span, counts), key=lambda item: -item[1])[:2]
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.bar(list(span), counts, width=0.7, color=ACCENT)
        count_axis(ax)
        for year, count in peaks:
            ax.annotate(f"{count:,}", xy=(year, count), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", color=INK_SECONDARY, fontsize=8)
        peak_share = 100 * sum(count for _, count in peaks) / sum(counts)
        save(figure, path, "Year each record was last modified",
             f"{' and '.join(str(year) for year, _ in sorted(peaks))} alone account for "
             f"{peak_share:.0f}% of the records")


def class_maps(path: Path, frame: pd.DataFrame) -> int:
    """Small multiples: one map per feature class over all features in gray.

    Returns the number of features outside the drawn extent, which is set
    from the 0.05/99.95% coordinate quantiles so that single misplaced
    records do not shrink the map.
    """
    points = frame.dropna(subset=["lat", "lon"])
    lat_lo, lat_hi = points["lat"].quantile([0.0005, 0.9995])
    lon_lo, lon_hi = points["lon"].quantile([0.0005, 0.9995])
    pad = 0.4
    lat_lo, lat_hi, lon_lo, lon_hi = lat_lo - pad, lat_hi + pad, lon_lo - pad, lon_hi + pad
    outside = int((~points["lat"].between(lat_lo, lat_hi) | ~points["lon"].between(lon_lo, lon_hi)).sum())
    aspect = 1 / math.cos(math.radians((lat_lo + lat_hi) / 2))
    ratio = (lat_hi - lat_lo) * aspect / (lon_hi - lon_lo)

    classes = points["feature_class"].value_counts()
    columns_count = 3
    rows_count = math.ceil(len(classes) / columns_count)
    panel = 2.6
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(rows_count, columns_count,
                                    figsize=(columns_count * panel, rows_count * (panel * ratio + 0.3) + 0.7))
        for ax in np.ravel(axes):
            ax.set_axis_off()
        for ax, (cls, count) in zip(np.ravel(axes), classes.items()):
            ax.scatter(points["lon"], points["lat"], s=0.15, color=GRID, linewidths=0)
            chosen = points[points["feature_class"] == cls]
            size = 0.5 if count > 10000 else 1.5 if count > 1000 else 4 if count > 100 else 16
            ax.scatter(chosen["lon"], chosen["lat"], s=size, color=ACCENT,
                       linewidths=0.5 if size >= 16 else 0, edgecolors=SURFACE)
            ax.set_xlim(lon_lo, lon_hi)
            ax.set_ylim(lat_lo, lat_hi)
            ax.set_aspect(aspect)
            ax.set_title(f"{cls}  {FEATURE_CLASSES.get(cls, '')}  ({count:,})", fontsize=9, pad=4)
        subtitle = f"blue: features of the class; gray: all {len(points):,} features"
        if outside:
            subtitle += f"; {outside} outside the shown extent"
        save(figure, path, "Where the features of each class are", subtitle)
    return outside


def figures(out: Path, name: str, frame: pd.DataFrame, stats: dict) -> dict:
    files = {}

    def target(kind: str) -> Path:
        files[kind] = f"{name}_{kind}.png"
        return out / files[kind]

    classes = stats["feature_classes"]
    ranked_bars(target("feature_classes"), [f"{cls}  {item['description']}" for cls, item in classes.items()],
                [item["count"] for item in classes.values()], stats["count"],
                "Features per feature class")

    top = stats["feature_codes"]["top"]
    head_code, head = next(iter(top.items()))
    rest = list(top.items())[1:]
    ranked_bars(target("feature_codes"), [f"{code}  {item['name']}" for code, item in rest],
                [item["count"] for _, item in rest], stats["count"],
                f"Most frequent feature codes after {head_code}",
                f"{head_code} ({head['name']}) alone covers {head['count']:,} features ({head['pct']:.1f}%); "
                f"{stats['feature_codes']['distinct']} codes in total")

    regions = stats["admin"]["features_by_admin1"]
    ranked_bars(target("admin1"), list(regions), list(regions.values()), stats["count"],
                "Features per first-order administrative division")

    population_histogram(target("population"), frame, stats["population"])
    dem_histogram(target("dem"), frame, stats["elevation"])
    modification_years(target("modification_years"), stats["modification_years"])
    stats["coordinates"]["outside_map_extent"] = class_maps(target("class_maps"), frame)
    return files


# --- report -------------------------------------------------------------------


def render_report(results: dict) -> str:
    graph, features = results["graph"], results["features"]
    nodes = graph["nodes"]
    lines = [
        f"# GeoNames EDA ({', '.join(results['subsets'])})",
        "",
        "## Inputs",
        "",
        "| File | Generated | Pinned snapshot | SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    for name, item in results["inputs"].items():
        lines.append(f"| `{name}` | {item['generated'] or '-'} | {item['snapshot'] or 'not pinned'} | `{item['sha256'][:16]}...` |")
    lines += [
        "",
        "## Graph",
        "",
        f"- Features: {features['count']}",
        f"- Nodes: {nodes['total']} ({nodes['iri']} IRIs, of which {nodes['other_iri']} class/code/type nodes; "
        f"{nodes['literal']} distinct literals)",
        f"- Relation types: {graph['relation_types']}",
        f"- Triples: {graph['triples']}",
        f"- Features with a geo:asWKT point: {graph['geographical_nodes']['count']} "
        f"({graph['geographical_nodes']['pct_of_iri_nodes']:.2f}% of IRI nodes, "
        f"{graph['geographical_nodes']['distinct_points']} distinct points)",
        f"- gn:parentFeature targets: {graph['parent_feature_children']['parents']} "
        f"(median {graph['parent_feature_children']['median']:g} children, max {graph['parent_feature_children']['max']})",
        "",
        "| Predicate | Triples |",
        "| --- | ---: |",
    ]
    for predicate, count in graph["triples_by_predicate"].items():
        lines.append(f"| `{predicate}` | {count} |")

    lines += ["", "## Feature classes", "", "| Class | Description | Features | % |", "| --- | --- | ---: | ---: |"]
    for cls, item in features["feature_classes"].items():
        lines.append(f"| {cls} | {item['description']} | {item['count']} | {item['pct']:.2f}% |")

    codes = features["feature_codes"]
    lines += ["", f"## Top {len(codes['top'])} of {codes['distinct']} feature codes", "",
              "| Code | Name | Features | % |", "| --- | --- | ---: | ---: |"]
    for code, item in codes["top"].items():
        lines.append(f"| {code} | {item['name']} | {item['count']} | {item['pct']:.2f}% |")

    coordinates = features["coordinates"]
    box = coordinates["bbox"]
    lines += [
        "",
        "## Coordinates",
        "",
        f"- Bounding box: lat {box['lat_min']} to {box['lat_max']}, lon {box['lon_min']} to {box['lon_max']}",
        f"- Features sharing their exact point with another feature: {coordinates['features_sharing_a_point']}",
        f"- Outside the extent of the class map: {coordinates.get('outside_map_extent', 0)}",
        "",
        "| Extreme | Feature | Code | Lat | Lon |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for side, item in coordinates["extremes"].items():
        lines.append(f"| {side} | {item['name']} ({item['geonameid']}) | {item['code']} | {item['latitude']} | {item['longitude']} |")
    lines += ["", "| Decimal places | Precision | Features |", "| ---: | --- | ---: |"]
    for places, count in coordinates["decimal_places"].items():
        lines.append(f"| {places} | {PRECISION.get(places, '')} | {count} |")

    population, elevation = features["population"], features["elevation"]
    largest = population["largest_place"]
    by_class = ", ".join(f"{cls} {count}" for cls, count in population["known_by_class"].items())
    lines += [
        "",
        "## Population and elevation",
        "",
        f"- Features with a population: {population['known']} ({by_class})",
        f"- Populated places (P) with a population: {population['populated_places_known']} of {population['populated_places']}",
        f"- Largest populated place: {largest['name']} ({largest['code']}, {largest['population']})" if largest else
        "- Largest populated place: -",
        f"- Features with the elevation column: {elevation['elevation_known']}; DEM no-data (-9999): {elevation['dem_nodata']}",
        "- DEM (m): " + ", ".join(f"{label} {value:g}" for label, value in elevation["dem_quantiles"].items()),
    ]

    admin = features["admin"]
    lines += ["", "## Administrative hierarchy", "", "| Admin feature code | Features |", "| --- | ---: |"]
    for code, count in admin["admin_features"].items():
        lines.append(f"| {code} | {count} |")
    lines += ["", "| Parent predicate | Features with it | % |", "| --- | ---: | ---: |"]
    for predicate, count in admin["features_with_parent"].items():
        lines.append(f"| `{predicate}` | {count} | {pct(count, features['count']):.2f}% |")
    lines += ["", "| gn:parentFeature from | Features |", "| --- | ---: |"]
    for source, count in admin["parent_feature_source"].items():
        lines.append(f"| {source} | {count} |")
    lines += ["", "| First-order division | Features |", "| --- | ---: |"]
    for region, count in admin["features_by_admin1"].items():
        lines.append(f"| {region} | {count} |")

    lines += ["", "## Figures", ""]
    for kind, file in results["figures"].items():
        lines.append(f"- {kind}: `{file}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", type=subset, default=list(DEFAULT_SUBSETS),
                        metavar="SUBSET", help="GeoNames subsets merged into one graph (default: PL)")
    parser.add_argument("-d", "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="directory with raw/ (default: data/geonames)")
    parser.add_argument("-o", "--out-dir", type=Path,
                        help="output directory (default: out/geonames/<subsets joined by '_'>)")
    args = parser.parse_args()

    name = "_".join(args.subsets)
    out = args.out_dir or REPO_ROOT / "out" / "geonames" / name
    out.mkdir(parents=True, exist_ok=True)
    try:
        inputs = ensure_downloaded(args.subsets, args.data_dir)
    except SnapshotError as error:
        sys.exit(f"error: {error}")

    raw_dir = args.data_dir / "raw"
    print("Building the graph", file=sys.stderr)
    graph = build_graph(args.subsets, raw_dir)
    feature_codes = read_feature_codes(raw_dir / FEATURE_CODES_FILE)
    frame = feature_frame(graph)

    print("Analyzing features and graph", file=sys.stderr)
    features = feature_statistics(frame, graph, feature_codes)
    results = {
        "subsets": args.subsets,
        "inputs": inputs,
        "graph": graph_statistics(graph),
        "features": features,
    }
    print("Drawing figures", file=sys.stderr)
    results["figures"] = figures(out, name, frame, features)

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_report(results), encoding="utf-8")
    print(f"Wrote results.json, report.md and {len(results['figures'])} figures to {out}")


if __name__ == "__main__":
    main()
