"""Convert GeoNames dump files into a triple CSV and an entity table.

Writes to the output directory:

- triples.csv: subject,predicate,object (the format of export_kgbench and the
  input format of GeoRDF2Vec), mirroring https://sws.geonames.org/<id>/about.rdf
  plus one geo:asWKT point per feature;
- entities.csv: one row per feature with its attributes and resolved parents
  (parent_feature may list several IRIs separated by ';'), a source for
  evaluation labels and coordinates;
- manifest.json: input snapshots, options, counts and output SHA-256.

Missing input files are downloaded from the pinned snapshots first.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from lemb_bench.download_geonames import subset
from lemb_bench.geonames import (
    ADMIN_LEVELS,
    DEFAULT_DATA_DIR,
    DEFAULT_SUBSETS,
    FEATURE_CODES_FILE,
    PREDICATES,
    SnapshotError,
    build_graph,
    compact,
    ensure_downloaded,
    expand,
    feature_iri,
    read_feature_codes,
    sha256_of,
)

ENTITY_COLUMNS = (
    "iri", "geonameid", "name", "asciiname", "latitude", "longitude",
    "feature_class", "feature_code", "feature_code_name", "country_code", "cc2",
    "admin1_code", "admin2_code", "admin3_code", "admin4_code",
    "population", "elevation", "dem", "timezone", "modification_date",
    "parent_feature", "parent_feature_source", "parent_country",
    *(f"parent_adm{level}" for level in ADMIN_LEVELS),
)


def entity_row(feature, parents, feature_codes) -> list[str]:
    def iri(geonameid):
        return feature_iri(geonameid) if geonameid is not None else ""

    code = f"{feature.feature_class}.{feature.feature_code}"
    return [
        feature_iri(feature.geonameid), feature.geonameid, feature.name, feature.asciiname,
        feature.latitude, feature.longitude, feature.feature_class, feature.feature_code,
        feature_codes.get(code, ("", ""))[0], feature.country_code, feature.cc2,
        feature.admin1_code, feature.admin2_code, feature.admin3_code, feature.admin4_code,
        feature.population, feature.elevation, feature.dem, feature.timezone,
        feature.modification_date, ";".join(map(feature_iri, parents.features)),
        parents.feature_source or "", iri(parents.country),
        *(iri(parents.adm.get(level)) for level in ADMIN_LEVELS),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--subsets",
        nargs="+",
        type=subset,
        default=list(DEFAULT_SUBSETS),
        metavar="SUBSET",
        help="GeoNames subsets merged into one graph (default: PL)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="directory with raw/ (default: data/geonames)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="default: DATA_DIR/<subsets joined by '_'>, e.g. data/geonames/PL",
    )
    parser.add_argument(
        "--exclude-predicate",
        action="append",
        default=[],
        metavar="PREDICATE",
        help="leave out a predicate, e.g. gn:featureCode when it is a prediction target "
        "(repeatable; prefixes: rdf, gn, wgs84_pos, geo)",
    )
    args = parser.parse_args()

    unknown = [name for name in args.exclude_predicate if expand(name) not in PREDICATES]
    if unknown:
        parser.error(
            f"unknown predicate(s) {', '.join(unknown)}; choose from "
            + ", ".join(compact(predicate) for predicate in PREDICATES)
        )
    excluded = {expand(name) for name in args.exclude_predicate}

    output_dir = args.output_dir or args.data_dir / "_".join(args.subsets)
    raw_dir = args.data_dir / "raw"
    try:
        inputs = ensure_downloaded(args.subsets, args.data_dir)
    except SnapshotError as error:
        sys.exit(f"error: {error}")

    print(f"Reading {', '.join(args.subsets)}...", file=sys.stderr)
    graph = build_graph(args.subsets, raw_dir)
    feature_codes = read_feature_codes(raw_dir / FEATURE_CODES_FILE)
    output_dir.mkdir(parents=True, exist_ok=True)

    predicate_counts = Counter()
    parent_sources = Counter()
    triples_path = output_dir / "triples.csv"
    entities_path = output_dir / "entities.csv"
    with triples_path.open("w", newline="", encoding="utf-8") as triples_handle, \
            entities_path.open("w", newline="", encoding="utf-8") as entities_handle:
        triples = csv.writer(triples_handle, lineterminator="\n")
        entities = csv.writer(entities_handle, lineterminator="\n")
        triples.writerow(["subject", "predicate", "object"])
        entities.writerow(ENTITY_COLUMNS)
        for feature, parents in graph.iter_rows():
            parent_sources[parents.feature_source or "none"] += 1
            entities.writerow(entity_row(feature, parents, feature_codes))
            for triple in graph.feature_triples(feature, parents):
                if triple[1] not in excluded:
                    triples.writerow(triple)
                    predicate_counts[triple[1]] += 1

    total = sum(predicate_counts.values())
    manifest = {
        "dataset": "GeoNames",
        "subsets": args.subsets,
        "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ (attribution: GeoNames, https://www.geonames.org)",
        "inputs": inputs,
        "excluded_predicates": sorted(compact(predicate) for predicate in excluded),
        "features": len(graph.features),
        "triples": total,
        "triples_by_predicate": {compact(p): predicate_counts[p] for p in PREDICATES if predicate_counts[p]},
        "parent_feature_source": dict(sorted(parent_sources.items())),
        "duplicate_admin_codes": graph.duplicate_admin_keys,
        "outputs": {
            path.name: {"sha256": sha256_of(path)} for path in (triples_path, entities_path)
        },
        "mapping": "subset of https://sws.geonames.org/<id>/about.rdf plus geo:asWKT; see docs/eda/geonames.md",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {total} triples about {len(graph.features)} features to {triples_path}")
    print(f"Saved the entity table to {entities_path}")
    print(f"triples.csv SHA-256: {manifest['outputs']['triples.csv']['sha256']}")


if __name__ == "__main__":
    main()
