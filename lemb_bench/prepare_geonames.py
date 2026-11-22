import argparse
import math
from pathlib import Path

from sklearn.model_selection import train_test_split

from lemb_bench.download_geonames import subset
from lemb_bench.geonames import (
    AS_WKT,
    DEFAULT_DATA_DIR,
    DEFAULT_SUBSETS,
    PARENT_ADM,
    PARENT_COUNTRY,
    PARENT_FEATURE,
    SnapshotError,
    build_graph,
    compact,
    ensure_downloaded,
    feature_iri,
)
from lemb_bench.unified import PROCESSED_DIR, DatasetWriter, point_wkt

KEPT_PREDICATES = (PARENT_FEATURE, PARENT_COUNTRY, *PARENT_ADM.values(), AS_WKT)
MIN_CLASS_SIZE = 10


def split(entities: list[str], labels: list | None, seed: int) -> dict[str, str]:
    """Assign train/valid/test (80/10/10), stratified by label when given."""
    train, rest = train_test_split(entities, test_size=0.2, random_state=seed, stratify=labels)
    rest_labels = None
    if labels is not None:
        lookup = dict(zip(entities, labels))
        rest_labels = [lookup[entity] for entity in rest]
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest_labels)
    return {**{e: "train" for e in train}, **{e: "valid" for e in valid}, **{e: "test" for e in test}}


def prepare(subsets: list[str], data_dir: Path, output_dir: Path, seed: int) -> dict:
    sources = ensure_downloaded(subsets, data_dir)
    graph = build_graph(subsets, data_dir / "raw")
    name = "geonames_" + "_".join(subsets)

    with DatasetWriter(output_dir, name) as writer:
        for feature, parents in graph.iter_rows():
            for subject, predicate, obj in graph.feature_triples(feature, parents):
                if predicate in KEPT_PREDICATES:
                    writer.triple(subject, predicate, obj)
            if feature.latitude and feature.longitude:
                writer.geometry(feature_iri(feature.geonameid), point_wkt(feature.longitude, feature.latitude))

        sizes = {}
        for feature in graph.features:
            sizes[feature.feature_class] = sizes.get(feature.feature_class, 0) + 1
        classified = [(feature_iri(f.geonameid), f.feature_class) for f in graph.features
                      if sizes[f.feature_class] >= MIN_CLASS_SIZE]
        entities, labels = [e for e, _ in classified], [label for _, label in classified]
        splits = split(entities, labels, seed)
        writer.task("feature_class", "classification",
                    ((entity, label, splits[entity]) for entity, label in classified),
                    "GeoNames feature class (A, H, L, P, R, S, T, V) of every feature; "
                    f"classes with < {MIN_CLASS_SIZE} features dropped")

        populated = [(feature_iri(f.geonameid), round(math.log10(int(f.population)), 6))
                     for f in graph.features if f.feature_class == "P" and f.population not in ("", "0")]
        splits = split([entity for entity, _ in populated], None, seed)
        writer.task("population", "regression",
                    ((entity, value, splits[entity]) for entity, value in populated),
                    "log10(population) of populated places (feature class P) with a known population")

        dropped = sorted({cls for cls, size in sizes.items() if size < MIN_CLASS_SIZE})
        return writer.write_manifest(
            sources={file: {key: info[key] for key in ("snapshot", "sha256")} for file, info in sources.items()},
            decisions=[
                "graph = " + ", ".join(compact(p) for p in KEPT_PREDICATES) + " of the GeoNames export",
                "left out: gn:featureClass, gn:featureCode, gn:population (targets), wgs84_pos:alt "
                "(reveals class T), gn:toponymName (names reveal classes), rdf:type, "
                "gn:countryCode, wgs84_pos:lat/long (redundant with geo:asWKT)",
                f"splits are 80/10/10 with seed {seed}; feature_class is stratified",
                f"feature classes with fewer than {MIN_CLASS_SIZE} features dropped from the task: {dropped}",
            ],
            subsets=subsets,
            features=len(graph.features),
            seed=seed,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subsets", nargs="+", type=subset, default=list(DEFAULT_SUBSETS), metavar="SUBSET")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="GeoNames download directory")
    parser.add_argument("--output-dir", type=Path, help="default: data/processed/geonames_<subsets>")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = args.output_dir or PROCESSED_DIR / ("geonames_" + "_".join(args.subsets))
    try:
        manifest = prepare(args.subsets, args.data_dir, output_dir, args.seed)
    except SnapshotError as error:
        raise SystemExit(f"error: {error}")
    print(f"Prepared {manifest['dataset']}: {manifest['triples']} triples, {manifest['geometries']} geometries, "
          f"tasks {', '.join(f'{k} ({v['rows']})' for k, v in manifest['tasks'].items())} -> {output_dir}")


if __name__ == "__main__":
    main()
