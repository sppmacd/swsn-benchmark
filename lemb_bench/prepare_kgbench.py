import argparse
import contextlib
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
from kgbench import load
from pyproj import Transformer
from shapely import wkt as shapely_wkt

from lemb_bench.unified import GEOMETRY_PREDICATE, PROCESSED_DIR, DatasetWriter, compact_literal

RD_WKT = "http://data.pdok.nl/def/pdok#asWKT-RD"
HAS_GEOMETRY = "http://www.opengis.net/ont/geosparql#hasGeometry"
RD_TO_WGS84 = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)


def load_quietly(name: str, final: bool):
    with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load(name, final=final)


def valid_wkt(text: str, rd: bool = False) -> str | None:
    """Return WGS84 WKT for a geometry literal, or None if it does not parse."""
    try:
        shape = shapely_wkt.loads(text)
    except Exception:
        return None
    if shape.is_empty:
        return None
    if not rd:
        return text
    return shapely.transform(shape, lambda xy: np.column_stack(RD_TO_WGS84.transform(xy[:, 0], xy[:, 1]))).wkt


def prepare(name: str, output_dir: Path) -> dict:
    data = load_quietly(name, final=False)  # training + validation
    test = load_quietly(name, final=True).withheld

    def label(index: int) -> str:
        return str(data.i2e[index][0])

    def is_literal(index: int) -> bool:
        return data.i2e[index][1] not in ("iri", "blank_node")

    relations = [str(relation) for relation in data.i2r]
    triples = list(dict.fromkeys(tuple(int(value) for value in row) for row in data.triples))
    wgs84_nodes = {s for s, p, _ in triples if relations[p] == GEOMETRY_PREDICATE}

    counts = Counter()
    geometry_of = defaultdict(list)
    with DatasetWriter(output_dir, name) as writer:
        for s, p, o in triples:
            predicate, obj = relations[p], label(o)
            if predicate in (GEOMETRY_PREDICATE, RD_WKT):
                rd = predicate == RD_WKT
                if rd and s in wgs84_nodes:
                    counts["rd_geometries_with_wgs84_twin"] += 1
                    continue
                obj = valid_wkt(obj, rd=rd)
                if obj is None:
                    counts["invalid_wkt_dropped"] += 1
                    continue
                counts["rd_geometries_converted" if rd else "wgs84_geometries"] += 1
                predicate = GEOMETRY_PREDICATE
                geometry_of[s].append(obj)
            elif is_literal(o):
                compacted = compact_literal(obj)
                if compacted != obj:
                    counts["large_literals_hashed"] += 1
                    obj = compacted
            writer.triple(label(s), predicate, obj)

        # A geometry node's shape also locates the resources pointing to it.
        for node, shapes in geometry_of.items():
            for shape in shapes:
                writer.geometry(label(node), shape)
        for s, p, o in triples:
            if relations[p] == HAS_GEOMETRY and o in geometry_of:
                for shape in geometry_of[o]:
                    writer.geometry(label(s), shape)
                    counts["geometries_via_hasGeometry"] += 1

        rows = [
            (label(int(entity)), int(cls), split)
            for split, pairs in (("train", data.training), ("valid", data.withheld), ("test", test))
            for entity, cls in pairs
        ]
        writer.task("class", "classification", rows,
                    f"KGBench {name} node classification with the official train/validation/test split")
        located = len({label(node) for node in geometry_of})
        return writer.write_manifest(
            sources={"kgbench": name, "loader": "kgbench-loader (https://github.com/pbloem/kgbench-loader)"},
            decisions=[
                "all triples of the KGBench graph are kept (as in the GeoRDF2Vec paper)",
                "pdok:asWKT-RD (EPSG:28992) geometries are converted to WGS84; those whose node "
                "already has a WGS84 geo:asWKT are dropped",
                "all geometries use geo:asWKT; WKT that does not parse is dropped",
                "non-geometry literals longer than 1000 characters are replaced by "
                "'large-literal:sha256=<hash>:length=<n>' (keeps identity, drops content)",
                "geometries.csv lists geometry nodes and the resources linked to them by geo:hasGeometry",
            ],
            entities=data.num_entities,
            located_geometry_nodes=located,
            preprocessing=dict(sorted(counts.items())),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="dmg777k", help="KGBench dataset name (default: dmg777k)")
    parser.add_argument("--output-dir", type=Path, help="default: data/processed/<dataset>")
    args = parser.parse_args()

    output_dir = args.output_dir or PROCESSED_DIR / args.dataset
    manifest = prepare(args.dataset, output_dir)
    print(f"Prepared {args.dataset}: {manifest['triples']} triples, {manifest['relation_types']} relation types, "
          f"{manifest['geometries']} geometry rows -> {output_dir}")
    print(f"  preprocessing: {manifest['preprocessing']}")


if __name__ == "__main__":
    main()
