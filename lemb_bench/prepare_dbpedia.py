import argparse
import bz2
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from lemb_bench.geonames import REPO_ROOT
from lemb_bench.unified import GEOMETRY_PREDICATE, PROCESSED_DIR, DatasetWriter, point_wkt

GEVAL_ROOT = REPO_ROOT / "submodules" / "Evaluation-Framework" / "evaluation_framework"
DEFAULT_DUMP = REPO_ROOT / "data" / "dbpedia"
GRAPH_FILES = (
    "article_categories_en",
    "instance_types_en",
    "instance_types_transitive_en",
    "mappingbased_objects_en",
    "skos_categories_en",
)
GEO_FILE = "geo_coordinates_mappingbased_en"
GEORSS_POINT = "http://www.georss.org/georss/point"
# (task type, GEval folder, entity column, label column)
GEVAL_TASKS = (
    ("classification", "Classification", "DBpedia_URI15", "label"),
    ("regression", "Regression", "DBpedia_URI15", "rating"),
    ("clustering", "Clustering", "DBpedia_URI", "cluster"),
)
ESCAPE = re.compile(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})")


def unescape(iri: str) -> str:
    """Decode N-Triples \\uXXXX escapes so IRIs compare equal to GEval's."""
    if "\\" not in iri:
        return iri
    return ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)), iri)


def dump_file(dump: Path, name: str) -> Path:
    for candidate in (dump / f"{name}.ttl", dump / f"{name}.ttl.bz2"):
        if candidate.exists():
            return candidate
    raise SystemExit(f"error: {name}.ttl(.bz2) not found in {dump}; run scripts/dbpedia_download.sh {dump}")


def lines(path: Path):
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        yield from handle


def iri_triples(path: Path, subjects: set[str]):
    """Yield (s, p, o) for IRI-valued statements whose subject is in ``subjects``.

    Only the subject is decoded for every line, which keeps a pass over the
    12 GB of files fast; literals and blank nodes are skipped.
    """
    for line in lines(path):
        if not line.startswith("<"):
            continue
        end = line.find(">")
        subject = unescape(line[1:end])
        if subject not in subjects:
            continue
        predicate_start = line.find("<", end)
        predicate_end = line.find(">", predicate_start)
        object_start = line.find("<", predicate_end + 1)
        if object_start < 0 or line[predicate_end + 1:object_start].strip():
            continue  # a literal or blank-node object
        object_end = line.find(">", object_start)
        yield subject, line[predicate_start + 1:predicate_end], unescape(line[object_start + 1:object_end])


def points(path: Path, nodes: set[str]):
    """Yield (node, lon, lat) strings from georss:point "lat lon" literals of ``nodes``."""
    for line in lines(path):
        if not line.startswith("<") or GEORSS_POINT not in line:
            continue
        subject = unescape(line[1:line.find(">")])
        if subject not in nodes:
            continue
        values = line[line.find('"') + 1:line.rfind('"')].split()
        try:
            latitude, longitude = (float(value) for value in values)
        except ValueError:
            continue
        if -90 <= latitude <= 90 and -180 <= longitude <= 180:
            yield subject, values[1], values[0]


def geval_tasks(root: Path = GEVAL_ROOT) -> list[tuple[str, str, pd.DataFrame]]:
    """(name, type, entity/label frame) for each GEval gold standard we use."""
    if not root.exists():
        raise SystemExit(f"error: {root} is missing; run `git submodule update --init --recursive`")
    tasks = []
    for kind, folder, entity_column, label_column in GEVAL_TASKS:
        for path in sorted((root / folder / "data").glob("*.tsv")):
            frame = pd.read_csv(path, sep="\t", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            frame = frame[[entity_column, label_column]].rename(columns={entity_column: "entity", label_column: "label"})
            frame = frame[(frame["entity"] != "") & (frame["label"] != "")].drop_duplicates()
            tasks.append((f"{folder}_{path.stem}", kind, frame))
    return tasks


def prepare(dump: Path, output_dir: Path, hops: int, geval_root: Path = GEVAL_ROOT) -> dict:
    tasks = geval_tasks(geval_root)
    seeds = set().union(*(set(frame["entity"]) for _, _, frame in tasks))
    graph_paths = [dump_file(dump, name) for name in GRAPH_FILES]
    geo_path = dump_file(dump, GEO_FILE)

    nodes, expanded, frontier = set(seeds), set(), set(seeds)
    with_edges, seen = set(), set()
    triples_by_file, frontier_sizes = Counter(), []
    with DatasetWriter(output_dir, "dbpedia") as writer:
        for hop in range(1, hops + 1):
            frontier_sizes.append(len(frontier))
            reached = set()
            for path in graph_paths:
                print(f"hop {hop}/{hops}: {path.name} ({len(frontier)} subjects)", file=sys.stderr)
                for triple in iri_triples(path, frontier):
                    key = hash(triple)  # instance_types files overlap; write each triple once
                    if key in seen:
                        continue
                    seen.add(key)
                    writer.triple(*triple)
                    triples_by_file[path.name] += 1
                    with_edges.add(triple[0])
                    reached.add(triple[2])
            expanded |= frontier
            nodes |= reached
            frontier = reached - expanded

        print(f"{geo_path.name}: coordinates of {len(nodes)} nodes", file=sys.stderr)
        located = set()
        for node, longitude, latitude in points(geo_path, nodes):
            wkt = point_wkt(longitude, latitude)
            writer.triple(node, GEOMETRY_PREDICATE, wkt)
            writer.geometry(node, wkt)
            located.add(node)

        coverage = {}
        for name, kind, frame in tasks:
            writer.task(name, kind, ((entity, label, "") for entity, label in frame.itertuples(index=False)),
                        f"GEval {kind} gold standard {name.split('_', 1)[1]} (cross-validation)")
            entities = set(frame["entity"])
            coverage[name] = {
                "entities": len(entities),
                "with_edges": len(entities & with_edges),
                "pct_with_edges": round(100 * len(entities & with_edges) / len(entities), 2),
                "located": len(entities & located),
            }
        return writer.write_manifest(
            sources={"dump": dump.name, "graph_files": [p.name for p in graph_paths], "geo_file": geo_path.name,
                     "gold_standards": "submodules/Evaluation-Framework/evaluation_framework/*/data"},
            decisions=[
                "files: the six DBpedia 2016-04 files used by the GeoRDF2Vec paper",
                "all IRI-valued relations of those files are kept; literals are dropped, except georss:point "
                "coordinates, which become geo:asWKT \"POINT (lon lat)\" (geo:lat/geo:long are redundant)",
                f"nodes: GEval task entities plus everything reachable along outgoing edges in {hops} hop(s); "
                f"nodes {hops} hop(s) away are leaves (their own edges are not included)",
                "duplicate triples (the two instance_types files overlap) are written once",
            ],
            benchmark="GEval",  # lemb_bench.experiments scores it with GEval, whatever the directory is called
            hops=hops,
            seeds=len(seeds),
            frontier_sizes=frontier_sizes,
            nodes=len(nodes),
            located_nodes=len(located),
            triples_by_file=dict(triples_by_file),
            task_coverage=coverage,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dump", type=Path, default=DEFAULT_DUMP,
                        help="directory with the six .ttl or .ttl.bz2 files (default: data/dbpedia)")
    parser.add_argument("--hops", type=int, default=2, help="neighbourhood radius around GEval entities (default: 2)")
    parser.add_argument("--output-dir", type=Path, help="default: data/processed/dbpedia")
    args = parser.parse_args()
    if args.hops < 1:
        parser.error("--hops must be at least 1")

    output_dir = args.output_dir or PROCESSED_DIR / "dbpedia"
    manifest = prepare(args.dump, output_dir, args.hops)
    print(f"Prepared dbpedia: {manifest['nodes']} nodes, {manifest['triples']} triples, "
          f"{manifest['relation_types']} relation types, {manifest['located_nodes']} located -> {output_dir}")
    for name, item in manifest["task_coverage"].items():
        print(f"  {name}: {item['with_edges']}/{item['entities']} entities in the graph, {item['located']} located")


if __name__ == "__main__":
    main()
