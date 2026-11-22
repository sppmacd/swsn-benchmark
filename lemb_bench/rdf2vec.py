import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from gensim.models import Word2Vec
from pyproj import Geod
from shapely import GeometryCollection, from_wkt

from lemb_bench.unified import task_entities

# GeoRDF2Vec.extract_geometry: a node is geographic if its label contains WKT.
WKT_PATTERN = re.compile(r"(POINT|LINESTRING|POLYGON|MULTIPOINT|MULTILINESTRING|MULTIPOLYGON|GEOMETRYCOLLECTION)(\s?\(.+)(\))")
WGS84 = Geod(ellps="WGS84")
WALK_CHUNK = 100_000


class Graph:
    """Directed multigraph of a triples.csv with integer node and predicate ids."""

    def __init__(self, triples: pd.DataFrame):
        # Number nodes by first appearance in (subject, object) order, as
        # igraph's Graph.TupleList does in GeoRDF2Vec.read_kg_file; the
        # min_max_normalization weights depend on this order.
        ends = np.empty(2 * len(triples), dtype=object)
        ends[0::2] = triples["subject"].to_numpy()
        ends[1::2] = triples["object"].to_numpy()
        codes, nodes = pd.factorize(ends)
        self.names = list(nodes)
        self.source = codes[0::2].astype(np.int64)
        self.target = codes[1::2].astype(np.int64)
        predicate_codes, self.predicates = pd.factorize(triples["predicate"].to_numpy())
        self.predicate = predicate_codes.astype(np.int64)

    @classmethod
    def read(cls, path: Path) -> "Graph":
        # keep_default_na=False: literals such as "NA" or "null" stay strings.
        return cls(pd.read_csv(path, dtype=str, keep_default_na=False))

    @property
    def size(self) -> int:
        return len(self.names)


def propagate_geometries(graph: Graph) -> tuple[np.ndarray, int]:
    """(lon/lat point per node or NaN, number of geographic nodes).

    Same result as GeoRDF2Vec.neighborhood_flood + geom_preparation: a node
    with WKT keeps its own geometry; any other node takes the centroid of the
    geometries of all geographic nodes at the smallest undirected distance.
    """
    shapes = {}
    for node, name in enumerate(graph.names):
        match = WKT_PATTERN.search(name)
        if match:
            shape = from_wkt(match[0], on_invalid="ignore")
            if shape is not None and not shape.is_empty:
                shapes[node] = shape
    points = np.full((graph.size, 2), np.nan)
    if not shapes:
        return points, 0

    neighbours = [[] for _ in range(graph.size)]
    for a, b in zip(graph.source.tolist(), graph.target.tolist()):
        neighbours[a].append(b)
        neighbours[b].append(a)

    # The centroid of a GeometryCollection (what the original computes) is the
    # mean of its members' centroids weighted by area, or by length if no member
    # is a polygon, or by point count if all are points. Precomputing each
    # member's centroid and weight avoids building collections of thousands of
    # polygons for every node.
    dimension = np.full(graph.size, -1)
    weight = np.zeros(graph.size)
    member = np.zeros((graph.size, 2))
    for node, shape in shapes.items():
        dimension[node] = shapely.get_dimensions(shape)
        weight[node] = (shape.area if dimension[node] == 2 else shape.length if dimension[node] == 1
                        else shapely.get_num_geometries(shape))
        point = shape.centroid
        member[node] = (point.x, point.y)

    centroids = {}

    def centroid(sources: frozenset):
        key = id(sources)
        if key not in centroids:
            if len(sources) == 1:
                point = member[next(iter(sources))]
            else:
                rows = np.fromiter(sources, dtype=np.int64, count=len(sources))
                rows = rows[dimension[rows] == dimension[rows].max()]
                total = weight[rows].sum()
                if total > 0:
                    point = weight[rows] @ member[rows] / total
                else:  # degenerate shapes: let GEOS decide
                    collection = GeometryCollection([shapes[node] for node in sources]).centroid
                    point = np.array([collection.x, collection.y])
            centroids[key] = (sources, point)  # keep the set alive while its id is a key
        return centroids[key][1]

    frontier = {node: frozenset([node]) for node in shapes}
    visited = set(frontier)
    while frontier:
        for node, sources in frontier.items():
            points[node] = centroid(sources)
        # Collect each new node's distinct source sets first and merge them once:
        # unioning per edge is quadratic at hubs with thousands of neighbours.
        contributions: dict[int, dict[int, frozenset]] = {}
        for node, sources in frontier.items():
            for neighbour in neighbours[node]:
                if neighbour not in visited:
                    contributions.setdefault(neighbour, {})[id(sources)] = sources
        merged: dict[frozenset, frozenset] = {}
        reached: dict[int, frozenset] = {}
        for neighbour, sets in contributions.items():
            if len(sets) == 1:
                reached[neighbour] = next(iter(sets.values()))
                continue
            key = frozenset(sets)
            if key not in merged:
                merged[key] = frozenset().union(*sets.values())
            reached[neighbour] = merged[key]
        visited.update(reached)
        frontier = reached
    return points, len(shapes)


def edge_distances(graph: Graph, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geodesic length in km of every edge, and whether both ends have a point."""
    a, b = points[graph.source], points[graph.target]
    located = ~(np.isnan(a).any(axis=1) | np.isnan(b).any(axis=1))
    distances = np.zeros(len(graph.source))
    if located.any():
        _, _, metres = WGS84.inv(a[located, 0], a[located, 1], b[located, 0], b[located, 1])
        distances[located] = np.asarray(metres) / 1000.0
    return distances, located


def naive_weights(graph: Graph, distances: np.ndarray, located: np.ndarray) -> np.ndarray:
    """exp(-km) per edge (1 without geometry), as GeoRDF2Vec's 'naive' strategy.

    Walks only use weight ratios among a node's outgoing edges, so each node's
    weights are divided by exp(-shortest outgoing km); this gives the same walks
    without exp(-800) underflowing to 0 for long edges.
    """
    shortest = np.full(graph.size, np.inf)
    np.minimum.at(shortest, graph.source[located], distances[located])
    weights = np.ones(len(distances))
    weights[located] = np.exp(-(distances[located] - shortest[graph.source[located]]))
    return weights


def min_max_weights(graph: Graph, distances: np.ndarray) -> np.ndarray:
    """GeoRDF2Vec's 'min_max_normalization' strategy.

    For every node, distances of its incident edges (missing geometry counts
    as 0 km) are min-max scaled and the weight is exp(-scaled). The original
    loops over nodes in index order and each edge keeps the value written by
    its higher-numbered end, which is reproduced here.
    """
    lowest = np.full(graph.size, np.inf)
    highest = np.full(graph.size, -np.inf)
    for ends in (graph.source, graph.target):
        np.minimum.at(lowest, ends, distances)
        np.maximum.at(highest, ends, distances)
    owner = np.maximum(graph.source, graph.target)
    span = highest[owner] - lowest[owner]
    scaled = np.divide(distances - lowest[owner], span, out=np.zeros_like(distances), where=span > 0)
    return np.exp(-scaled)


def write_walks(graph: Graph, weights: np.ndarray, walks: int, depth: int, rng: np.random.Generator,
                handle) -> int:
    """Write `walks` weighted random walks from every node with outgoing edges.

    Tokens are v<node> and p<predicate>, one walk per line (gensim LineSentence),
    like GeoRDF2Vec.predicate_generation: node, predicate, node, ... A walk
    stops early at a node without outgoing edges (igraph stuck="return").
    """
    order = np.argsort(graph.source, kind="stable")
    counts = np.bincount(graph.source, minlength=graph.size)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    cumulative = np.cumsum(weights[order])
    base = np.concatenate([[0.0], cumulative])[offsets[:-1]]
    total = cumulative[np.maximum(offsets[1:] - 1, 0)] - base

    starts = np.repeat(np.flatnonzero(counts > 0), walks)
    written = 0
    for chunk_start in range(0, len(starts), WALK_CHUNK):
        current = starts[chunk_start:chunk_start + WALK_CHUNK].copy()
        tokens = [[f"v{node}"] for node in current.tolist()]
        alive = np.arange(len(current))
        for _ in range(depth):
            alive = alive[counts[current[alive]] > 0]
            if not len(alive):
                break
            nodes = current[alive]
            targets = base[nodes] + rng.random(len(nodes)) * total[nodes]
            positions = np.searchsorted(cumulative, targets, side="right")
            positions = np.clip(positions, offsets[nodes], offsets[nodes + 1] - 1)
            edges = order[positions]
            current[alive] = graph.target[edges]
            for walk, predicate, node in zip(alive.tolist(), graph.predicate[edges].tolist(),
                                              graph.target[edges].tolist()):
                tokens[walk].append(f"p{predicate}")
                tokens[walk].append(f"v{node}")
        handle.write("".join(" ".join(walk) + "\n" for walk in tokens))
        written += len(tokens)
    return written


def train(dataset: Path, output_dir: Path, geo: bool, weighting: str, walks: int, depth: int, dimensions: int,
          epochs: int, window: int, skip_gram: bool, cpus: int, seed: int, export_all: bool) -> dict:
    started = time.time()
    graph = Graph.read(dataset / "triples.csv")
    info = {"nodes": graph.size, "edges": len(graph.source), "relation_types": len(graph.predicates)}

    if geo:
        points, geographic = propagate_geometries(graph)
        if not geographic:
            raise SystemExit("error: no WKT geometry in the graph; GeoRDF2Vec needs geo:asWKT literals")
        distances, located = edge_distances(graph, points)
        weights = naive_weights(graph, distances, located) if weighting == "naive" else min_max_weights(graph, distances)
        info.update(geographic_nodes=geographic, located_nodes=int((~np.isnan(points[:, 0])).sum()),
                    located_edges=int(located.sum()))
    else:
        weights = np.ones(len(graph.source))

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        walk_file = Path(scratch) / "walks.txt"
        with walk_file.open("w", encoding="utf-8") as handle:
            info["walks"] = write_walks(graph, weights, walks, depth, rng, handle)
        model = Word2Vec(corpus_file=str(walk_file), vector_size=dimensions, window=window, sg=int(skip_gram),
                         min_count=0, workers=cpus, epochs=epochs, seed=seed)

    # GEval's TXT format: "<IRI> v1 v2 ...", whitespace separated, one entity per line.
    wanted = None if export_all else task_entities(dataset)
    exported = set()
    with (output_dir / "embeddings.txt").open("w", encoding="utf-8") as handle:
        for node, name in enumerate(graph.names):
            if wanted is not None and name not in wanted:
                continue
            if wanted is None and (not name.startswith(("http", "urn:")) or " " in name):
                continue
            token = f"v{node}"
            if token in model.wv:
                handle.write(name + " " + " ".join(f"{value:.6f}" for value in model.wv[token]) + "\n")
                exported.add(name)
    info["embedded_entities"] = len(exported)
    # Task entities absent from the graph or never visited by a walk get no vector.
    info["task_entities_without_vector"] = len(wanted - exported) if wanted is not None else None

    manifest = {
        "dataset": dataset.name,
        "method": "GeoRDF2Vec" if geo else "RDF2Vec",
        "parameters": {"geo": geo, "weighting": weighting if geo else None, "walks": walks, "depth": depth,
                       "dimensions": dimensions, "epochs": epochs, "window": window, "skip_gram": skip_gram,
                       "cpus": cpus, "seed": seed},
        **info,
        "seconds": round(time.time() - started, 1),
        "reproducible": cpus == 1 and os.environ.get("PYTHONHASHSEED") is not None,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="prepared dataset, e.g. data/processed/geonames_PL")
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--geo", action="store_true", help="GeoRDF2Vec spatial edge weights (default: plain RDF2Vec)")
    parser.add_argument("--weighting", choices=("naive", "min_max_normalization"), default="min_max_normalization",
                        help="spatial weighting strategy (GeoRDF2Vec default: min_max_normalization)")
    parser.add_argument("--walks", type=int, default=100, help="walks per node (paper: 100)")
    parser.add_argument("--depth", type=int, default=8, help="maximum steps per walk (paper: 8)")
    parser.add_argument("--dimensions", type=int, default=200, help="vector size (paper: 200)")
    parser.add_argument("--epochs", type=int, default=10, help="word2vec epochs (paper: 10)")
    parser.add_argument("--window", type=int, default=5, help="word2vec window (paper: gensim default 5)")
    parser.add_argument("--skip-gram", action="store_true", help="skip-gram instead of CBOW (paper: CBOW)")
    parser.add_argument("--cpus", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=15, help="seed for walks and word2vec (paper: 15)")
    parser.add_argument("--all", action="store_true", help="export all IRI nodes, not only task entities")
    args = parser.parse_args()

    manifest = train(args.dataset, args.output_dir, args.geo, args.weighting, args.walks, args.depth, args.dimensions,
                     args.epochs, args.window, args.skip_gram, args.cpus, args.seed, args.all)
    print(f"{manifest['method']} on {manifest['dataset']}: {manifest['walks']} walks, "
          f"{manifest['embedded_entities']} vectors in {manifest['seconds']}s -> {args.output_dir / 'embeddings.txt'}")


if __name__ == "__main__":
    main()
