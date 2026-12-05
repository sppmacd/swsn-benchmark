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
        self.predicates = list(self.predicates)
        self.predicate = predicate_codes.astype(np.int64)

    def make_undirected(self) -> None:
        """Add the inverse of every edge, with its own predicate "<p>^-1", so walks can go both ways."""
        count = len(self.predicates)
        self.source, self.target = (np.concatenate([self.source, self.target]),
                                    np.concatenate([self.target, self.source]))
        self.predicate = np.concatenate([self.predicate, self.predicate + count])
        self.predicates = self.predicates + [f"{predicate}^-1" for predicate in self.predicates]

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


def degree_penalty(graph: Graph, alpha: float) -> np.ndarray:
    """Per-edge factor degree(target) ** -alpha, so walks rarely step into hubs.

    Degree counts in- and outgoing edges; in an undirected graph each edge is
    counted twice for both ends, which does not change the walk probabilities.
    """
    degree = np.bincount(graph.source, minlength=graph.size) + np.bincount(graph.target, minlength=graph.size)
    return degree[graph.target].astype(np.float64) ** -alpha


def avoid_visited(graph: Graph, weights: np.ndarray, order: np.ndarray, offsets: np.ndarray, counts: np.ndarray,
                  rng: np.random.Generator, sample, nodes: np.ndarray, visited: np.ndarray,
                  edges: np.ndarray, retries: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Redraw the edges in `edges` that lead back into their walk's `visited` nodes.

    Redrawing until an unvisited target comes up draws from the weights
    restricted to unvisited targets. After `retries` rounds, the rare remaining
    walks draw from their allowed edges directly. Returns the edges and a mask
    of the walks that can go on (False: every neighbour already visited).
    """
    edges = edges.copy()
    repeat = (visited == graph.target[edges][:, None]).any(axis=1)
    repeat &= counts[nodes] > 1  # a single edge back is a dead end: no redraw needed
    dead = (visited == graph.target[edges][:, None]).any(axis=1) & ~repeat
    for _ in range(retries):
        if not repeat.any():
            break
        redo = np.flatnonzero(repeat)
        edges[redo] = sample(nodes[redo])
        repeat[redo] = (visited[redo] == graph.target[edges[redo]][:, None]).any(axis=1)
    for walk in np.flatnonzero(repeat):
        node = nodes[walk]
        candidates = order[offsets[node]:offsets[node + 1]]
        allowed = candidates[~np.isin(graph.target[candidates], visited[walk])]
        if len(allowed):
            p = weights[allowed]
            edges[walk] = rng.choice(allowed, p=p / p.sum())
            repeat[walk] = False
        else:
            dead[walk] = True
    return edges, ~dead


def write_walks(graph: Graph, weights: np.ndarray, walks: int, depth: int, rng: np.random.Generator,
                handle, start_nodes: np.ndarray | None = None, acyclic: bool = False) -> int:
    """Write `walks` weighted random walks from every start node with outgoing edges.

    Tokens are v<node> and p<predicate>, one walk per line (gensim LineSentence),
    like GeoRDF2Vec.predicate_generation: node, predicate, node, ... A walk
    stops early at a node without outgoing edges (igraph stuck="return").
    start_nodes defaults to every node with outgoing edges. With acyclic, a walk
    never revisits a node: each step is drawn among the edges to unvisited nodes
    (in proportion to their weights), and the walk stops when there are none.
    """
    order = np.argsort(graph.source, kind="stable")
    counts = np.bincount(graph.source, minlength=graph.size)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    cumulative = np.cumsum(weights[order])
    base = np.concatenate([[0.0], cumulative])[offsets[:-1]]
    total = cumulative[np.maximum(offsets[1:] - 1, 0)] - base

    def sample(nodes: np.ndarray) -> np.ndarray:
        targets = base[nodes] + rng.random(len(nodes)) * total[nodes]
        positions = np.searchsorted(cumulative, targets, side="right")
        positions = np.clip(positions, offsets[nodes], offsets[nodes + 1] - 1)
        return order[positions]

    if start_nodes is None:
        start_nodes = np.flatnonzero(counts > 0)
    starts = np.repeat(start_nodes[counts[start_nodes] > 0], walks)
    written = 0
    for chunk_start in range(0, len(starts), WALK_CHUNK):
        current = starts[chunk_start:chunk_start + WALK_CHUNK].copy()
        tokens = [[f"v{node}"] for node in current.tolist()]
        alive = np.arange(len(current))
        if acyclic:
            path = np.full((len(current), depth + 1), -1, dtype=np.int64)
            path[:, 0] = current
        for step in range(depth):
            alive = alive[counts[current[alive]] > 0]
            if not len(alive):
                break
            edges = sample(current[alive])
            if acyclic:
                edges, keep = avoid_visited(graph, weights, order, offsets, counts, rng, sample,
                                            current[alive], path[alive, :step + 1], edges)
                alive, edges = alive[keep], edges[keep]
                if not len(alive):
                    break
                path[alive, step + 1] = graph.target[edges]
            current[alive] = graph.target[edges]
            for walk, predicate, node in zip(alive.tolist(), graph.predicate[edges].tolist(),
                                              graph.target[edges].tolist()):
                tokens[walk].append(f"p{predicate}")
                tokens[walk].append(f"v{node}")
        handle.write("".join(" ".join(walk) + "\n" for walk in tokens))
        written += len(tokens)
    return written


def train(dataset: Path, output_dir: Path, geo: bool, weighting: str, walks: int, depth: int, dimensions: int,
          epochs: int, window: int, skip_gram: bool, cpus: int, seed: int, export_all: bool,
          undirected: bool = False, degree_alpha: float = 0.0, acyclic: bool = False) -> dict:
    started = time.time()
    graph = Graph.read(dataset / "triples.csv")
    info = {"nodes": graph.size, "edges": len(graph.source), "relation_types": len(graph.predicates)}
    # Walks start from the subjects of the original triples, also in the undirected graph
    # (not from literals such as WKT strings, which only become reachable both ways).
    start_nodes = np.unique(graph.source)

    if geo:
        # Geometries spread along edges in both directions anyway, so this runs on the original graph.
        points, geographic = propagate_geometries(graph)
        if not geographic:
            raise SystemExit("error: no WKT geometry in the graph; GeoRDF2Vec needs geo:asWKT literals")
    if undirected:
        graph.make_undirected()
    if geo:
        distances, located = edge_distances(graph, points)
        weights = naive_weights(graph, distances, located) if weighting == "naive" else min_max_weights(graph, distances)
        info.update(geographic_nodes=geographic, located_nodes=int((~np.isnan(points[:, 0])).sum()),
                    located_edges=int(located.sum()))
    else:
        weights = np.ones(len(graph.source))
    if degree_alpha:
        weights = weights * degree_penalty(graph, degree_alpha)
    info["walk_edges"] = len(graph.source)
    print(f"graph: {info['nodes']} nodes, {info['walk_edges']} edges to walk ({time.time() - started:.0f}s)", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        walk_file = Path(scratch) / "walks.txt"
        phase = time.time()
        with walk_file.open("w", encoding="utf-8") as handle:
            info["walks"] = write_walks(graph, weights, walks, depth, rng, handle, start_nodes, acyclic)
        info["walk_seconds"] = round(time.time() - phase, 1)
        print(f"walks: {info['walks']} in {info['walk_seconds']}s "
              f"({walk_file.stat().st_size / 2**20:.0f} MB)", flush=True)
        phase = time.time()
        model = Word2Vec(corpus_file=str(walk_file), vector_size=dimensions, window=window, sg=int(skip_gram),
                         min_count=0, workers=cpus, epochs=epochs, seed=seed)
        info["word2vec_seconds"] = round(time.time() - phase, 1)
        print(f"word2vec: {info['word2vec_seconds']}s", flush=True)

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
                       "cpus": cpus, "seed": seed, "undirected": undirected, "degree_penalty": degree_alpha,
                       "acyclic": acyclic},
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
    parser.add_argument("--undirected", action="store_true",
                        help="add an inverse edge <p>^-1 for every edge, so walks go both ways (paper: directed)")
    parser.add_argument("--degree-penalty", type=float, default=0.0, metavar="ALPHA",
                        help="multiply the weight of a step into node v by degree(v)^-ALPHA (paper: 0, off)")
    parser.add_argument("--acyclic", action="store_true", help="walks never revisit a node (paper: they may)")
    args = parser.parse_args()

    manifest = train(args.dataset, args.output_dir, args.geo, args.weighting, args.walks, args.depth, args.dimensions,
                     args.epochs, args.window, args.skip_gram, args.cpus, args.seed, args.all,
                     args.undirected, args.degree_penalty, args.acyclic)
    print(f"{manifest['method']} on {manifest['dataset']}: {manifest['walks']} walks, "
          f"{manifest['embedded_entities']} vectors in {manifest['seconds']}s -> {args.output_dir / 'embeddings.txt'}")


if __name__ == "__main__":
    main()
