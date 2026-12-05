"""Demo: RDF2Vec and GeoRDF2Vec embeddings (lemb_bench.rdf2vec).

    uv run python -m lemb_bench.rdf2vec data/processed/geonames_PL -o out/embeddings/geonames_PL/rdf2vec
    uv run python -m lemb_bench.rdf2vec data/processed/geonames_PL -o out/embeddings/geonames_PL/georddf2vec --geo

lemb_bench.rdf2vec re-implements submodules/GeoRDF2Vec/geo_rdf2vec.py so that
it runs on our machines. The tests run the original code on a small graph and
check that geometry propagation, both edge-weighting strategies and the walk
format give the same results; the last ones show why the original vectors
are never trained.
"""

import math
from collections import defaultdict
from itertools import chain

import numpy as np
import pytest
from gensim.models import Word2Vec
from geopy.distance import geodesic
from sklearn.preprocessing import MinMaxScaler

from helpers import CITIES, EX, write_dataset
from lemb_bench.rdf2vec import (
    Graph,
    degree_penalty,
    edge_distances,
    min_max_weights,
    naive_weights,
    propagate_geometries,
    train,
    write_walks,
)
from lemb_bench.unified import GEOMETRY_PREDICATE

R = EX + "r"
# Three located resources a few km apart (a point, a polygon, a point), nodes
# 1-3 hops away from them, and one component without any geometry.
EQUIVALENCE_TRIPLES = [
    (EX + "a", GEOMETRY_PREDICATE, "POINT (20.00 52.00)"),
    (EX + "b", GEOMETRY_PREDICATE, "POLYGON ((20.03 52.03, 20.03 52.04, 20.04 52.04, 20.04 52.03, 20.03 52.03))"),
    (EX + "c", GEOMETRY_PREDICATE, "POINT (20.02 52.01)"),
    (EX + "a", R, EX + "hub"), (EX + "c", R, EX + "hub"), (EX + "hub", R, EX + "top"),
    (EX + "b", R, EX + "other"), (EX + "other", R, EX + "top"), (EX + "d", R, EX + "a"),
    (EX + "a", R, EX + "c"), (EX + "d", R, EX + "hub"),
    (EX + "lonely", R, EX + "nowhere"),
]


@pytest.fixture
def original(tmp_path, georddf2vec, monkeypatch):
    """The original GeoRDF2Vec on the equivalence graph, run without worker processes.

    geopy.geodesic is patched to receive (lat, lon) - the original passes
    (lon, lat) - so both implementations measure the same distances.
    """
    monkeypatch.setattr(georddf2vec, "geodesic", lambda a, b: geodesic(a[0][::-1], b[0][::-1]))
    root = write_dataset(tmp_path / "equivalence", EQUIVALENCE_TRIPLES)
    model = object.__new__(georddf2vec.GeoRDF2Vec)
    model.cpu_count = 1
    model.graph = model.read_kg_file(str(root / "triples.csv"))
    model.geometry_cache = {v.index: model.extract_geometry(v["name"]) for v in model.graph.vs}
    geo_nodes = [vertex for vertex, (is_geo, _) in model.geometry_cache.items() if is_geo]

    # neighborhood_flood with its process_chunk called in this process.
    visited, previous, order, assigned = set(), 0, 1, defaultdict(list)
    while True:
        results = []
        model.process_chunk(geo_nodes, model.graph, model.geometry_cache, visited, order, results)
        reached = set()
        for local, neighbours in results:
            for vertex, geometries in local.items():
                assigned[vertex].extend(geometries)
            reached |= neighbours
        visited |= reached
        if len(visited) == previous:
            break
        previous, order = len(visited), order + 1
    model.geo_vertex_list = defaultdict(list, map(model.geom_preparation, assigned.items()))
    return root, model


def test_geometry_propagation_matches_original(original):
    root, model = original
    graph = Graph.read(root / "triples.csv")
    points, geographic = propagate_geometries(graph)
    assert geographic == 3
    for vertex in model.graph.vs:
        theirs = model.geo_vertex_list.get(vertex.index)
        ours = points[graph.names.index(vertex["name"])]
        if theirs:
            assert ours == pytest.approx(model.extract_point_coordinates(theirs[0])[0])
        else:
            assert np.isnan(ours).all(), vertex["name"]  # the component without geometry


def test_min_max_weights_match_original(original):
    root, model = original
    # The loop of GeoRDF2Vec.kg_training for spatial_weighting_strategy="min_max_normalization".
    graph, geo = model.graph, model.geo_vertex_list
    for edge in graph.es:
        edge["distance"] = model.spatial_distance_calculation(geo[edge.source], geo[edge.target])
    edge_distance_df = graph.get_edge_dataframe()
    for graph_node in graph.vs:
        node_id = graph_node.index
        node_neighbors = graph.neighbors(node_id, mode="all")
        if node_neighbors:
            neighbor_edge_data = edge_distance_df[(((edge_distance_df["source"] == node_id) & (edge_distance_df["target"].isin(node_neighbors))) | ((edge_distance_df["source"].isin(node_neighbors)) & (edge_distance_df["target"] == node_id)))]
            normalized = MinMaxScaler().fit_transform(np.array(neighbor_edge_data["distance"].tolist()).reshape(-1, 1))
            for edge_id, weight in zip(neighbor_edge_data.index.tolist(), [math.exp(-d) for d in normalized.flatten()]):
                graph.es[edge_id]["weight"] = weight

    ours = Graph.read(root / "triples.csv")
    distances, _ = edge_distances(ours, propagate_geometries(ours)[0])
    assert min_max_weights(ours, distances) == pytest.approx(graph.es["weight"], rel=1e-6)


def test_naive_weights_give_original_walk_probabilities(original):
    root, model = original
    graph, geo = model.graph, model.geo_vertex_list
    theirs = np.array([model.spatial_weighting_calculation(geo[e.source], geo[e.target]) for e in graph.es])

    ours_graph = Graph.read(root / "triples.csv")
    points, _ = propagate_geometries(ours_graph)
    ours = naive_weights(ours_graph, *edge_distances(ours_graph, points))
    # Walks pick among a node's outgoing edges in proportion to the weights.
    for node in set(ours_graph.source.tolist()):
        edges = ours_graph.source == node
        assert ours[edges] / ours[edges].sum() == pytest.approx(theirs[edges] / theirs[edges].sum(), rel=1e-6)


def test_walks_have_the_original_token_order(georddf2vec, tmp_path):
    triples = [(EX + "a", EX + "p1", EX + "b"), (EX + "b", EX + "p2", EX + "c")]
    root = write_dataset(tmp_path / "path", triples)
    graph = Graph.read(root / "triples.csv")
    walk_file = tmp_path / "walks.txt"
    with walk_file.open("w") as handle:
        write_walks(graph, np.ones(2), walks=1, depth=4, rng=np.random.default_rng(0), handle=handle)
    first = walk_file.read_text().splitlines()[0].split()
    decoded = [graph.names[int(t[1:])] if t[0] == "v" else graph.predicates[int(t[1:])] for t in first]

    model = object.__new__(georddf2vec.GeoRDF2Vec)
    model.graph = model.read_kg_file(str(root / "triples.csv"))
    path = [model.graph.get_eid(EX + "a", EX + "b"), model.graph.get_eid(EX + "b", EX + "c")]
    assert decoded == model.predicate_generation(path)


def test_original_training_leaves_vectors_untrained():
    """geo_rdf2vec.py: corpus = chain.from_iterable(...); build_vocab(corpus); train(corpus)."""
    walks = [[["a", "p", "b"]] * 20, [["b", "p", "c"]] * 20]
    corpus = chain.from_iterable(walks)
    model = Word2Vec(min_count=0, workers=1, seed=15, vector_size=8)
    model.build_vocab(corpus)
    initial = model.wv["a"].copy()
    model.train(corpus, total_examples=model.corpus_count, epochs=10)  # the iterator is already exhausted
    assert np.allclose(initial, model.wv["a"])

    sentences = list(chain.from_iterable(walks))  # a re-iterable corpus trains
    model = Word2Vec(min_count=0, workers=1, seed=15, vector_size=8)
    model.build_vocab(sentences)
    initial = model.wv["a"].copy()
    model.train(sentences, total_examples=model.corpus_count, epochs=10)
    assert not np.allclose(initial, model.wv["a"])


def read_walks(graph, tmp_path, weights, **options):
    walk_file = tmp_path / "walks.txt"
    with walk_file.open("w") as handle:
        write_walks(graph, weights, rng=np.random.default_rng(0), handle=handle, **options)
    return [[graph.names[int(t[1:])] for t in line.split() if t[0] == "v"] for line in walk_file.read_text().splitlines()]


def test_undirected_graph_has_inverse_edges(tmp_path):
    root = write_dataset(tmp_path / "pair", [(EX + "a", R, EX + "b")])
    graph = Graph.read(root / "triples.csv")
    graph.make_undirected()
    assert graph.predicates == [R, R + "^-1"]
    walks = read_walks(graph, tmp_path, np.ones(2), walks=1, depth=1)
    assert [EX + "b", EX + "a"] in walks  # b -> a along the inverse edge


def test_acyclic_walks_never_revisit_a_node(tmp_path):
    ring = [(EX + f"n{i}", R, EX + f"n{(i + 1) % 4}") for i in range(4)] + [(EX + "n0", R, EX + "n2")]
    graph = Graph.read(write_dataset(tmp_path / "ring", ring) / "triples.csv")
    graph.make_undirected()
    weights = np.ones(len(graph.source))
    cyclic = read_walks(graph, tmp_path, weights, walks=50, depth=8)
    assert any(len(set(walk)) < len(walk) for walk in cyclic)
    acyclic = read_walks(graph, tmp_path, weights, walks=50, depth=8, acyclic=True)
    assert all(len(set(walk)) == len(walk) for walk in acyclic)
    assert max(map(len, acyclic)) == 4  # every node once, then no way on


def test_degree_penalty_steers_walks_away_from_hubs(tmp_path):
    triples = [(EX + "s", R, EX + "hub"), (EX + "s", R, EX + "leaf")]
    triples += [(EX + "hub", R, EX + f"x{i}") for i in range(20)]
    graph = Graph.read(write_dataset(tmp_path / "hub", triples) / "triples.csv")
    start = np.array([graph.names.index(EX + "s")])

    def share_into_hub(weights):
        walks = read_walks(graph, tmp_path, weights, walks=2000, depth=1, start_nodes=start)
        return np.mean([walk[1] == EX + "hub" for walk in walks])

    assert share_into_hub(np.ones(len(graph.source))) == pytest.approx(0.5, abs=0.05)
    # degree(hub) = 21, degree(leaf) = 1: P(hub) = (1/21) / (1/21 + 1) = 0.045
    assert share_into_hub(degree_penalty(graph, 1.0)) == pytest.approx(1 / 22, abs=0.02)


@pytest.mark.parametrize("geo", [False, True], ids=["RDF2Vec", "GeoRDF2Vec"])
def test_train_with_undirected_acyclic_degree_penalised_walks(tiny_dataset, tmp_path, geo):
    manifest = train(tiny_dataset, tmp_path / "run", geo=geo, weighting="min_max_normalization", walks=20,
                     depth=4, dimensions=16, epochs=5, window=5, skip_gram=False, cpus=1, seed=1, export_all=False,
                     undirected=True, degree_alpha=1.0, acyclic=True)
    assert manifest["walk_edges"] == 2 * manifest["edges"]
    assert manifest["task_entities_without_vector"] == 0


@pytest.mark.parametrize("geo", [False, True], ids=["RDF2Vec", "GeoRDF2Vec"])
def test_train_writes_vectors_for_task_entities(tiny_dataset, tmp_path, geo):
    manifest = train(tiny_dataset, tmp_path / "run", geo=geo, weighting="min_max_normalization", walks=20,
                     depth=4, dimensions=16, epochs=5, window=5, skip_gram=False, cpus=1, seed=1, export_all=False)
    lines = (tmp_path / "run" / "embeddings.txt").read_text(encoding="utf-8").splitlines()
    vectors = {line.split()[0]: line.split()[1:] for line in lines}
    assert set(vectors) == {EX + city for city in CITIES}
    assert all(len(vector) == 16 for vector in vectors.values())
    assert manifest["task_entities_without_vector"] == 0
    if geo:
        assert manifest["geographic_nodes"] == len(CITIES)
