"""SE-KGE in ./run-experiments (lemb_bench.experiments; docs/algorithms/se-kge.md).

A prepared dataset is converted to SE-KGE's input (the format of its DBGeo
data), SE-KGE is trained in its own Python 2.7 environment
(scripts/algorithms/se_kge_train.py; set up as lemb_bench.legacy describes),
and every task entity gets the trained encoder's vector: its type's learned
vector concatenated with the Space2Vec ("theory") encoding of its location,
or with SE-KGE's learned no-location vector.

Conversion:
- one type ("mode") per node: its first rdf:type class in sorted order, else
  Entity (IRIs) or Literal, as scripts/algorithms/adapt_kgbench_to_se_kge.py does;
- relation r gets the ids "2r" and "2r+1" (its inverse); the graph holds both
  directions of the training triples;
- 1% of the triples (at most 2,000) are held out for validation and as many
  for testing (lemb_bench.legacy.split); each becomes a query with one and one
  with up to 100 negatives, never a true answer, as in DBGeo;
- id2geo.pkl: WGS84 lon/lat of every node in geometries.csv and of every WKT
  literal (centroids), used by SE-KGE's --geo_info geo.
"""

import hashlib
import json
import math
import os
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import GeometryCollection, from_wkt

from lemb_bench import legacy

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
WKT = re.compile(r"^\s*(POINT|LINESTRING|POLYGON|MULTIPOINT|MULTILINESTRING|MULTIPOLYGON|GEOMETRYCOLLECTION)\s*\(",
                 re.IGNORECASE)
NEGATIVES = 100
# graphqa/dbgeo_geoqa_full.sh, the paper's full model, except --geo_info: our
# coordinates are WGS84 lon/lat (geo, with the radii in degrees that SE-KGE
# uses as defaults for it), not projected metres (projbbox). No geographic
# query files exist for our datasets, so --geo_train is off.
SETTINGS = [
    "--embed_dim", "64", "--depth", "0", "--geo_info", "geo", "--spa_enc_type", "theory",
    "--enc_agg_type", "concat", "--spa_embed_dim", "64", "--freq", "16", "--max_radius", "360",
    "--min_radius", "0.0001", "--spa_f_act", "sigmoid", "--freq_init", "geometric",
    "--spa_enc_use_postmat", "T", "--spa_enc_embed_norm", "F", "--anchor_sample_method", "fromid2geo",
    "--num_rbf_anchor_pts", "0", "--rbf_kernal_size", "0", "--num_hidden_layer", "1", "--hidden_dim", "512",
    "--use_layn", "T", "--skip_connection", "T", "--dropout", "0.5", "--decoder", "bilinear_blockdiag",
    "--inter_decoder", "min_simple", "--inter_decoder_atten_type", "concat_norm_postm",
    "--inter_decoder_atten_act", "leakyrelu", "--inter_decoder_atten_f_act", "sigmoid",
    "--inter_decoder_atten_num", "1", "--opt", "adam", "--lr", "0.001", "--batch_size", "2048",
    "--tol", "1e-6", "--edge_conv",
]
BATCH_SIZE = 2048
EPOCHS = 5  # passes over the training edges, bounded below
MIN_ITERATIONS, MAX_ITERATIONS = 200, 20000


def dump(value, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=2)  # readable by SE-KGE's Python 2.7


def mode_names(classes) -> dict[str, str]:
    """Readable, unique mode names for rdf:type classes ('.' is not allowed in torch module names)."""
    names, owner = {}, {}
    for value in sorted(set(classes)):
        tail = re.split(r"[/#:]", value.rstrip("/#"))[-1]
        name = "RDF_" + (re.sub(r"[^A-Za-z0-9]+", "_", tail).strip("_") or "Type")
        if owner.setdefault(name, value) != value:
            name = f"{name}_{hashlib.sha1(value.encode('utf-8')).hexdigest()[:8]}"
        names[value] = name
    return names


def node_modes(data: legacy.Triples) -> list[str]:
    modes = np.where(data.literal, "Literal", "Entity").astype(object)
    if RDF_TYPE in data.relations:
        typed = data.triples[data.triples[:, 1] == data.relations.index(RDF_TYPE)]
        frame = pd.DataFrame({"node": typed[:, 0], "class": [data.names[o] for o in typed[:, 2].tolist()]})
        first = frame.groupby("node")["class"].min()
        names = mode_names(first.tolist())
        modes[first.index.to_numpy()] = [names[value] for value in first]
    return [str(mode) for mode in modes]


def locations(dataset: Path, data: legacy.Triples) -> dict[int, list[float]]:
    """id2geo: [lon, lat] of nodes with a geometry (centroid of all their geometries)."""
    index = {name: node for node, name in enumerate(data.names)}
    shapes = defaultdict(list)
    geometries = pd.read_csv(dataset / "geometries.csv", dtype=str, keep_default_na=False)
    for entity, wkt in zip(geometries["entity"], geometries["wkt"]):
        if entity in index:
            shapes[index[entity]].append(wkt)
    for node in np.flatnonzero(data.literal).tolist():
        if WKT.match(data.names[node]):
            shapes[node].append(data.names[node])
    id2geo = {}
    for node, texts in shapes.items():
        parsed = [shape for shape in (from_wkt(text, on_invalid="ignore") for text in texts)
                  if shape is not None and not shape.is_empty]
        if parsed:
            point = (parsed[0] if len(parsed) == 1 else GeometryCollection(parsed)).centroid
            id2geo[int(node)] = [float(point.x), float(point.y)]
    return id2geo


def convert(dataset: Path, input_dir: Path, seed: int) -> tuple[legacy.Triples, dict]:
    """Write graph_data.pkl, {train,val,test}_edges.pkl and id2geo.pkl; return the data and counts."""
    input_dir.mkdir(parents=True, exist_ok=True)
    data = legacy.Triples(dataset)
    modes = node_modes(data)
    train, valid, test = legacy.split(data.triples, len(data.names), len(data.relations), seed)

    def forward(s: int, r: int, o: int):
        return (modes[s], str(2 * r), modes[o])

    def inverse(s: int, r: int, o: int):
        return (modes[o], str(2 * r + 1), modes[s])

    triples = data.triples.tolist()  # Python ints: NumPy 2 scalars do not unpickle in Python 2.7
    templates = {template for s, r, o in triples for template in (forward(s, r, o), inverse(s, r, o))}
    adjacency = {template: defaultdict(set) for template in templates}
    train_edges = []
    for s, r, o in train.tolist():
        adjacency[forward(s, r, o)][s].add(o)
        adjacency[inverse(s, r, o)][o].add(s)
        train_edges += [(("1-chain", (s, forward(s, r, o), o)), None, None),
                        (("1-chain", (o, inverse(s, r, o), s)), None, None)]
    relations = defaultdict(list)
    for head, relation, tail in sorted(templates):
        relations[head].append((tail, relation))
    node_maps = defaultdict(list)
    for node, mode in enumerate(modes):
        node_maps[mode].append(node)
    inverses = {}
    for r in range(len(data.relations)):
        inverses[2 * r], inverses[2 * r + 1] = 2 * r + 1, 2 * r
    dump((dict(relations), adjacency, dict(node_maps), inverses), input_dir / "graph_data.pkl")
    dump(train_edges, input_dir / "train_edges.pkl")

    # A query asks for the subject (target) given the object (anchor); negatives
    # are nodes of the subject's type that are not a subject of (?, r, object).
    answers = defaultdict(set)
    for s, r, o in triples:
        answers[(o, r)].add(s)
    pools = {mode: np.asarray(nodes) for mode, nodes in node_maps.items()}
    rng = np.random.default_rng(seed)
    queries = {}
    for name, rows in (("val", valid), ("test", test)):
        written = []
        for s, r, o in rows.tolist():
            pool = pools[modes[s]]
            candidates = pool[~np.isin(pool, list(answers[(o, r)]))]
            if not len(candidates):
                continue
            negatives = rng.choice(candidates, size=min(NEGATIVES, len(candidates)), replace=False).tolist()
            query = ("1-chain", (s, forward(s, r, o), o))
            written.append((query, negatives[:1], None))
            if len(negatives) > 1:
                written.append((query, negatives, None))
        dump(written, input_dir / f"{name}_edges.pkl")
        queries[name] = len(written)

    id2geo = locations(dataset, data)
    dump(id2geo, input_dir / "id2geo.pkl")
    return data, {
        "nodes": len(data.names), "relations": len(data.relations), "modes": len(node_maps),
        "relation_templates": len(templates), "located_nodes": len(id2geo),
        "split": {"train": len(train), "valid": len(valid), "test": len(test)}, "queries": queries,
    }


def run(dataset: Path, output_dir: Path, seed: int, walk_options: dict | None = None) -> dict:
    """The `se-kge` algorithm of ./run-experiments: writes embeddings.txt, then manifest.json."""
    started = time.time()
    command = legacy.python("SE_KGE")
    root = legacy.setting("SE_KGE_ROOT", "SE_KGE")
    input_dir, model_dir = output_dir / "input", output_dir / "model"
    data, info = convert(dataset, input_dir, seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    iterations = math.ceil(EPOCHS * 2 * info["split"]["train"] / BATCH_SIZE)
    iterations = min(MAX_ITERATIONS, max(MIN_ITERATIONS, iterations))
    validate_every = max(50, iterations // 10)
    arguments = [
        "--se-kge-root", root, "--vectors", legacy.path_for(command, output_dir / "vectors.tsv"),
        "--seed", str(seed), "--",
        "--data_dir", legacy.path_for(command, input_dir) + "/",
        "--model_dir", legacy.path_for(command, model_dir) + "/",
        "--log_dir", legacy.path_for(command, model_dir) + "/",
        "--device", os.environ.get("SE_KGE_DEVICE", "cpu"),
        "--max_iter", str(iterations), "--val_every", str(validate_every), "--max_burn_in", str(iterations + 1),
        *SETTINGS,
    ]
    legacy.run(command, legacy.SCRIPTS / "se_kge_train.py", arguments, output_dir / "train.log")

    vectors = legacy.read_vectors(output_dir / "vectors.tsv")
    written, missing = legacy.write_task_vectors(dataset, vectors, data.names, output_dir / "embeddings.txt")
    manifest = {
        "dataset": dataset.name, "method": "SE-KGE",
        "parameters": {"seed": seed, "max_iterations": iterations, "validate_every": validate_every,
                       "settings": " ".join(SETTINGS)},
        **info, "embedded_entities": written, "task_entities_without_vector": missing,
        "seconds": round(time.time() - started, 1),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"  {written} vectors ({missing} task entities without one) in {manifest['seconds']}s", flush=True)
    return manifest
