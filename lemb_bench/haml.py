"""HAML in ./run-experiments (lemb_bench.experiments; docs/algorithms/haml.md).

A prepared dataset is converted to HAML's input, data/<name>.pkl with integer
triples, written directly as scripts/algorithms/adapt_kgbench_to_haml.py does
(HAML's own data2pkl would leak the held-out triples into the training graph).
HAML is meta-trained in its own Python 3.7 + DGL environment
(scripts/algorithms/haml_train.py; set up as lemb_bench.legacy describes), and
every task entity gets HAML's EntInit + RGCN representation of it in the
training graph. HAML has no coordinate input: geography reaches it only
through the graph.

1% of the triples (at most 2,000) are held out for validation and as many for
testing (lemb_bench.legacy.split); every node and relation keeps a training
triple, as HAML requires. The number of sampled training subgraphs grows with
the graph (1 per 100 training triples, between 20 and 2,000).
"""

import json
import math
import os
import pickle
import time
from pathlib import Path

from lemb_bench import legacy
from lemb_bench.geonames import REPO_ROOT

NAME = "kg"  # HAML reads data/<NAME>.pkl in its working directory
DIMENSIONS, LAYERS, BASES = 64, 2, 4
EPOCHS, BATCH = 2, 4
SETTINGS = [
    "--kge", "TransE", "--emb_dim", str(DIMENSIONS), "--num_layers", str(LAYERS), "--num_bases", str(BASES),
    "--metatrain_bs", str(BATCH), "--metatrain_num_epoch", str(EPOCHS), "--metatrain_num_neg", "8",
    "--metatrain_lr", "0.01", "--rw_0", "10", "--rw_1", "10", "--rw_2", "5", "--num_sample_cand", "5",
    "--num_sample_for_estimate_size", "20", "--indtest_eval_bs", "16",
]


def convert(dataset: Path, data_dir: Path, seed: int) -> tuple[legacy.Triples, dict]:
    """Write data/<NAME>.pkl: training triples only in train_graph, held-out ones in ind_test_graph."""
    data_dir.mkdir(parents=True, exist_ok=True)
    data = legacy.Triples(dataset)
    train, valid, test = legacy.split(data.triples, len(data.names), len(data.relations), seed)
    rows = {name: [tuple(row) for row in part.tolist()] for name, part in
            (("train", train), ("valid", valid), ("test", test))}
    save = {"train_graph": {"train": rows["train"], "valid": [], "test": []},
            "ind_test_graph": {"train": rows["train"], "valid": rows["valid"], "test": rows["test"]}}
    with (data_dir / f"{NAME}.pkl").open("wb") as handle:
        pickle.dump(save, handle, protocol=4)  # HAML runs on Python 3.7
    return data, {"nodes": len(data.names), "relations": len(data.relations),
                  "split": {name: len(part) for name, part in rows.items()}}


def budget(train_triples: int) -> dict[str, int]:
    subgraphs = min(2000, max(20, train_triples // 100))
    steps = EPOCHS * math.ceil(subgraphs / BATCH)
    # HAML keeps a checkpoint only after a validation, so validate at least once.
    return {"num_train_subgraph": subgraphs, "num_valid_subgraph": min(100, max(5, subgraphs // 10)),
            "metatrain_check_per_step": max(1, steps // 5)}


def run(dataset: Path, output_dir: Path, seed: int, walk_options: dict | None = None) -> dict:
    """The `haml` algorithm of ./run-experiments: writes embeddings.txt, then manifest.json."""
    started = time.time()
    command = legacy.python("HAML")
    root = os.environ.get("HAML_ROOT", "").strip() or legacy.path_for(command, REPO_ROOT / "submodules" / "HAML")
    work = output_dir / "work"
    data, info = convert(dataset, work / "data", seed)
    sizes = budget(info["split"]["train"])
    arguments = [
        "--haml-root", root, "--work-dir", legacy.path_for(command, work), "--name", NAME,
        "--vectors", legacy.path_for(command, output_dir / "vectors.tsv"), "--",
        "--gpu", os.environ.get("HAML_GPU", "cpu"), "--seed", str(seed), *SETTINGS,
        *[part for key, value in sizes.items() for part in (f"--{key}", str(value))],
    ]
    legacy.run(command, legacy.SCRIPTS / "haml_train.py", arguments, output_dir / "train.log")

    vectors = legacy.read_vectors(output_dir / "vectors.tsv", skip_columns=2, header=True)
    written, missing = legacy.write_task_vectors(dataset, vectors, data.names, output_dir / "embeddings.txt")
    manifest = {
        "dataset": dataset.name, "method": "HAML",
        "parameters": {"seed": seed, **sizes, "settings": " ".join(SETTINGS)},
        **info, "embedded_entities": written, "task_entities_without_vector": missing,
        "seconds": round(time.time() - started, 1),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"  {written} vectors ({missing} task entities without one) in {manifest['seconds']}s", flush=True)
    return manifest
