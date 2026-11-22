"""Demo: scoring embeddings on the tasks of a prepared dataset (lemb_bench.evaluate).

    uv run python -m lemb_bench.evaluate data/processed/geonames_PL -e out/embeddings/geonames_PL/rdf2vec/embeddings.txt
    uv run python -m lemb_bench.evaluate data/processed/geonames_PL --random 200     # random baseline

The tests use synthetic vectors that encode the labels, so the scores must be
high, and random vectors, which must score clearly lower.
"""

import numpy as np

from helpers import EX, write_dataset
from lemb_bench.evaluate import evaluate, random_embeddings, read_embeddings
from lemb_bench.unified import task_entities

CLASSES = ("a", "b", "c")


def synthetic_dataset(root):
    entities = [f"{EX}e{i}" for i in range(90)]
    splits = ["train"] * 60 + ["valid"] * 15 + ["test"] * 15
    classes = [CLASSES[i % 3] for i in range(90)]
    values = [float(i % 7) for i in range(90)]
    tasks = [
        ("kind", "classification", list(zip(entities, classes, splits))),
        ("size", "regression", list(zip(entities, values, splits))),
        ("groups", "clustering", [(e, c, "") for e, c in zip(entities, classes)]),
        ("kind_cv", "classification", [(e, c, "") for e, c in zip(entities, classes)]),
    ]
    return write_dataset(root, [], tasks), entities, classes, values


def write_vectors(path, entities, classes, values, skip=()):
    rng = np.random.default_rng(0)
    with path.open("w", encoding="utf-8") as handle:
        for entity, cls, value in zip(entities, classes, values):
            if entity in skip:
                continue
            vector = np.concatenate([np.eye(3)[CLASSES.index(cls)] * 5, [value], rng.normal(scale=0.1, size=4)])
            handle.write(entity + " " + " ".join(f"{x:.5f}" for x in vector) + "\n")


def test_informative_vectors_score_high_and_missing_ones_are_reported(tmp_path):
    root, entities, classes, values = synthetic_dataset(tmp_path / "synthetic")
    write_vectors(tmp_path / "vectors.txt", entities, classes, values, skip={entities[0]})
    results = evaluate(root, *read_embeddings(tmp_path / "vectors.txt"), tasks=None, seed=0)

    assert results["kind"]["test"]["accuracy"] == 1.0 and results["kind"]["protocol"] == "train/valid/test"
    assert results["size"]["test"]["r2"] > 0.99
    assert results["groups"]["ari"] == 1.0
    assert results["kind_cv"]["protocol"] == "10-fold CV" and results["kind_cv"]["accuracy"] == 1.0
    assert all(result["missing"] == 1 for result in results.values())


def test_random_vectors_are_a_baseline(tmp_path):
    root, *_ = synthetic_dataset(tmp_path / "synthetic")
    results = evaluate(root, *random_embeddings(task_entities(root), 16, seed=0), tasks=["kind"], seed=0)
    assert results["kind"]["test"]["accuracy"] < 0.8
