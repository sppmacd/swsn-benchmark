"""Demo: GEval, the DBpedia evaluation framework (lemb_bench.run_geval).

    uv run python -m lemb_bench.run_geval -e out/embeddings/dbpedia/rdf2vec/embeddings.txt -o out/geval/rdf2vec

GEval (our fork in submodules/Evaluation-Framework runs on Python 3.12) reads
"<DBpedia IRI> v1 v2 ..." lines and scores them on its gold standards with
cross-validation. Here the vectors of the Cities entities encode their
class, so every classifier must reach accuracy 1.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lemb_bench.run_geval import GEVAL_DIR, run

CITIES = GEVAL_DIR / "evaluation_framework" / "Classification" / "data" / "Cities.tsv"


@pytest.mark.skipif(not CITIES.exists(), reason="submodules/Evaluation-Framework is not checked out")
def test_geval_classification_on_cities(tmp_path, monkeypatch):
    cities = pd.read_csv(CITIES, sep="\t", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rng = np.random.default_rng(0)
    classes = {"high": 0, "medium": 1, "low": 2}
    with (tmp_path / "vectors.txt").open("w", encoding="utf-8") as handle:
        for entity, label in zip(cities["DBpedia_URI15"], cities["label"]):
            vector = np.concatenate([np.eye(3)[classes[label]] * 3, rng.normal(scale=0.1, size=5)])
            handle.write(entity + " " + " ".join(f"{x:.4f}" for x in vector) + "\n")

    monkeypatch.chdir(tmp_path)  # relative paths, as on the command line
    results = run(Path("vectors.txt"), Path("runs") / "cities", ["Classification"])

    assert (tmp_path / "runs" / "comparison.csv").exists()  # GEval's cross-run comparison, next to the runs
    scores = pd.read_csv(results / "classification_Cities_results.csv")
    assert set(scores["model_name"]) >= {"NB", "KNN", "SVM"}
    assert scores["coverage"].min() == 1.0
    # GEval tries several settings per model (e.g. SVM's C); the best of each must be near-perfect.
    assert scores.groupby("model_name")["accuracy"].max().min() > 0.95
