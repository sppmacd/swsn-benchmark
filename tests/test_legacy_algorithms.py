"""Demo: SE-KGE and HAML in ./run-experiments (lemb_bench.se_kge, lemb_bench.haml).

    export SE_KGE_PYTHON="conda run --no-capture-output -n se-kge python" SE_KGE_ROOT=~/se-kge
    export HAML_PYTHON="conda run --no-capture-output -n haml python"
    ./run-experiments --datasets dummy --algorithms se-kge,haml

Both train in their own Python environment (lemb_bench/legacy.py explains the
variables). The conversion tests run anywhere; the training tests only where
those variables are set.
"""

import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lemb_bench import haml, legacy, se_kge
from lemb_bench.experiments import make_dummy


@pytest.fixture
def dummy(tmp_path) -> Path:
    return make_dummy(tmp_path / "dummy")


def load(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def test_split_keeps_every_node_and_relation_in_training():
    rng = np.random.default_rng(0)
    triples = np.column_stack([rng.integers(0, 50, 1000), rng.integers(0, 5, 1000), rng.integers(0, 50, 1000)])
    train, valid, test = legacy.split(triples, 50, 5, seed=1, fraction=0.05)
    assert len(valid) == len(test) == 50 and len(train) == 900
    assert set(train[:, [0, 2]].ravel()) == set(triples[:, [0, 2]].ravel())
    assert set(train[:, 1]) == set(range(5))


def test_se_kge_input_has_the_dbgeo_format(dummy, tmp_path):
    data, info = se_kge.convert(dummy, tmp_path / "input", seed=0)
    relations, adjacency, node_maps, inverses = load(tmp_path / "input" / "graph_data.pkl")
    assert set(node_maps) == {"Entity", "Literal"} and info["relation_templates"] == len(adjacency)
    assert all(isinstance(r, str) and isinstance(inverses[int(r)], int) for _, r, _ in adjacency)

    held_out = {(s, r, o) for name in ("val", "test")
                for (_, (s, (_, r, _), o)), _, _ in load(tmp_path / "input" / f"{name}_edges.pkl")}
    trained = {(s, r, o) for (_, r, _), heads in adjacency.items() if int(r) % 2 == 0
               for s, tails in heads.items() for o in tails}
    assert held_out and not held_out & trained  # held-out triples are not in the graph

    answers = defaultdict(set)
    for s, r, o in data.triples.tolist():
        answers[(o, str(2 * r))].add(s)
    queries = load(tmp_path / "input" / "val_edges.pkl")
    assert sorted(len(negatives) > 1 for _, negatives, _ in queries).count(True) == len(queries) // 2
    for (_, (target, (mode, relation, _), anchor)), negatives, _ in queries:
        assert set(negatives) <= set(node_maps[mode]) and not set(negatives) & answers[(anchor, relation)]

    id2geo = load(tmp_path / "input" / "id2geo.pkl")
    geometries = pd.read_csv(dummy / "geometries.csv")
    town, wkt = geometries.iloc[0]
    lon, lat = (float(v) for v in wkt[len("POINT ("):-1].split())
    assert id2geo[data.names.index(town)] == pytest.approx([lon, lat])


def test_haml_input_keeps_held_out_triples_out_of_training(dummy, tmp_path):
    data, info = haml.convert(dummy, tmp_path / "data", seed=0)
    saved = load(tmp_path / "data" / f"{haml.NAME}.pkl")
    train = set(saved["train_graph"]["train"])
    held_out = set(saved["ind_test_graph"]["valid"]) | set(saved["ind_test_graph"]["test"])
    assert saved["train_graph"]["valid"] == saved["train_graph"]["test"] == []
    assert held_out and not held_out & train
    # HAML needs contiguous ids that all occur in training.
    assert {e for s, _, o in train for e in (s, o)} == set(range(len(data.names)))
    assert {r for _, r, _ in train} == set(range(len(data.relations)))


def test_a_missing_environment_is_explained(dummy, tmp_path, monkeypatch):
    monkeypatch.delenv("SE_KGE_PYTHON", raising=False)
    with pytest.raises(legacy.NotConfigured, match="SE_KGE_PYTHON"):
        se_kge.run(dummy, tmp_path / "run", seed=0)
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_training_output_goes_to_a_log_and_failures_show_its_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(legacy, "HEARTBEAT", 0.2)
    script = tmp_path / "train.py"
    script.write_text("import sys, time\nprint('epoch 1')\nsys.stdout.flush()\ntime.sleep(1)\n"
                      "print('loss 0.5')\nsys.exit(int(sys.argv[1]))\n")
    legacy.run([sys.executable], script, ["0"], tmp_path / "ok.log")
    assert "loss 0.5" in (tmp_path / "ok.log").read_text() and "... epoch 1" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="(?s)exited with 3.*loss 0.5"):
        legacy.run([sys.executable], script, ["3"], tmp_path / "failed.log")


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
def test_windows_paths_are_passed_to_wsl_as_mnt_paths():
    assert legacy.path_for(["wsl", "-d", "Ubuntu", "--", "python"], Path("C:/Users/x/run")) == "/mnt/c/Users/x/run"
    assert legacy.path_for(["python"], Path("C:/Users/x/run")) == str(Path("C:/Users/x/run"))


@pytest.mark.skipif(not (os.environ.get("SE_KGE_PYTHON") and os.environ.get("SE_KGE_ROOT")),
                    reason="SE_KGE_PYTHON and SE_KGE_ROOT are not set")
def test_se_kge_trains_and_writes_vectors(dummy, tmp_path):
    manifest = se_kge.run(dummy, tmp_path / "run", seed=0)
    lines = (tmp_path / "run" / "embeddings.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 120 and manifest["task_entities_without_vector"] == 0
    assert all(len(line.split()) == 1 + 128 for line in lines)  # 64 learned + 64 location dimensions


@pytest.mark.skipif(not os.environ.get("HAML_PYTHON"), reason="HAML_PYTHON is not set")
def test_haml_trains_and_writes_vectors(dummy, tmp_path):
    manifest = haml.run(dummy, tmp_path / "run", seed=0)
    lines = (tmp_path / "run" / "embeddings.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 120 and manifest["task_entities_without_vector"] == 0
    assert all(len(line.split()) == 1 + haml.DIMENSIONS for line in lines)
