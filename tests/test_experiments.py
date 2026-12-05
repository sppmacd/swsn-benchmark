"""Demo: running experiments (lemb_bench.experiments).

    ./run-experiments --datasets dummy --algorithms dummy
    ./run-experiments --datasets geonames_PL,dmg777k --algorithms rdf2vec,geordf2vec,random --seeds 15,16,17

Every dataset x algorithm x seed is trained, scored and summarised in
out/reports. The dummy dataset and algorithm check the whole chain in seconds.
"""

import json
import sys

import pytest

from lemb_bench import experiments


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "OUT", tmp_path / "out")
    monkeypatch.setattr(experiments, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(experiments, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(experiments, "CPUS", 1)
    return tmp_path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run-experiments", *args])
    experiments.main()


def test_dummy_pipeline_writes_reports(isolated, monkeypatch):
    run(monkeypatch, "--datasets", "dummy", "--algorithms", "dummy,geordf2vec,random", "--seeds", "1,2")
    out = isolated / "out"
    for algorithm in ("dummy", "geordf2vec", "random"):
        assert (out / "reports" / "dummy" / f"{algorithm}.md").exists()
        for seed in (1, 2):
            assert (out / "results" / "dummy" / algorithm / f"seed{seed}.json").exists()
    summary = (out / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "| dummy | region | accuracy |" in summary
    assert "±" in summary  # two seeds: mean and standard deviation

    # A rerun only scores the existing embeddings.
    before = (out / "embeddings" / "dummy" / "dummy" / "seed1" / "embeddings.txt").stat().st_mtime_ns
    run(monkeypatch, "--datasets", "dummy", "--algorithms", "dummy", "--seeds", "1")
    assert (out / "embeddings" / "dummy" / "dummy" / "seed1" / "embeddings.txt").stat().st_mtime_ns == before


def test_unprepared_dataset_is_reported(isolated, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--datasets", "geonames_PL", "--algorithms", "random")
    assert "lemb_bench.prepare_geonames" in capsys.readouterr().out


def test_benchmark_comes_from_the_manifest_not_the_name(isolated):
    """A DBpedia prepared under another name (e.g. --hops 1) must still be scored with GEval."""
    renamed = experiments.make_dummy(isolated / "processed" / "dbpedia_1hop")
    assert not experiments.uses_geval(renamed)  # our own tasks: lemb_bench.evaluate
    manifest = json.loads((renamed / "manifest.json").read_text(encoding="utf-8"))
    (renamed / "manifest.json").write_text(json.dumps({**manifest, "benchmark": "GEval"}), encoding="utf-8")
    assert experiments.uses_geval(renamed)
    # Manifests from before the "benchmark" field: recognised by GEval's gold standards.
    old = {**manifest, "sources": {"gold_standards": "submodules/Evaluation-Framework/evaluation_framework/*/data"}}
    (renamed / "manifest.json").write_text(json.dumps(old), encoding="utf-8")
    assert experiments.uses_geval(renamed)


def test_unknown_algorithm_is_rejected(isolated, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--algorithms", "word2vec")
