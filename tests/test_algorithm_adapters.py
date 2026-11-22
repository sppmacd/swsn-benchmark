"""Demo: the SE-KGE and HAML input adapters (scripts/algorithms).

    uv run python scripts/algorithms/adapt_kgbench_to_se_kge.py --dataset dmg777k --output-dir out/algorithms/se-kge/dmg777k-adapter
    uv run python scripts/algorithms/adapt_kgbench_to_haml.py --dataset dmg777k --output-dir out/algorithms/haml/dmg777k

Training SE-KGE (Python 2.7) and HAML (Python 3.7, DGL) needs their own
environments; see docs/algorithms/se-kge.md and docs/algorithms/haml.md and
scripts/algorithms/run_*.sh. The adapters run in the main environment and are
shown here on kgbench's built-in `micro` dataset.
"""

import json
import pickle
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = REPO_ROOT / "scripts" / "algorithms"


def run(script: str, output_dir: Path) -> None:
    subprocess.run([sys.executable, str(ADAPTERS / script), "--dataset", "micro", "--output-dir", str(output_dir)],
                   check=True, cwd=REPO_ROOT, capture_output=True)


def test_se_kge_adapter_writes_a_loadable_graph(tmp_path):
    run("adapt_kgbench_to_se_kge.py", tmp_path / "se-kge")
    manifest = json.loads((tmp_path / "se-kge" / "manifest.json").read_text())
    assert manifest["entities"] == 5 and manifest["unique_triples"] == 6
    with (tmp_path / "se-kge" / "graph_data.pkl").open("rb") as handle:
        relations, adjacency, node_maps, inverse = pickle.load(handle)
    assert sum(len(nodes) for nodes in node_maps.values()) == 5
    assert all(inverse[inverse[relation]] == relation for relation in inverse)


def test_haml_adapter_writes_leakage_free_splits(tmp_path):
    run("adapt_kgbench_to_haml.py", tmp_path / "haml" / "micro")
    with (tmp_path / "haml" / "micro.pkl").open("rb") as handle:
        data = pickle.load(handle)
    held_out = set(map(tuple, data["ind_test_graph"]["valid"] + data["ind_test_graph"]["test"]))
    assert not held_out & set(map(tuple, data["train_graph"]["train"]))
    assert (tmp_path / "haml" / "micro" / "train.txt").read_text(encoding="utf-8").strip()
