"""Shared code for the algorithms that run in their own Python (SE-KGE, HAML).

SE-KGE needs Python 2.7 and HAML Python 3.7 with DGL, so ./run-experiments
converts the dataset here and starts their training as a separate process.
Tell it where those environments are with environment variables:

    SE_KGE_PYTHON   command that starts SE-KGE's Python, e.g. "conda run --no-capture-output -n se-kge python"
    SE_KGE_ROOT     the SE-KGE checkout (github.com/gengchenmai/se-kge) as that Python sees it
    HAML_PYTHON     command that starts HAML's Python, e.g. "conda run --no-capture-output -n haml python"
    HAML_ROOT       the HAML checkout as that Python sees it (default: submodules/HAML)

On Windows with the environments in WSL, start them through wsl, e.g.
SE_KGE_PYTHON="wsl -d Ubuntu -- /home/<user>/miniconda3/envs/se-kge/bin/python";
paths of this machine are then passed as /mnt/<drive>/...
"""

import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from lemb_bench.geonames import REPO_ROOT
from lemb_bench.unified import task_entities

SCRIPTS = REPO_ROOT / "scripts" / "algorithms"
IRI = r"^(?:https?|urn|ftp|file|mailto):"
ENVIRONMENTS = {"SE_KGE": ("se-kge", "docs/algorithms/se-kge.md"), "HAML": ("haml", "docs/algorithms/haml.md")}
HEARTBEAT = 60  # seconds between progress lines of a running training


class NotConfigured(RuntimeError):
    """An environment variable needed to start an algorithm's Python is missing."""


def setting(name: str, prefix: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        env, doc = ENVIRONMENTS[prefix]
        raise NotConfigured(
            f"{name} is not set; see {doc} for the {env} environment and lemb_bench/legacy.py, e.g.\n"
            f'  export {prefix}_PYTHON="conda run --no-capture-output -n {env} python"\n'
            f'  export {prefix}_PYTHON="wsl -d Ubuntu -- /home/<user>/miniconda3/envs/{env}/bin/python"'
            "   # Windows, environment in WSL")
    return value


def python(prefix: str) -> list[str]:
    """The command that starts the Python of an environment ('SE_KGE' or 'HAML')."""
    return shlex.split(setting(f"{prefix}_PYTHON", prefix))


def path_for(command: list[str], path: Path) -> str:
    """A path of this machine as the environment's Python sees it."""
    path = Path(path).resolve()
    if Path(command[0]).name.lower() in ("wsl", "wsl.exe") and path.drive:
        return "/mnt/" + path.drive[0].lower() + path.as_posix()[len(path.drive):]
    return str(path)


def run(command: list[str], script: Path, arguments: list[str], log: Path) -> None:
    """Run a script in the environment; its output goes to `log`, a progress line to the console."""
    full = [*command, path_for(command, script), *arguments]
    print("  $ " + " ".join(shlex.quote(part) for part in full), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(full, stdout=handle, stderr=subprocess.STDOUT)
        while True:
            try:
                process.wait(timeout=HEARTBEAT)
                break
            except subprocess.TimeoutExpired:
                print(f"  ... {last_line(log)}", flush=True)
    if process.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(f"{script.name} exited with {process.returncode}; end of {log}:\n" + "\n".join(tail))


def last_line(log: Path) -> str:
    lines = [line.strip() for line in log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
             .splitlines() if line.strip()]
    return lines[-1][:160] if lines else "(no output yet)"


class Triples:
    """A prepared dataset's triples with integer node and relation ids.

    Nodes are numbered by first appearance in (subject, object) order, relations
    likewise; duplicate triples are dropped. `literal` marks nodes that are not IRIs.
    """

    def __init__(self, dataset: Path):
        frame = pd.read_csv(dataset / "triples.csv", dtype=str, keep_default_na=False).drop_duplicates()
        ends = np.empty(2 * len(frame), dtype=object)
        ends[0::2], ends[1::2] = frame["subject"].to_numpy(), frame["object"].to_numpy()
        codes, nodes = pd.factorize(ends)
        relation_codes, relations = pd.factorize(frame["predicate"].to_numpy())
        self.names = list(nodes)
        self.relations = list(relations)
        self.triples = np.column_stack([codes[0::2], relation_codes, codes[1::2]]).astype(np.int64)
        self.literal = ~pd.Series(self.names).str.match(IRI).to_numpy()


def split(triples: np.ndarray, num_nodes: int, num_relations: int, seed: int, fraction: float = 0.01,
          cap: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold out `fraction` (at most `cap`) of the triples for validation and as much for testing.

    The first triple of every node and relation in a seeded shuffle stays in
    training, so every node and relation is trained (HAML requires it).
    """
    order = np.random.default_rng(seed).permutation(len(triples))
    shuffled = triples[order]
    keep = np.zeros(len(shuffled), dtype=bool)
    for column, size in ((0, num_nodes), (2, num_nodes), (1, num_relations)):
        _, first = np.unique(shuffled[:, column], return_index=True)
        keep[first] = True
    rest = np.flatnonzero(~keep)
    held = min(cap, max(1, int(len(triples) * fraction)), len(rest) // 2)
    valid, test = rest[:held], rest[held:2 * held]
    train = np.setdiff1d(np.arange(len(shuffled)), np.concatenate([valid, test]))
    return shuffled[train], shuffled[valid], shuffled[test]


def write_task_vectors(dataset: Path, vectors: dict[int, list[str]], names: list[str], path: Path) -> tuple[int, int]:
    """Write the vectors of the task entities in GEval's TXT format; return (written, missing)."""
    wanted = task_entities(dataset)
    index = {name: node for node, name in enumerate(names)}
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for name in sorted(wanted):
            node = index.get(name)
            if node is not None and node in vectors:
                handle.write(name + " " + " ".join(vectors[node]) + "\n")
                written += 1
    return written, len(wanted) - written


def read_vectors(path: Path, skip_columns: int = 1, header: bool = False) -> dict[int, list[str]]:
    """Read '<node id> [other columns] v1 v2 ...' tab-separated lines written by the training scripts."""
    vectors = {}
    with path.open(encoding="utf-8") as handle:
        if header:
            next(handle)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            vectors[int(parts[0])] = parts[skip_columns:]
    return vectors
