import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from lemb_bench.geonames import REPO_ROOT, sha256_of

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
GEOMETRY_PREDICATE = "http://www.opengis.net/ont/geosparql#asWKT"
TASK_TYPES = ("classification", "regression", "clustering")
SPLITS = ("train", "valid", "test")
# Longer literals (base64 images, long descriptions) only bloat the graph; a hash
# keeps their identity, which is all a walk-based method can use. WKT is exempt.
LARGE_LITERAL = 1000


def point_wkt(longitude, latitude) -> str:
    return f"POINT ({longitude} {latitude})"


def compact_literal(value: str) -> str:
    if len(value) <= LARGE_LITERAL:
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"large-literal:sha256={digest}:length={len(value)}"


class DatasetWriter:

    def __init__(self, root: Path, name: str):
        self.root = root
        self.name = name
        self.predicates = Counter()
        self.geometries = 0
        self.tasks: dict[str, dict] = {}
        (root / "tasks").mkdir(parents=True, exist_ok=True)
        for stale in (root / "tasks").glob("*.csv"):
            stale.unlink()
        self._triples_file = (root / "triples.csv").open("w", newline="", encoding="utf-8")
        self._triples = csv.writer(self._triples_file, lineterminator="\n")
        self._triples.writerow(["subject", "predicate", "object"])
        self._geometries_file = (root / "geometries.csv").open("w", newline="", encoding="utf-8")
        self._geometries = csv.writer(self._geometries_file, lineterminator="\n")
        self._geometries.writerow(["entity", "wkt"])

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._triples_file.close()
        self._geometries_file.close()

    def triple(self, subject: str, predicate: str, obj: str) -> None:
        self._triples.writerow([subject, predicate, obj])
        self.predicates[predicate] += 1

    def geometry(self, entity: str, wkt: str) -> None:
        self._geometries.writerow([entity, wkt])
        self.geometries += 1

    def task(self, name: str, kind: str, rows, description: str) -> None:
        if kind not in TASK_TYPES:
            raise ValueError(f"unknown task type {kind!r}")
        frame = pd.DataFrame(list(rows), columns=["entity", "label", "split"])
        frame.to_csv(self.root / "tasks" / f"{name}.csv", index=False, lineterminator="\n")
        splits = frame["split"].fillna("").replace("", "cross-validation").value_counts()
        self.tasks[name] = {
            "type": kind,
            "description": description,
            "entities": int(frame["entity"].nunique()),
            "rows": len(frame),
            "splits": {split: int(count) for split, count in sorted(splits.items())},
            "labels": int(frame["label"].nunique()) if kind != "regression" else None,
        }

    def write_manifest(self, sources: dict, decisions: list[str], **extra) -> dict:
        self.__exit__()
        manifest = {
            "dataset": self.name,
            "sources": sources,
            "decisions": decisions,
            **extra,
            "triples": sum(self.predicates.values()),
            "relation_types": len(self.predicates),
            "triples_by_predicate": dict(self.predicates.most_common()),
            "geometries": self.geometries,
            "tasks": self.tasks,
            "files": {
                str(path.relative_to(self.root).as_posix()): sha256_of(path)
                for path in [self.root / "triples.csv", self.root / "geometries.csv",
                             *sorted((self.root / "tasks").glob("*.csv"))]
            },
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
        return manifest


def read_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def read_task(root: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(root / "tasks" / f"{name}.csv", dtype={"entity": str, "split": str},
                        keep_default_na=False)
    return frame


def task_entities(root: Path) -> set[str]:
    entities = set()
    for name in read_manifest(root)["tasks"]:
        entities.update(read_task(root, name)["entity"])
    return entities
