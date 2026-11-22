import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    normalized_mutual_info_score,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lemb_bench.unified import read_manifest, read_task, task_entities

C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
ALPHA_VALUES = (0.1, 1.0, 10.0, 100.0, 1000.0)
FOLDS = 10


def read_embeddings(path: Path) -> tuple[dict[str, int], np.ndarray]:
    names, rows = [], []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) > 1:
                names.append(parts[0])
                rows.append(np.asarray(parts[1:], dtype=np.float64))
    return {name: row for row, name in enumerate(names)}, np.vstack(rows)


def random_embeddings(entities: set[str], dimensions: int, seed: int) -> tuple[dict[str, int], np.ndarray]:
    names = sorted(entities)
    return {name: row for row, name in enumerate(names)}, np.random.default_rng(seed).normal(size=(len(names), dimensions))


def classifier(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))


def regressor(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def classification_scores(truth, predicted) -> dict:
    return {
        "accuracy": round(accuracy_score(truth, predicted), 4),
        "macro_f1": round(f1_score(truth, predicted, average="macro"), 4),
        "mcc": round(matthews_corrcoef(truth, predicted), 4),
    }


def regression_scores(truth, predicted) -> dict:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(truth, predicted))), 4),
        "mae": round(mean_absolute_error(truth, predicted), 4),
        "r2": round(r2_score(truth, predicted), 4),
    }


def evaluate_split(kind: str, x: np.ndarray, y: np.ndarray, split: np.ndarray) -> dict:
    train, valid, test = (split == "train"), (split == "valid"), (split == "test")
    if kind == "classification":
        choices = {c: f1_score(y[valid], classifier(c).fit(x[train], y[train]).predict(x[valid]), average="macro")
                   for c in C_VALUES}
        best = max(choices, key=choices.get)
        model = classifier(best).fit(x[train], y[train])
        return {"protocol": "train/valid/test", "C": best,
                "valid": classification_scores(y[valid], model.predict(x[valid])),
                "test": classification_scores(y[test], model.predict(x[test]))}
    y = y.astype(float)
    choices = {a: mean_squared_error(y[valid], regressor(a).fit(x[train], y[train]).predict(x[valid]))
               for a in ALPHA_VALUES}
    best = min(choices, key=choices.get)
    model = regressor(best).fit(x[train], y[train])
    return {"protocol": "train/valid/test", "alpha": best,
            "valid": regression_scores(y[valid], model.predict(x[valid])),
            "test": regression_scores(y[test], model.predict(x[test]))}


def evaluate_cv(kind: str, x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    if kind == "clustering":
        labels = KMeans(n_clusters=len(set(y)), n_init=10, random_state=seed).fit_predict(x)
        return {"protocol": "k-means", "ari": round(adjusted_rand_score(y, labels), 4),
                "nmi": round(normalized_mutual_info_score(y, labels), 4)}
    if kind == "classification":
        smallest = pd.Series(y).value_counts().min()
        folds = StratifiedKFold(min(FOLDS, smallest), shuffle=True, random_state=seed)
        predicted = cross_val_predict(classifier(1.0), x, y, cv=folds)
        return {"protocol": f"{folds.n_splits}-fold CV", **classification_scores(y, predicted)}
    y = y.astype(float)
    predicted = cross_val_predict(regressor(1.0), x, y, cv=KFold(FOLDS, shuffle=True, random_state=seed))
    return {"protocol": f"{FOLDS}-fold CV", **regression_scores(y, predicted)}


def evaluate(dataset: Path, index: dict[str, int], vectors: np.ndarray, tasks: list[str] | None, seed: int) -> dict:
    manifest = read_manifest(dataset)
    results = {}
    for name, info in manifest["tasks"].items():
        if tasks and name not in tasks:
            continue
        frame = read_task(dataset, name)
        covered = frame[frame["entity"].isin(index)]
        result = {"type": info["type"], "entities": int(frame["entity"].nunique()),
                  "missing": int(frame["entity"].nunique() - covered["entity"].nunique())}
        x = vectors[[index[entity] for entity in covered["entity"]]]
        y = covered["label"].to_numpy()
        if len(covered) < 10 or (info["type"] != "regression" and len(set(y)) < 2):
            result["skipped"] = "too few entities with a vector"
        elif (covered["split"] != "").all() and info["type"] != "clustering":
            result.update(evaluate_split(info["type"], x, y, covered["split"].to_numpy()))
        else:
            result.update(evaluate_cv(info["type"], x, y, seed))
        results[name] = result
    return results


def table(results: dict) -> str:
    lines = ["| Task | Type | Missing | Protocol | Scores |", "| --- | --- | ---: | --- | --- |"]
    for name, result in results.items():
        scores = result.get("test", {k: v for k, v in result.items()
                                     if k in ("accuracy", "macro_f1", "mcc", "rmse", "mae", "r2", "ari", "nmi")})
        shown = ", ".join(f"{k} {v}" for k, v in scores.items()) or result.get("skipped", "")
        lines.append(f"| {name} | {result['type']} | {result['missing']}/{result['entities']} | "
                     f"{result.get('protocol', '-')} | {shown} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="prepared dataset, e.g. data/processed/geonames_PL")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-e", "--embeddings", type=Path, help="embeddings in GEval TXT format")
    source.add_argument("--random", type=int, metavar="DIMENSIONS", help="random-vector baseline")
    parser.add_argument("--tasks", nargs="+", help="only these tasks (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, help="write the results as JSON")
    args = parser.parse_args()

    if args.embeddings:
        index, vectors = read_embeddings(args.embeddings)
    else:
        index, vectors = random_embeddings(task_entities(args.dataset), args.random, args.seed)
    results = evaluate(args.dataset, index, vectors, args.tasks, args.seed)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dataset": args.dataset.name, "embeddings": str(args.embeddings or f"random:{args.random}"),
                   "results": results}
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(table(results), file=sys.stdout)


if __name__ == "__main__":
    main()
