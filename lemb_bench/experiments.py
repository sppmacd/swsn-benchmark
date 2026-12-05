"""Run every combination of datasets and algorithms, score it and write reports.

    ./run-experiments                                         # all datasets x all algorithms
    ./run-experiments --datasets dummy --algorithms dummy     # a few seconds: checks the pipeline
    ./run-experiments --datasets geonames_PL,dmg777k --algorithms rdf2vec,geordf2vec --seeds 15,16,17

For each dataset, algorithm and seed it writes
    out/embeddings/<dataset>/<algorithm>/seed<seed>/embeddings.txt   (kept: reruns only score it)
    out/results/<dataset>/<algorithm>/seed<seed>.json                (lemb_bench.evaluate)
    out/geval/<dataset>/<algorithm>/seed<seed>/                      (GEval, for dbpedia)
and then the reports
    out/reports/<dataset>/<algorithm>.md   scores of every seed
    out/reports/summary.md                 mean +- std over seeds, algorithms side by side

Datasets must be prepared first (lemb_bench.prepare_*); `dummy` is generated
here. Walks are undirected, acyclic and avoid high-degree nodes; --paper-walks
switches back to the walks of the GeoRDF2Vec paper.
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from lemb_bench import evaluate as harness
from lemb_bench import haml, se_kge
from lemb_bench.geonames import REPO_ROOT
from lemb_bench.rdf2vec import train
from lemb_bench.unified import (
    GEOMETRY_PREDICATE,
    PROCESSED_DIR,
    DatasetWriter,
    point_wkt,
    read_manifest,
    task_entities,
)

OUT = REPO_ROOT / "out"
DATASETS = ("geonames_PL", "dmg777k", "dbpedia")  # what runs by default; `dummy` only on request
PREPARE = {
    "geonames_PL": "uv run python -m lemb_bench.prepare_geonames",
    "dmg777k": "uv run python -m lemb_bench.prepare_kgbench --dataset dmg777k",
    "dbpedia": "bash scripts/dbpedia_download.sh data/dbpedia && uv run python -m lemb_bench.prepare_dbpedia",
}
# Word2Vec threads. More is slower here: threads keep updating the same frequent
# vectors (every other walk token is one of a few predicates); in Docker on our
# 16-thread laptop 4 workers trained 3x faster than 15 (scripts/bench_word2vec.py).
CPUS = min(4, max(1, (os.cpu_count() or 2) - 1))
IMPROVED_WALKS = {"undirected": True, "acyclic": True, "degree_alpha": 1.0}
PAPER_WALKS = {"undirected": False, "acyclic": False, "degree_alpha": 0.0}
RANDOM_DIMENSIONS = 200

# --- algorithms: each writes <output_dir>/embeddings.txt (GEval TXT format) ---


def rdf2vec(geo: bool, **overrides):
    def run(dataset: Path, output_dir: Path, seed: int, walk_options: dict) -> None:
        # Paper settings: 100 walks of depth 8, 200 dimensions, CBOW, 10 epochs.
        params = dict(weighting="min_max_normalization", walks=100, depth=8, dimensions=200, epochs=10, window=5,
                      skip_gram=False, cpus=CPUS, export_all=False)
        params.update(overrides)
        manifest = train(dataset, output_dir, geo=geo, seed=seed, **params, **walk_options)
        print(f"  {manifest['walks']} walks, {manifest['embedded_entities']} vectors in {manifest['seconds']}s",
              flush=True)
    return run


def random_vectors(dataset: Path, output_dir: Path, seed: int, walk_options: dict) -> None:
    """Baseline: a random normal vector per task entity."""
    index, vectors = harness.random_embeddings(task_entities(dataset), RANDOM_DIMENSIONS, seed)
    write_embeddings(output_dir / "embeddings.txt", index, vectors)
    manifest = {"dataset": dataset.name, "method": "random", "parameters": {"dimensions": RANDOM_DIMENSIONS,
                                                                            "seed": seed}}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


ALGORITHMS = {
    "rdf2vec": rdf2vec(geo=False),
    "geordf2vec": rdf2vec(geo=True),
    # Trained in their own Python environments; see lemb_bench/legacy.py for the setup.
    "se-kge": se_kge.run,
    "haml": haml.run,
    "random": random_vectors,
    # A tiny RDF2Vec, only to check the pipeline quickly; not a result.
    "dummy": rdf2vec(geo=False, walks=10, depth=4, dimensions=16, epochs=2),
}
DEFAULT_ALGORITHMS = ("rdf2vec", "geordf2vec", "se-kge", "haml", "random")


def write_embeddings(path: Path, index: dict[str, int], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for name, row in index.items():
            handle.write(name + " " + " ".join(f"{value:.6f}" for value in vectors[row]) + "\n")


# --- the dummy dataset ---


def make_dummy(root: Path) -> Path:
    """120 towns in 3 regions with coordinates; tasks: the region and the latitude of a town."""
    rng = np.random.default_rng(0)
    ex = "http://example.org/dummy/"
    centres = {"north": (18.0, 54.0), "south": (20.0, 50.0), "west": (15.0, 52.0)}
    triples, regions, latitudes = [], [], []
    for region, (lon, lat) in centres.items():
        triples.append((ex + region, ex + "partOf", ex + "Country"))
        towns = [f"{ex}{region}_{i}" for i in range(40)]
        for i, town in enumerate(towns):
            x, y = round(lon + rng.normal(0, 0.5), 4), round(lat + rng.normal(0, 0.5), 4)
            triples += [(town, ex + "locatedIn", ex + region), (town, ex + "type", ex + "Town"),
                        (town, GEOMETRY_PREDICATE, point_wkt(x, y)),
                        (town, ex + "near", towns[rng.integers(len(towns))])]
            split = "train" if i % 10 < 6 else "valid" if i % 10 < 8 else "test"
            regions.append((town, region, split))
            latitudes.append((town, y, split))
    with DatasetWriter(root, root.name) as writer:
        for triple in triples:
            writer.triple(*triple)
            if triple[1] == GEOMETRY_PREDICATE:
                writer.geometry(triple[0], triple[2])
        writer.task("region", "classification", regions, "region of a town")
        writer.task("latitude", "regression", latitudes, "latitude of a town")
        writer.write_manifest(sources={"synthetic": "lemb_bench.experiments.make_dummy"},
                              decisions=["synthetic dataset for testing the pipeline"])
    return root


def dataset_dir(name: str) -> Path:
    root = PROCESSED_DIR / name
    if name == "dummy" and not (root / "manifest.json").exists():
        make_dummy(root)
    if not (root / "manifest.json").exists():
        hint = PREPARE.get(name, "the matching lemb_bench.prepare_* module")
        raise FileNotFoundError(f"{root} is not prepared; run: {hint}")
    return root


# --- scoring and reports ---


def uses_geval(dataset: Path) -> bool:
    """Whether a prepared dataset is scored by GEval (DBpedia) rather than lemb_bench.evaluate.

    Decided by its manifest, not by the directory name, so e.g. a DBpedia
    prepared with --hops 1 into data/processed/dbpedia_1hop still goes to GEval.
    Manifests written before the "benchmark" field are recognised by their GEval gold standards.
    """
    manifest = read_manifest(dataset)
    if "benchmark" in manifest:
        return manifest["benchmark"] == "GEval"
    return "gold_standards" in manifest.get("sources", {})


def score(name: str, dataset: Path, embeddings: Path, seed: int) -> Path:
    algorithm = embeddings.parent.parent.name
    if uses_geval(dataset):
        from lemb_bench.run_geval import PAPER_TASKS, run
        return run(embeddings, OUT / "geval" / name / algorithm / f"seed{seed}", list(PAPER_TASKS))
    index, vectors = harness.read_embeddings(embeddings)
    results = harness.evaluate(dataset, index, vectors, None, seed)
    path = OUT / "results" / name / algorithm / f"seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": name, "algorithm": algorithm, "seed": seed, "embeddings": str(embeddings),
               "results": results}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(harness.table(results), flush=True)
    return path


# GEval results: the main metric of each task type and whether higher is better.
GEVAL_METRICS = {"classification": ("accuracy", True), "regression": ("root_mean_squared_error", False),
                 "clustering": ("adjusted_rand_index", True)}
OUR_METRICS = ("accuracy", "macro_f1", "mcc", "rmse", "mae", "r2", "ari", "nmi")


def score_rows(name: str, algorithm: str, seed: int) -> list[dict]:
    """One row per (task, metric) of one run: the test scores of lemb_bench.evaluate, or GEval's best model."""
    rows = []
    if not (PROCESSED_DIR / name / "manifest.json").exists():  # not prepared: skipped above
        return rows
    if uses_geval(PROCESSED_DIR / name):
        for path in sorted((OUT / "geval" / name / algorithm / f"seed{seed}").glob("*_results.csv")):
            kind, task = path.name.removesuffix("_results.csv").split("_", 1)
            metric, higher = GEVAL_METRICS.get(kind.lower(), (None, True))
            frame = pd.read_csv(path)
            if metric in frame:
                best = frame[metric].max() if higher else frame[metric].min()
                rows.append({"task": f"{kind}_{task}", "metric": f"{metric} (best model)", "value": float(best)})
        return rows
    path = OUT / "results" / name / algorithm / f"seed{seed}.json"
    if not path.exists():
        return rows
    for task, result in json.loads(path.read_text(encoding="utf-8"))["results"].items():
        scores = result.get("test", result)
        rows += [{"task": task, "metric": metric, "value": float(scores[metric])}
                 for metric in OUR_METRICS if metric in scores]
    return rows


def markdown(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + " --- |" * len(frame.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_reports(datasets: list[str], algorithms: list[str], seeds: list[int], walk_options: dict) -> Path:
    table = []
    for name in datasets:
        for algorithm in algorithms:
            rows = [{**row, "seed": seed} for seed in seeds for row in score_rows(name, algorithm, seed)]
            if not rows:
                continue
            frame = pd.DataFrame(rows)
            wide = frame.pivot_table(index=["task", "metric"], columns="seed", values="value", sort=False)
            wide.columns = [f"seed {seed}" for seed in wide.columns]
            report = OUT / "reports" / name / f"{algorithm}.md"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(f"# {algorithm} on {name}\n\nWalk options: {walk_options}\n\n"
                              + markdown(wide.round(4).reset_index()) + "\n", encoding="utf-8")
            table += [{**row, "dataset": name, "algorithm": algorithm} for row in rows]
    summary = OUT / "reports" / "summary.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    if not table:
        summary.write_text("# Summary\n\nNo results yet.\n", encoding="utf-8")
        return summary
    frame = pd.DataFrame(table)
    stats = frame.groupby(["dataset", "task", "metric", "algorithm"], sort=False)["value"].agg(["mean", "std", "count"])
    cell = stats.apply(lambda s: f"{s['mean']:.4f}" + (f" ± {s['std']:.4f}" if s["count"] > 1 else ""), axis=1)
    wide = cell.unstack("algorithm").reindex(columns=[a for a in algorithms if a in cell.index.get_level_values(3)])
    summary.write_text("# Summary\n\nMean ± standard deviation over seeds "
                       f"{', '.join(map(str, seeds))} (test split, or cross-validation for GEval). "
                       "Lower is better for rmse, mae and root_mean_squared_error.\n\n"
                       f"Walk options: {walk_options}\n\n" + markdown(wide.fillna("-").reset_index()) + "\n",
                       encoding="utf-8")
    return summary


# --- main ---


def names(value: str, known, kind: str) -> list[str]:
    chosen = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [part for part in chosen if known is not None and part not in known]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown {kind}: {', '.join(unknown)} (choose from {', '.join(known)})")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=lambda v: names(v, None, "dataset"), default=list(DATASETS),
                        help=f"comma-separated (default: {','.join(DATASETS)}; also: dummy)")
    parser.add_argument("--algorithms", type=lambda v: names(v, ALGORITHMS, "algorithm"),
                        default=list(DEFAULT_ALGORITHMS),
                        help=f"comma-separated (default: {','.join(DEFAULT_ALGORITHMS)}; also: dummy)")
    parser.add_argument("--seeds", type=lambda v: [int(s) for s in names(v, None, "seed")], default=[15],
                        help="comma-separated (default: 15, the paper's)")
    parser.add_argument("--paper-walks", action="store_true",
                        help="directed walks that may revisit nodes and ignore degrees, as in the paper")
    parser.add_argument("--force", action="store_true", help="retrain embeddings that already exist")
    parser.add_argument("--cpus", type=int, default=CPUS, help=f"Word2Vec threads (default: {CPUS})")
    args = parser.parse_args()
    globals()["CPUS"] = args.cpus
    walk_options = PAPER_WALKS if args.paper_walks else IMPROVED_WALKS

    started, failed = time.time(), []
    for name in args.datasets:
        try:
            dataset = dataset_dir(name)
        except FileNotFoundError as error:
            print(f"!!! skipping {name}: {error}", flush=True)
            failed.append(name)
            continue
        for algorithm in args.algorithms:
            for seed in args.seeds:
                run_dir = OUT / "embeddings" / name / algorithm / f"seed{seed}"
                print(f"=== {time.strftime('%F %T')} {name} / {algorithm} / seed {seed}", flush=True)
                try:
                    # The manifest is written last, so an interrupted run is retrained.
                    if args.force or not (run_dir / "manifest.json").exists():
                        ALGORITHMS[algorithm](dataset, run_dir, seed, walk_options)
                    else:
                        print("  embeddings exist, only scoring (--force retrains)", flush=True)
                    score(name, dataset, run_dir / "embeddings.txt", seed)
                except Exception:  # one failing run must not stop the others
                    traceback.print_exc()
                    failed.append(f"{name}/{algorithm}/seed{seed}")
    summary = write_reports(args.datasets, args.algorithms, args.seeds, walk_options)
    print(f"=== done in {time.time() - started:.0f}s; summary: {summary.relative_to(REPO_ROOT)}")
    if failed:
        print(f"!!! failed: {', '.join(failed)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
