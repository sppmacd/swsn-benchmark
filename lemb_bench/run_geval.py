import argparse
import contextlib
import sys
from pathlib import Path

from lemb_bench.geonames import REPO_ROOT

GEVAL_DIR = REPO_ROOT / "submodules" / "Evaluation-Framework"
PAPER_TASKS = ("Classification", "Regression", "Clustering")


def vector_size(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return len(handle.readline().split()) - 1


def run(embeddings: Path, output_dir: Path, tasks: list[str]) -> Path:
    if not (GEVAL_DIR / "evaluation_framework").is_dir():
        raise SystemExit(f"error: {GEVAL_DIR} is missing; run `git submodule update --init --recursive`")
    sys.path.insert(0, str(GEVAL_DIR))
    from evaluation_framework.manager import FrameworkManager

    # Resolve before changing directory: relative paths are relative to the caller.
    embeddings, output_dir = embeddings.resolve(), output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(output_dir.parent):
        FrameworkManager().evaluate(str(embeddings), vector_file_format="txt",
                                    vector_size=vector_size(embeddings), tasks=list(tasks), parallel=False,
                                    debugging_mode=False, result_directory_path=str(output_dir))
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--embeddings", type=Path, required=True, help="vectors in GEval TXT format")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="GEval result directory")
    parser.add_argument("--tasks", nargs="+", default=list(PAPER_TASKS), choices=PAPER_TASKS,
                        help="GEval tasks (default: those of the GeoRDF2Vec paper)")
    args = parser.parse_args()
    result = run(args.embeddings, args.output_dir, args.tasks)
    print(f"GEval results in {result}")


if __name__ == "__main__":
    main()
