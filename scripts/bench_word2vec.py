"""Time gensim Word2Vec on a synthetic walk corpus in several settings (diagnostics).

    uv run python scripts/bench_word2vec.py
"""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

rng = np.random.default_rng(0)
sentences = [[f"v{n}" for n in row] for row in rng.integers(0, 50_000, size=(200_000, 9))]
words = sum(map(len, sentences))
cpus = os.cpu_count() or 1
print(f"corpus: {len(sentences)} walks, {words} words; cpu_count {cpus}", flush=True)

with tempfile.TemporaryDirectory() as scratch:
    corpus = Path(scratch) / "walks.txt"
    corpus.write_text("".join(" ".join(s) + "\n" for s in sentences), encoding="utf-8")
    for label, kwargs in [
        (f"corpus_file, workers={cpus - 1}", dict(corpus_file=str(corpus), workers=cpus - 1)),
        ("corpus_file, workers=4", dict(corpus_file=str(corpus), workers=4)),
        ("corpus_file, workers=1", dict(corpus_file=str(corpus), workers=1)),
        (f"sentences, workers={cpus - 1}", dict(sentences=sentences, workers=cpus - 1)),
        ("sentences, workers=4", dict(sentences=sentences, workers=4)),
    ]:
        started = time.time()
        Word2Vec(vector_size=200, window=5, sg=0, min_count=0, epochs=1, seed=15, **kwargs)
        seconds = time.time() - started
        print(f"{label:32s} {seconds:7.1f}s  {words / seconds / 1e3:8.0f}k words/s", flush=True)
