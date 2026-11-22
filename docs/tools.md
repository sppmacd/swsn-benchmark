# Tools and methods

Selected for Milestone 3. The demos are in [`tests/`](../tests); every file
there introduces one tool, starts with the command line that runs it on real
data, and checks its behaviour on a tiny input. Run them all (offline, ~30 s):

```sh
uv sync
uv run pytest
```

## Methods

| Method | Role | Why | How we run it | Datasets |
| --- | --- | --- | --- | --- |
| RDF2Vec | baseline without geography | The baseline of the GeoRDF2Vec paper. We run it with the same code as GeoRDF2Vec with all edge weights equal to 1, so any difference comes from the spatial weighting alone. | `lemb_bench.rdf2vec` | dmg777k, DBpedia/GEval, GeoNames |
| GeoRDF2Vec | core method | The method we reproduce: random walks biased towards geographically close neighbours. | `lemb_bench.rdf2vec --geo`, a re-implementation checked against `submodules/GeoRDF2Vec` (the original does not train its vectors and cannot run at our scale, see [GeoRDF2Vec.md](algorithms/GeoRDF2Vec.md)) | dmg777k, DBpedia/GEval, GeoNames |
| SE-KGE | alternative location-aware embedding | Encodes coordinates explicitly instead of weighting walks. Its original run is reproduced on DBGeo. | upstream code in a Python 2.7 environment; input adapter and vector export in `scripts/algorithms` ([se-kge.md](algorithms/se-kge.md)) | dmg777k, if time allows |
| HAML | alternative location-aware embedding | Uses geography only through the graph structure and region-guided subgraphs, a contrast to both. | our fork in `submodules/HAML` in a Python 3.7 + DGL environment; adapter and export in `scripts/algorithms` ([haml.md](algorithms/haml.md)) | AIFB and dmg777k, if time allows |

RDF2Vec and GeoRDF2Vec run on all three datasets and are the main comparison;
SE-KGE and HAML need legacy environments and their own task formats, so they
are a second, smaller comparison.

## Tools

| Tool | Used for | Why this one |
| --- | --- | --- |
| Python 3.12, managed with uv | all code in `lemb_bench/` | `uv.lock` pins every dependency, so everyone gets the same environment |
| gensim (Word2Vec) | training RDF2Vec/GeoRDF2Vec vectors on walks | the library the original GeoRDF2Vec uses |
| NumPy, pandas | graphs as arrays, tables, random walks | fast enough for the 1M-edge graphs without a graph database |
| igraph | running the original GeoRDF2Vec code in the tests | the original implementation is built on it |
| shapely, pyproj (via geopandas), geopy | WKT parsing, centroids, RD to WGS84 conversion, geodesic distances | the same geometry stack as GeoRDF2Vec |
| kgbench-loader | dmg777k graph and its official train/validation/test split | the official KGBench loader |
| GEval (our fork, `submodules/Evaluation-Framework`) | DBpedia classification, regression and clustering scores | the evaluation used by the GeoRDF2Vec paper; our fork runs on Python 3.12 |
| scikit-learn | classifiers/regressors and splits for the KGBench and GeoNames tasks | standard, and also what GEval uses inside |
| matplotlib | EDA figures | |
| pytest | the tool demos | each demo doubles as a test |
| Python 2.7 + PyTorch 1.0 (conda, WSL) | SE-KGE | its code requires Python 2.7 |
| Python 3.7 + PyTorch 1.13 + DGL 0.9.1 (conda, WSL) | HAML | versions the HAML code works with |
| Git with submodules, GitHub | code, our forks of GEval and HAML | |
| Internet Archive (Wayback Machine) | pinned copies of DBpedia 2016-04 and GeoNames | the original download locations change or are gone |
| Overleaf | the report | |

## Demos

| Tool | Demo | What it shows |
| --- | --- | --- |
| kgbench-loader, `prepare_kgbench` | [`tests/test_kgbench.py`](../tests/test_kgbench.py) | loading a KGBench dataset and its splits; RD to WGS84; hashing large literals |
| `prepare_dbpedia` | [`tests/test_prepare_dbpedia.py`](../tests/test_prepare_dbpedia.py) | which triples of the DBpedia dump enter the graph for 1 and 2 hops |
| GeoNames tools | [`tests/test_geonames.py`](../tests/test_geonames.py) | SHA-256-checked download, the GeoNames RDF mapping, the prepared tasks |
| `rdf2vec` (RDF2Vec, GeoRDF2Vec) | [`tests/test_rdf2vec.py`](../tests/test_rdf2vec.py) | equivalence with the original GeoRDF2Vec code; the original's training bug; training on a prepared dataset |
| `evaluate` | [`tests/test_evaluate.py`](../tests/test_evaluate.py) | scoring embeddings on split, cross-validated and clustering tasks; random baseline |
| GEval, `run_geval` | [`tests/test_geval.py`](../tests/test_geval.py) | GEval on its Cities gold standard |
| SE-KGE and HAML adapters | [`tests/test_algorithm_adapters.py`](../tests/test_algorithm_adapters.py) | converting a KGBench graph to their input formats |

Run one demo with, for example, `uv run pytest tests/test_rdf2vec.py -v`.

## The whole pipeline

```sh
# data (see docs/preprocessing.md)
uv run python -m lemb_bench.prepare_kgbench --dataset dmg777k
uv run python -m lemb_bench.prepare_geonames
bash scripts/dbpedia_download.sh data/dbpedia
uv run python -m lemb_bench.prepare_dbpedia

# embeddings: RDF2Vec, then GeoRDF2Vec (paper settings by default)
uv run python -m lemb_bench.rdf2vec data/processed/dmg777k -o out/embeddings/dmg777k/rdf2vec
uv run python -m lemb_bench.rdf2vec data/processed/dmg777k -o out/embeddings/dmg777k/georddf2vec --geo

# scores (dmg777k and GeoNames: our harness; DBpedia: GEval)
uv run python -m lemb_bench.evaluate data/processed/dmg777k -e out/embeddings/dmg777k/rdf2vec/embeddings.txt
uv run python -m lemb_bench.evaluate data/processed/dmg777k --random 200
uv run python -m lemb_bench.run_geval -e out/embeddings/dbpedia/rdf2vec/embeddings.txt -o out/geval/rdf2vec
```

`lemb_bench.evaluate` follows the KGBench protocol: the hyperparameter is chosen
on `valid`, the model trained on `train` and scored on `test` (accuracy,
macro-F1 and MCC, the metrics of the GeoRDF2Vec paper; RMSE, MAE and R2 for
regression). Its linear models are simpler than the paper's tuned XGBoost, but
they are the same for every method we compare.
