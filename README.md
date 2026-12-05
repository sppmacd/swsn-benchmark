# Evaluating methods for location-aware entity embeddings

GeoRDF2Vec is an extension of RDF2Vec that accounts for geographical distances between objects in embeddings. This is a modification of RDF2Vec that applies weights depending on these distances. Our project goal is to evaluate different methods for computing such embeddings, and evaluate them on KGBench or GEval, like the [GeoRDF2Vec paper](https://arxiv.org/abs/2504.17099).

Detailed notes on the benchmarks: [KGBench](docs/eda/kgbench.md), [GEval](docs/eda/geval.md), [GeoNames](docs/eda/geonames.md).
Selected methods and tools: [docs/tools.md](docs/tools.md). Preprocessing: [docs/preprocessing.md](docs/preprocessing.md).

## Data

We do not store any datasets in this repository.

| Dataset | How to get it | License |
|---|---|---|
| KGBench dmg777k | downloaded automatically by [kgbench-loader](https://github.com/pbloem/kgbench-loader) | CC-BY (see also [docs](docs/eda/kgbench.md)) |
| DBpedia 2016-04 (for GEval) | `scripts/dbpedia_download.sh` (archived copy, SHA-1 verified) | CC BY-SA 3.0, GNU FDL |
| GeoNames, Poland (other countries on request) | `uv run python -m lemb_bench.download_geonames` (archived snapshot, SHA-256 verified) | CC BY 4.0 (see also [docs](docs/eda/geonames.md)) |

## Run

- `git submodule update --init --recursive` to download submodules
- `uv sync` to install dependencies (the lock file needs a recent uv: `uv self update`).
- `uv run pytest` runs the tool demos in [`tests/`](tests) (offline, ~30 s); see [docs/tools.md](docs/tools.md).

### Preprocessing

Every dataset is prepared into the same format in `data/processed/<name>/`
(triples, WGS84 geometries, evaluation tasks, manifest); the decisions are in
[docs/preprocessing.md](docs/preprocessing.md).

- `uv run python -m lemb_bench.prepare_kgbench --dataset dmg777k`
- `uv run python -m lemb_bench.prepare_geonames`
- `uv run python -m lemb_bench.prepare_dbpedia -d path/to/dbpedia/dump` (after `scripts/dbpedia_download.sh path/to/dbpedia/dump`)

### Experiments

`./run-experiments` trains and scores every dataset × algorithm combination and
writes `out/reports/summary.md` (mean ± std over seeds) and one report per run.

- `./run-experiments --datasets dummy --algorithms dummy`: a synthetic dataset and a tiny RDF2Vec, checks the whole pipeline in seconds
- `./run-experiments --datasets geonames_PL,dmg777k --algorithms rdf2vec,geordf2vec,random --seeds 15,16,17`
- `./run-experiments`: everything (datasets `geonames_PL,dmg777k,dbpedia`, algorithms `rdf2vec,geordf2vec,se-kge,haml,random`, seed 15)

`se-kge` and `haml` train in their own Python environments: set `SE_KGE_PYTHON`
and `SE_KGE_ROOT`, and `HAML_PYTHON`, first ([SE-KGE](docs/algorithms/se-kge.md#8-in-run-experiments),
[HAML](docs/algorithms/haml.md#10-in-run-experiments)); check them with
`./run-experiments --datasets dummy --algorithms se-kge,haml`.

Walks are undirected (every relation gets an inverse), never revisit a node and
step into a node with probability proportional to 1/degree; `--paper-walks`
uses the directed walks of the GeoRDF2Vec paper instead. Existing embeddings
are only re-scored; `--force` retrains them.

### Embeddings and evaluation (single steps)

- RDF2Vec: `uv run python -m lemb_bench.rdf2vec data/processed/dmg777k -o out/embeddings/dmg777k/rdf2vec`
- GeoRDF2Vec: the same with `--geo` (why we re-implemented it: [docs/algorithms/GeoRDF2Vec.md](docs/algorithms/GeoRDF2Vec.md#problems-in-geo_rdf2vecpy-pinned-commit-81ab81b))
- Scores on dmg777k and GeoNames: `uv run python -m lemb_bench.evaluate data/processed/dmg777k -e out/embeddings/dmg777k/rdf2vec/embeddings.txt`
  (`--random 200` instead of `-e` for the random baseline)
- Scores on DBpedia with GEval: `uv run python -m lemb_bench.run_geval -e out/embeddings/dbpedia/rdf2vec/embeddings.txt -o out/geval/rdf2vec`

### EDA reports

#### KGBench

Summary of each KGBench dataset (size, classes, splits, sample triples):

`uv run python -m lemb_bench.eda_kgbench -o out`

#### GEval

- Download DBpedia dump (only once, ~12GB): `bash scripts/dbpedia_download.sh path/to/dbpedia/dump`
- Generate EDA report (graph statistics, geographic coverage, label distributions): `uv run python -m lemb_bench.eda_geval -d path/to/dbpedia/dump -o out`

#### GeoNames

- Download the pinned Polish snapshot (~4 MB, into `data/geonames/raw`): `uv run python -m lemb_bench.download_geonames`
- Convert it to a triple CSV and an entity table in `data/geonames/PL`: `uv run python -m lemb_bench.export_geonames`
- Generate EDA report (graph statistics, feature classes, maps, hierarchy, data quality): `uv run python -m lemb_bench.eda_geonames -o out/geonames/PL`

The last two commands download missing files themselves. Add `--subsets PL CZ ...`
to any of them for more countries; see [docs](docs/eda/geonames.md#more-countries-and-other-subsets)
for pinning snapshots of new subsets.

### Algorithm reproduction

We investigate whether selected location-aware embedding methods can be
reproduced and integrated with KGBench and GEval. The experiments focus on
reproducing the original implementations, identifying dependency and data
compatibility issues, extracting entity embeddings, and assessing compatibility
with our benchmark datasets.

Implementation reviews and reproduction results are documented in
[`docs/algorithms`](docs/algorithms/README.md).

- [SE-KGE — reproduction and benchmark integration](docs/algorithms/se-kge.md)
- [HAML — reproduction and benchmark integration](docs/algorithms/haml.md)
