# Preprocessing

Milestone 3 asked three questions. Short answers:

1. **Same format or unification?** Unification: every dataset is prepared into
   one format (below), so every method and the evaluation read all datasets the
   same way.
2. **All ~700 relations or a subset?** It depends on the dataset (details below):
   - dmg777k: all 59 relations, as in the GeoRDF2Vec paper;
   - DBpedia: only the IRI-valued relations of the paper's six files, around the
     entities GEval evaluates, because the full dump (85.6M triples, 678 relation
     types) does not fit our machines;
   - GeoNames: 7 relations, because its other attributes are what we predict or
     give it away.
3. **Preparation for experiments.** Every dataset comes with evaluation tasks
   and their protocol (fixed splits or cross-validation), every located entity
   has a WGS84 geometry, embeddings have one format (GEval's), and one command
   scores them (`lemb_bench.evaluate`, or GEval for DBpedia), with a random
   baseline.

## The common format

```text
data/processed/<name>/
  triples.csv        subject,predicate,object  - the graph every method trains on
  geometries.csv     entity,wkt                - WGS84 geometry (WKT, lon lat) of located nodes
  tasks/<task>.csv   entity,label,split        - split: train/valid/test, or empty = cross-validation
  manifest.json      sources, decisions, counts, task types, SHA-256 of the files
```

- Entities keep their original IRIs (GEval matches them exactly).
- Geometries always use `geo:asWKT` (`http://www.opengis.net/ont/geosparql#asWKT`)
  with WGS84 WKT, also inside `triples.csv`: GeoRDF2Vec finds geometries by
  matching WKT in node labels, and the SE-KGE adapter reads `geo:asWKT`.
- Non-geometry literals longer than 1000 characters (base64 images, long
  descriptions) become `large-literal:sha256=<hash>:length=<n>`; walk-based
  methods only use a literal's identity, which the hash keeps.
- `triples.csv` has the format of `lemb_bench.export_kgbench` and is the CSV
  input of GeoRDF2Vec.

## dmg777k (KGBench)

`uv run python -m lemb_bench.prepare_kgbench --dataset dmg777k` ([code](../lemb_bench/prepare_kgbench.py))

- **Relations: all 59** (60 minus `pdok:asWKT-RD`, see below); literals stay, as in
  the paper's setup, since KGBench is built as a multimodal graph.
- **Geometry:** 20,866 WGS84 `geo:asWKT` geometries. All 371 `pdok:asWKT-RD`
  (Dutch RD, EPSG:28992) geometries belong to nodes that already have a WGS84
  one, so they are dropped (GeoRDF2Vec's own preparation converts them, which
  duplicates them); any other RD geometry would be converted with pyproj.
  `geometries.csv` lists the geometry nodes and the 21,034 resources linked to
  them by `geo:hasGeometry`; **every labelled monument has a geometry**.
- **Size:** 776,753 triples, 331,824 nodes; 48,287 large literals hashed
  (`triples.csv` shrinks from 715 MB to 168 MB).
- **Task `class`:** KGBench's 5-class node classification with its official split
  (5,394 train / 1,001 valid / 2,001 test). Classes are imbalanced (4,012 / 2,329
  / 1,133 / 603 / 319 entities).

## DBpedia 2016-04 (GEval)

`bash scripts/dbpedia_download.sh data/dbpedia`, then
`uv run python -m lemb_bench.prepare_dbpedia` ([code](../lemb_bench/prepare_dbpedia.py)); about 2 minutes.

- **Files:** the six of the GeoRDF2Vec paper (article categories, both instance-type
  files, mapping-based objects, SKOS categories, coordinates).
- **Relations:** every IRI-valued relation of those files. Literals are dropped as
  in the paper, except coordinates: `georss:point "lat lon"` becomes
  `geo:asWKT "POINT (lon lat)"`. The paper also keeps the `geo:lat`/`geo:long`
  literals; one WKT literal carries the same information.
- **Nodes (the subset):** the 21,643 entities of GEval's classification,
  regression and clustering gold standards (the tasks of the paper), plus
  everything reachable from them along outgoing edges in 2 hops; nodes 2 hops
  away are leaves. Each extra hop roughly doubles the graph, and 2 hops keep an
  entity's own facts plus the types and categories of what it links to at about
  the size of dmg777k (`--hops` changes it):

  | Hops | Nodes | Triples | Relation types | Located nodes |
  | --- | ---: | ---: | ---: | ---: |
  | 1 | 104,214 | 426,149 | 222 | 13,319 |
  | **2 (default)** | 258,108 | 1,261,113 | 396 | 19,254 |
  | 3 | 445,377 | 2,478,720 | 487 | 26,150 |
  | full dump | ~8.9M IRIs | 85.6M | 678 | ~6.57% of nodes |

- **Tasks:** the 14 gold standards (5 classification, 5 regression, 4 clustering)
  as `tasks/<Type>_<name>.csv` with an empty split, because GEval scores them
  with cross-validation (`lemb_bench.run_geval`).
- **Coverage:** 88-100% of each gold standard's entities have edges in the graph
  (e.g. Cities 203/212, Forbes 1,399/1,585); the rest are 2015 URIs (GEval's
  `DBpedia_URI15`) absent from the 2016-04 dump, and GEval counts missing vectors
  against the score. Most cities and countries (Cities: 191/212) and 39% of the
  AAUP universities have coordinates of their own; companies, albums, movies and
  teams almost never do, so for them geography only comes through linked
  entities.

## GeoNames (Poland)

`uv run python -m lemb_bench.prepare_geonames` ([code](../lemb_bench/prepare_geonames.py),
data and mapping: [eda/geonames.md](eda/geonames.md))

- **Relations: 7** - `gn:parentFeature`, `gn:parentCountry`, `gn:parentADM1`-`4`
  and `geo:asWKT`. Left out: `gn:featureClass`/`gn:featureCode` and
  `gn:population` (the targets), `wgs84_pos:alt` (90% of the features that have
  it are mountains), names (they often contain the class, e.g. "Jezioro ..." is
  a lake), `rdf:type` (the same for all), and `gn:countryCode` and
  `wgs84_pos:lat`/`long` (redundant with `geo:asWKT`).
- **Size:** 341,966 triples, 116,715 nodes, 58,570 geometries (every feature).
- **Task `feature_class`:** the feature class of 58,569 features (8 classes; `U`,
  a single feature, is dropped), stratified 80/10/10 split with seed 42.
- **Task `population`:** log10(population) of the 5,400 populated places that
  have one, 80/10/10 split with seed 42.

## Summary

| Dataset | Triples | Nodes | Relation types | Located task entities | Tasks (protocol) |
| --- | ---: | ---: | ---: | ---: | --- |
| dmg777k | 776,753 | 331,824 | 59 | 100% | class (official split) |
| DBpedia (GEval) | 1,261,113 | 276,550 | 396 | 0-90%, by task | 14 GEval gold standards (cross-validation) |
| GeoNames PL | 341,966 | 116,715 | 7 | 100% | feature_class, population (80/10/10) |

Nodes include literal nodes, as `lemb_bench.rdf2vec` counts them. All three run
end to end (prepare, RDF2Vec/GeoRDF2Vec, scoring); with small smoke-test
settings (5-10 walks of depth 4) training takes 15-40 s per dataset.

## Caveats

- `triples.csv` identifies nodes by their label, like `export_kgbench` and
  GeoRDF2Vec: equal literals become one node. Of dmg777k's 341,270 KGBench
  entities, 9,075 share their text with a literal of another datatype (e.g.
  `"100"` as `xsd:positiveInteger` and as a plain literal) and 371 are the dropped
  RD geometries, hence 331,824 nodes.
- GeoNames structure still hints at the class: an ADMn feature has no `parentADMn`
  of its own level, and city districts have a user-entered parent; a random
  baseline is therefore needed to read the scores.
