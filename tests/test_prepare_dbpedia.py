"""Demo: preparing DBpedia for GEval (lemb_bench.prepare_dbpedia).

    bash scripts/dbpedia_download.sh data/dbpedia                  # once, ~12 GB
    uv run python -m lemb_bench.prepare_dbpedia --hops 2            # data/processed/dbpedia

The test writes a miniature dump (the six files, one of them bz2-compressed)
and miniature GEval gold standards, then checks which triples survive.
"""

import bz2
from pathlib import Path

import pandas as pd
import pytest

from lemb_bench.prepare_dbpedia import prepare

DBR = "http://dbpedia.org/resource/"
DBO = "http://dbpedia.org/ontology/"
TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SUBJECT = "http://purl.org/dc/terms/subject"
BROADER = "http://www.w3.org/2004/02/skos/core#broader"
WKT = "http://www.opengis.net/ont/geosparql#asWKT"


def nt(s, p, o):
    return f"<{s}> <{p}> {o} .\n"


DUMP = {
    "article_categories_en.ttl": [
        "# started 2016-06-16T00:00:00Z\n",
        nt(DBR + "Warsaw", SUBJECT, f"<{DBR}Category:Capitals_in_Europe>"),
        nt(DBR + "Unrelated", SUBJECT, f"<{DBR}Category:Other>"),
    ],
    "instance_types_en.ttl": [
        nt(DBR + "Warsaw", TYPE, f"<{DBO}City>"),
        nt(DBR + "Z\\u00FCrich", TYPE, f"<{DBO}City>"),  # N-Triples escape of Zürich
    ],
    "instance_types_transitive_en.ttl.bz2": [
        nt(DBR + "Warsaw", TYPE, f"<{DBO}City>"),  # also in instance_types: written once
        nt(DBR + "Warsaw", TYPE, f"<{DBO}Place>"),
    ],
    "mappingbased_objects_en.ttl": [
        nt(DBR + "Warsaw", DBO + "country", f"<{DBR}Poland>"),
        nt(DBR + "Poland", DBO + "capital", f"<{DBR}Warsaw>"),
        nt(DBR + "Poland", DBO + "currency", f"<{DBR}Polish_złoty>"),
        nt(DBR + "Polish_złoty", DBO + "usingCountry", f"<{DBR}Poland>"),  # 3 hops away: dropped
    ],
    "skos_categories_en.ttl": [
        nt(DBR + "Category:Capitals_in_Europe", BROADER, f"<{DBR}Category:Capitals>"),
        nt(DBR + "Category:Capitals_in_Europe", "http://www.w3.org/2004/02/skos/core#prefLabel",
           '"Capitals in Europe"@en'),  # literal: dropped
    ],
    "geo_coordinates_mappingbased_en.ttl": [
        nt(DBR + "Warsaw", "http://www.w3.org/2003/01/geo/wgs84_pos#lat",
           '"52.23"^^<http://www.w3.org/2001/XMLSchema#float>'),
        nt(DBR + "Warsaw", "http://www.georss.org/georss/point", '"52.23 21.01"'),
        nt(DBR + "Poland", "http://www.georss.org/georss/point", '"52.0 20.0"'),
        nt(DBR + "Unrelated", "http://www.georss.org/georss/point", '"1.0 1.0"'),
    ],
}


def write_inputs(root: Path) -> tuple[Path, Path]:
    dump = root / "dump"
    dump.mkdir(parents=True)
    for name, lines in DUMP.items():
        opener = bz2.open if name.endswith(".bz2") else open
        with opener(dump / name, "wt", encoding="utf-8") as handle:
            handle.writelines(lines)
    geval = root / "evaluation_framework"
    for folder, entity_column, label_column, rows in (
        ("Classification", "DBpedia_URI15", "label", [("Warsaw", "high"), ("Zürich", "high"), ("Atlantis", "low")]),
        ("Regression", "DBpedia_URI15", "rating", [("Warsaw", "95.0"), ("Zürich", "106.0")]),
        ("Clustering", "DBpedia_URI", "cluster", [("Warsaw", "city"), ("Portugal", "country")]),
    ):
        (geval / folder / "data").mkdir(parents=True)
        frame = pd.DataFrame([(DBR + entity, label) for entity, label in rows], columns=[entity_column, label_column])
        frame.to_csv(geval / folder / "data" / "Cities.tsv", sep="\t", index=False)
    return dump, geval


@pytest.mark.parametrize("hops", [1, 2])
def test_neighbourhood_of_geval_entities(tmp_path, hops):
    dump, geval = write_inputs(tmp_path)
    manifest = prepare(dump, tmp_path / "out", hops=hops, geval_root=geval)
    triples = set(map(tuple, pd.read_csv(tmp_path / "out" / "triples.csv", dtype=str).to_numpy()))

    # Edges of the GEval entities themselves (escapes decoded, duplicates once).
    assert (DBR + "Warsaw", TYPE, DBO + "City") in triples
    assert (DBR + "Zürich", TYPE, DBO + "City") in triples
    assert manifest["triples_by_predicate"][TYPE] == 3
    # Literals never enter the graph, except coordinates as WKT in lon lat order.
    assert (DBR + "Warsaw", WKT, "POINT (21.01 52.23)") in triples
    assert not any("Capitals in Europe" in o for _, _, o in triples)
    assert not any(s == DBR + "Unrelated" for s, _, _ in triples)
    # Edges of nodes one hop away exist only with --hops 2; three hops never.
    assert ((DBR + "Category:Capitals_in_Europe", BROADER, DBR + "Category:Capitals") in triples) == (hops == 2)
    assert ((DBR + "Poland", WKT, "POINT (20.0 52.0)") in triples)  # Poland is a node in both cases
    assert not any(s == DBR + "Polish_złoty" for s, _, _ in triples)

    coverage = manifest["task_coverage"]["Classification_Cities"]
    assert coverage == {"entities": 3, "with_edges": 2, "pct_with_edges": 66.67, "located": 1}
