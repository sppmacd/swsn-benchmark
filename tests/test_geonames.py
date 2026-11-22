"""Demo: GeoNames download, export and preparation (lemb_bench.*geonames*).

    uv run python -m lemb_bench.download_geonames           # pinned PL snapshot
    uv run python -m lemb_bench.export_geonames             # data/geonames/PL/triples.csv
    uv run python -m lemb_bench.prepare_geonames            # data/processed/geonames_PL

The tests build a small fake dump of an invented country "XX" so they run
offline, and check the rules of docs/eda/geonames.md.
"""

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from lemb_bench.geonames import (
    PARENT_ADM,
    PARENT_COUNTRY,
    PARENT_FEATURE,
    POPULATION,
    SnapshotError,
    _download,
    build_graph,
    check_pinned,
    feature_iri,
    subset_file,
)
from lemb_bench.prepare_geonames import KEPT_PREDICATES, prepare
from lemb_bench.unified import read_manifest, read_task


def row(geonameid, name, fclass, fcode, admin1="", admin2="", population="0", elevation="", lat="52.0", lon="20.0"):
    return [str(geonameid), name, name, "", lat, lon, fclass, fcode, "XX", "", admin1, admin2, "", "",
            population, elevation, "100", "Europe/Warsaw", "2026-01-01"]


def write_dump(raw: Path) -> Path:
    rows = [
        row(100, "Xland", "A", "PCLI", "00", population="1000000"),
        row(200, "North", "A", "ADM1", "01"),
        row(300, "North County", "A", "ADM2", "01", "011"),
        row(500, "Bigtown", "P", "PPLA", "01", "011", population="50000", lat="52.1", lon="20.1"),
        row(600, "Old Town", "P", "PPLX", "01", "011"),
        row(800, "Peak", "T", "MT", elevation="1200", lat="49.2", lon="20.0"),
    ]
    rows += [row(1000 + i, f"Village {i}", "P", "PPL", "01", "011", population=str(100 * (i + 1)),
                 lat=f"52.{i}", lon=f"21.{i}") for i in range(12)]
    rows += [row(2000 + i, f"Stream {i}", "H", "STM", "01", lat=f"53.{i}", lon=f"19.{i}") for i in range(12)]
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "XX.zip", "w") as archive:
        archive.writestr("XX.txt", "".join("\t".join(r) + "\n" for r in rows))
    with zipfile.ZipFile(raw / "hierarchy.zip", "w") as archive:
        # district -> city (user-entered), an ADM edge (ignored), and a parent outside the dump
        archive.writestr("hierarchy.txt", "500\t600\t\n100\t200\tADM\n999\t800\t\n")
    (raw / "featureCodes_en.txt").write_text("P.PPL\tpopulated place\t\nH.STM\tstream\t\n", encoding="utf-8")
    return raw


@pytest.fixture
def dump(tmp_path) -> Path:
    write_dump(tmp_path / "geonames" / "raw")
    return tmp_path / "geonames"


def test_subset_names_are_validated():
    assert subset_file("PL") == "PL.zip"
    with pytest.raises(ValueError):
        subset_file("pl")  # also keeps arbitrary text out of URLs and file names


def test_unpinned_subsets_fail_before_downloading():
    with pytest.raises(SnapshotError, match="--pin --subsets CZ"):
        check_pinned(["featureCodes_en.txt", "CZ.zip"], {"featureCodes_en.txt": {}})


def test_downloads_are_checked_against_the_pinned_sha256(dump, tmp_path):
    source = dump / "raw" / "XX.zip"
    url = source.resolve().as_uri()
    with pytest.raises(SnapshotError, match="SHA-256 mismatch"):
        _download(url, tmp_path / "XX.zip", expected_sha256="0" * 64)
    assert not (tmp_path / "XX.zip").exists()  # a bad download never replaces the target
    _download(url, tmp_path / "XX.zip", expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    assert (tmp_path / "XX.zip").read_bytes() == source.read_bytes()


def test_graph_follows_the_official_geonames_rdf(dump):
    graph = build_graph(["XX"], dump / "raw")
    triples = {}
    for feature, parents in graph.iter_rows():
        triples[feature.geonameid] = set(graph.feature_triples(feature, parents))

    def has(geonameid, predicate, obj):
        return (feature_iri(geonameid), predicate, obj) in triples[geonameid]

    # Admin parents come from the admin codes; parentFeature is the deepest one.
    assert has("500", PARENT_ADM[1], feature_iri("200")) and has("500", PARENT_ADM[2], feature_iri("300"))
    assert has("500", PARENT_FEATURE, feature_iri("300")) and has("500", PARENT_COUNTRY, feature_iri("100"))
    # A user-entered hierarchy parent wins over the admin parent.
    assert has("600", PARENT_FEATURE, feature_iri("500"))
    # An ADMn feature is not its own parent; population 0 means unknown and is omitted.
    assert not any(p == PARENT_ADM[2] for _, p, _ in triples["300"])
    assert has("1000", POPULATION, "100")
    assert not any(p == POPULATION for _, p, _ in triples["2000"])
    # The mountain's only hierarchy parent is outside the dump: no parentFeature is invented.
    assert not any(p == PARENT_FEATURE for _, p, _ in triples["800"])
    assert has("800", "http://www.opengis.net/ont/geosparql#asWKT", "POINT (20.0 49.2)")


def test_prepared_dataset_hides_what_the_tasks_predict(dump, tmp_path):
    manifest = prepare(["XX"], dump, tmp_path / "prepared", seed=0)
    graph = pd.read_csv(tmp_path / "prepared" / "triples.csv")
    assert set(graph["predicate"]) <= set(KEPT_PREDICATES)

    classes = read_task(tmp_path / "prepared", "feature_class")
    assert set(classes["label"]) == {"P", "H"}  # A and T have fewer than 10 features
    assert set(classes["split"]) == {"train", "valid", "test"}
    population = read_task(tmp_path / "prepared", "population")
    assert population["label"].max() == pytest.approx(4.69897, abs=1e-5)  # log10(50000), Bigtown
    assert read_manifest(tmp_path / "prepared")["tasks"]["population"]["type"] == "regression"
    assert manifest["geometries"] == len(graph[graph["predicate"].str.endswith("asWKT")])
