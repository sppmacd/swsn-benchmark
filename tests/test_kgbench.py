"""Demo: KGBench (kgbench-loader) and lemb_bench.prepare_kgbench.

    uv run python -m lemb_bench.prepare_kgbench --dataset dmg777k    # data/processed/dmg777k

kgbench-loader downloads and caches KGBench datasets; `micro` is its built-in
five-node dataset for tests, so these demos need no download.
"""

import contextlib
import io

import pandas as pd
import pytest
from kgbench import load

from lemb_bench.prepare_kgbench import prepare, valid_wkt
from lemb_bench.unified import compact_literal, read_task


def test_kgbench_loader_gives_triples_and_splits():
    with contextlib.redirect_stdout(io.StringIO()):
        data = load("micro", final=False)  # final=False: train/validation, final=True: train/test
    assert data.num_entities == 5 and len(data.triples) == 6
    assert data.i2e[0] == ("0", "none")  # (label, annotation) per entity id
    assert [list(map(int, pair)) for pair in data.training] == [[1, 0], [2, 0]]  # (entity id, class)


def test_prepare_keeps_the_graph_and_the_official_split(tmp_path):
    manifest = prepare("micro", tmp_path / "micro")
    triples = pd.read_csv(tmp_path / "micro" / "triples.csv", dtype=str)
    assert len(triples) == 6 and manifest["relation_types"] == 2
    task = read_task(tmp_path / "micro", "class")
    assert set(task["split"]) == {"train", "valid", "test"}
    assert manifest["tasks"]["class"]["type"] == "classification"


def test_rd_geometries_are_converted_to_wgs84():
    lon, lat = valid_wkt("POINT (155000 463000)", rd=True)[7:-1].split()  # the RD origin, Amersfoort
    assert float(lon) == pytest.approx(5.3872, abs=1e-4) and float(lat) == pytest.approx(52.1552, abs=1e-4)
    assert valid_wkt("POINT (not a number)") is None


def test_large_literals_are_replaced_by_their_hash():
    image = "iVBORw0KGgo" * 200
    assert compact_literal(image).startswith("large-literal:sha256=")
    assert compact_literal(image).endswith(f":length={len(image)}")
    assert compact_literal("Rijksmonument") == "Rijksmonument"
