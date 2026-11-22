"""Fixtures for the tool demos in tests/ (run them with `uv run pytest`)."""

import sys
from pathlib import Path

import pytest

from helpers import write_tiny_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
GEORDF2VEC_DIR = REPO_ROOT / "submodules" / "GeoRDF2Vec"


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """A prepared dataset (unified format): six located cities, task 'region'."""
    return write_tiny_dataset(tmp_path / "tiny")


@pytest.fixture
def georddf2vec():
    """The original geo_rdf2vec module from the submodule (skips if not checked out)."""
    if not (GEORDF2VEC_DIR / "geo_rdf2vec.py").exists():
        pytest.skip("submodules/GeoRDF2Vec is not checked out (git submodule update --init --recursive)")
    if str(GEORDF2VEC_DIR) not in sys.path:
        sys.path.insert(0, str(GEORDF2VEC_DIR))
    import geo_rdf2vec

    return geo_rdf2vec
