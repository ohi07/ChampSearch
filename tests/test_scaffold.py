"""Phase 1 package smoke tests (no database or model downloads)."""

import importlib

import pytest

from champsearch import __version__


def test_package_version() -> None:
    assert __version__ == "0.1.0"


@pytest.mark.parametrize(
    "name", ["ingestion", "indexing", "retrieval", "agents", "verification", "api"]
)
def test_module_import(name: str) -> None:
    assert importlib.import_module(f"champsearch.{name}").__name__ == f"champsearch.{name}"
