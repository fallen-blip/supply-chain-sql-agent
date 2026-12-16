from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from scagent.tools import Database
from scagent.warehouse import build_warehouse

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def warehouse_path(tmp_path_factory) -> Path:
    """The full seed-42 warehouse, built once per test session."""
    return build_warehouse(tmp_path_factory.mktemp("wh") / "warehouse.duckdb", seed=42)


@pytest.fixture
def db(warehouse_path):
    with Database(warehouse_path) as database:
        yield database


@pytest.fixture
def scratch_warehouse(warehouse_path, tmp_path) -> Path:
    """A private copy that a test may modify."""
    target = tmp_path / "copy.duckdb"
    shutil.copy(warehouse_path, target)
    return target
