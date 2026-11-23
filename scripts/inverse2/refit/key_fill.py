"""Literal metric-key cache helpers from bench's key_fill (bench 092700a), verbatim: `cache_root`, `_parts`, `_db`."""

from __future__ import annotations

from pathlib import Path

import duckdb

from casmi.cache import CACHE


def cache_root(data: Path) -> Path:
    return data / "cache" / CACHE.name / "metric_keys_nostereo"


def _parts(cache: Path) -> list[Path]:
    return sorted(cache.glob("*.parquet"))


def _db(path: Path, scratch: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(str(path), read_only=read_only)
    scratch.mkdir(parents=True, exist_ok=True)
    db.execute("SET threads = 2")
    db.execute("SET memory_limit = '768MB'")
    db.execute("SET preserve_insertion_order = false")
    db.execute("SET temp_directory = ?", [str(scratch)])
    return db
