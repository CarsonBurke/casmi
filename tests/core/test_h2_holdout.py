"""Verification tests for the frozen H2 zero-exposure holdout suite (`data/splits/h2_frozen_20261127/`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
H2_DIR = ROOT / "data/splits/h2_frozen_20261127"
TEST_SCHEMA_PATH = ROOT / "data/raw/competition/test.parquet"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.skipif(not (H2_DIR / "manifest.json").is_file(), reason="H2 frozen manifest not built in this checkout")
def test_h2_frozen_manifest_integrity_and_schema(deny_cuda):
    man = json.loads((H2_DIR / "manifest.json").read_text())
    assert man["format"] == "casmi-h2-frozen-holdout-v1"
    assert man["zero_exposure_proof"]["overlap_count"] == 0
    assert man["zero_exposure_proof"]["cross_stratum_duplicates"] == 0
    assert man["zero_exposure_proof"]["tautomer_canonical_metric_key_verified"] is True

    # Verify all recorded file sizes (fast) + exact SHA-256 on queries.parquet + manifest keys SHA-256
    for fname, meta in man["files"].items():
        fp = H2_DIR / fname
        assert fp.is_file() and fp.stat().st_size == meta["bytes"]
    assert _sha256_file(H2_DIR / "queries.parquet") == man["files"]["queries.parquet"]["sha256"]

    q = pl.read_parquet(H2_DIR / "queries.parquet")
    assert len(q) == man["total_queries"]
    keys = q["key"].to_list()
    assert len(keys) == len(set(keys))
    keys_sha = hashlib.sha256(("\n".join(sorted(set(keys))) + "\n").encode()).hexdigest()
    assert keys_sha == man["all_keys_sha256"]
    assert set(q["stratum"].unique().to_list()) == {"H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy"}

    # Verify competition test.parquet schema match + 100% CE masking on test_ce_masked.parquet
    if TEST_SCHEMA_PATH.is_file():
        comp_schema = pl.read_parquet_schema(TEST_SCHEMA_PATH)
        assert pl.read_parquet_schema(H2_DIR / "test_native.parquet") == comp_schema
        assert pl.read_parquet_schema(H2_DIR / "test_ce_masked.parquet") == comp_schema

    tm = pl.read_parquet(H2_DIR / "test_ce_masked.parquet", columns=["collision_energy_ev", "collision_energy_orig"])
    assert tm["collision_energy_ev"].is_null().all()
    assert tm["collision_energy_orig"].is_null().all()

    # Verify pc_sids is banned from frozen candidate tables
    for cname in ("candidates_db.parquet", "candidates_k128.parquet"):
        cols = pl.read_parquet_schema(H2_DIR / cname).names()
        assert "pc_sids" not in cols
        assert "is_true" in cols and "prior_score" in cols
