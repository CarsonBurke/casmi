"""Fail-closed provenance tests for scripts/specworld/score_equal_stagea_physics.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

_WT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _WT_ROOT / "scripts/specworld/score_equal_stagea_physics.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("score_equal_stagea_physics", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sdelta_sg_perm_provenance_fail_closed(tmp_path: Path) -> None:
    mod = _load_script_module()
    sd_dir = tmp_path / "sdelta_scores"
    sd_dir.mkdir()
    reg_queries = tmp_path / "queries.parquet"
    pl.DataFrame({"qid": [1, 2, 3]}).write_parquet(reg_queries)

    right_df = pl.DataFrame(
        {
            "qid": [1] * 20,
            "ik14": [f"IK{i:012d}" for i in range(20)],
            "sdelta_score": [float(i) * 0.1 for i in range(20)],
        }
    )
    right_df.write_parquet(sd_dir / "sg_right.parquet")

    # 1. Silent substitution of sg_right into sg_perm MUST fail closed.
    right_df.write_parquet(sd_dir / "sg_perm.parquet")
    with pytest.raises(RuntimeError, match="possible sg_right substitution"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    # 2. Distinct permuted scores pass (>95% different).
    perm_df = right_df.with_columns((pl.col("sdelta_score") + 0.5).alias("sdelta_score"))
    perm_df.write_parquet(sd_dir / "sg_perm.parquet")
    prov = mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)
    assert prov["sdelta_perm_vs_right_diff_frac"] == 1.0
    assert prov["sg_perm_donor_sha256"] == mod._sha256_file(reg_queries)
    assert prov["sidecar_verified"] is False

    # 3. Mismatched sidecar donor SHA-256 MUST fail closed.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": "0" * 64,
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
            }
        )
    )
    with pytest.raises(RuntimeError, match="sg_perm_donor_sha256"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    # 4. Matching sidecar passes and marks sidecar_verified=True.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
            }
        )
    )
    prov_ok = mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)
    assert prov_ok["sidecar_verified"] is True


def test_rescore_heavy_duel_ckpt_sha256_fail_closed(tmp_path: Path) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_a.write_bytes(b"checkpoint-A-bytes")
    ckpt_b.write_bytes(b"checkpoint-B-bytes")

    # 1. Missing sidecar MUST fail closed before loading any model.
    with pytest.raises(RuntimeError, match="missing provenance sidecar"):
        mod.run_rescore_heavy_duel(out_dir, ckpt_path=ckpt_a, prefix="su33_")

    # 2. Write sidecar bound to ckpt_a.
    sha_a = mod._sha256_file(ckpt_a)
    mod._write_specuni_provenance(out_dir, "su33", ckpt_a, sha_a)
    assert mod._verify_specuni_ckpt_provenance(out_dir, "su33", ckpt_a) == sha_a

    # 3. Calling rescore_heavy_duel with a different checkpoint MUST fail closed.
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        mod.run_rescore_heavy_duel(out_dir, ckpt_path=ckpt_b, prefix="su33_")
