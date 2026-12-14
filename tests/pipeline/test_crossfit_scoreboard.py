from __future__ import annotations

import importlib.util
from pathlib import Path

import polars as pl

from casmi.pipeline.crossfit import ROOT


def _load_scoreboard():
    spec = importlib.util.spec_from_file_location("scoreboard_cli", ROOT / "scripts/crossfit/scoreboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_path_prefers_existing_relative_path(tmp_path, monkeypatch):
    mod = _load_scoreboard()
    f = tmp_path / "arm__class.parquet"
    f.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    got = mod._resolve_path("arm__class.parquet")
    assert Path(got) == f.resolve()


def test_audit_issued_files_flags_duplicate_keys_and_low_coverage(tmp_path):
    mod = _load_scoreboard()
    p_cls = tmp_path / "sys__class.parquet"
    p_all = tmp_path / "sys__all.parquet"
    pl.DataFrame({
        "molecule_id": ["m0", "m0", "m1"],
        "rank": pl.Series([0, 1, 0], dtype=pl.Int32),
        "key": ["K0", "K0", "K1"],
    }).write_parquet(p_cls)
    pl.DataFrame({
        "molecule_id": ["m0"],
        "rank": pl.Series([0], dtype=pl.Int32),
        "key": ["K0"],
    }).write_parquet(p_all)
    flags = mod.audit_issued_files(
        {"panel_issued": {"class": str(p_cls), "all": str(p_all)}},
        {"m0", "m1", "m2", "m3"},
    )
    assert any(f.startswith("class:dup_keys=1") for f in flags)
    assert any(f.startswith("class:cov=0.50") for f in flags)
    assert any(f.startswith("all:cov=0.25") for f in flags)


def test_audit_issued_files_flags_identical_class_and_all_arms(tmp_path):
    mod = _load_scoreboard()
    p_cls = tmp_path / "sys__class.parquet"
    p_all = tmp_path / "sys__all.parquet"
    df = pl.DataFrame({"molecule_id": ["m0", "m1"], "rank": pl.Series([0, 0], dtype=pl.Int32), "key": ["K0", "K1"]})
    df.write_parquet(p_cls)
    df.write_parquet(p_all)
    flags = mod.audit_issued_files({"panel_issued": {"class": str(p_cls), "all": str(p_all)}}, {"m0", "m1"})
    assert "class_eq_all" in flags
