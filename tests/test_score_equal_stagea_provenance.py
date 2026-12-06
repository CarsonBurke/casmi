"""Fail-closed provenance tests for scripts/specworld/score_equal_stagea_physics.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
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


def _write_dummy_su_parquets(out_dir: Path, pfx_tag: str, panels: tuple[str, ...]) -> None:
    su_dir = out_dir / f"{pfx_tag}_scores"
    su_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(panels):
        pl.DataFrame(
            {
                "qid": [1],
                "ik14": [f"IK{i:012d}"],
                f"{pfx_tag}_score": [float(i)],
                f"{pfx_tag}_ll_fwd": [float(i)],
                f"{pfx_tag}_r_cross": [0.0],
                f"{pfx_tag}_s_duel": [0.0],
            }
        ).write_parquet(su_dir / f"{p}.parquet")


def test_fresh_score_su31_creates_sidecar_without_preexisting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "fresh_out"
    out_dir.mkdir()
    ckpt = tmp_path / "su33_dummy.pt"
    ckpt.write_bytes(b"fresh-su33-checkpoint-bytes")

    class _DummyCfg:
        denoise_mode = "ABC"

    class _DummyModel:
        def __init__(self, _cfg):
            pass

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def load_state_dict(self, _sd, strict=True):
            assert strict

    class _DummyMC:
        def found(self, s: pl.Series) -> pl.DataFrame:
            return pl.DataFrame({"smiles": s.to_list(), "row": list(range(len(s)))})

    class _DummyGS:
        def __init__(self, _ms, uniq_mc):
            self.frag_off = np.arange(len(uniq_mc) + 1, dtype=np.int64)

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod.torch, "load", lambda *_a, **_kw: {"config": {}, "model": {}})
    monkeypatch.setattr(mod, "SpecUniConfig", lambda **_kw: _DummyCfg())
    monkeypatch.setattr(mod, "SpecUni", _DummyModel)
    monkeypatch.setattr(mod, "mol_cache", lambda *_a, **_kw: _DummyMC())
    monkeypatch.setattr(mod, "MolStore", lambda mc: mc)
    monkeypatch.setattr(mod, "GatheredStore", _DummyGS)
    monkeypatch.setattr(
        mod,
        "_load_stagea_candidates",
        lambda _p: pl.DataFrame({"qid": [1], "ik14": ["AAAAAAAAAAAAAA"], "smiles": ["C"]}),
    )
    monkeypatch.setattr(
        mod,
        "_load_panel_queries_and_spectra",
        lambda _p: (pl.DataFrame({"qid": [1], "spectra": [[0]]}), tmp_path),
    )
    monkeypatch.setattr(
        mod,
        "score_specuni_panel",
        lambda _m, _q, cdf, *_a, **_kw: cdf.select("qid", "ik14").with_columns(
            pl.lit(1.0).alias("specuni_score"),
            pl.lit(0.5).alias("specuni_ll_fwd"),
            pl.lit(0.5).alias("specuni_r_cross"),
            pl.lit(0.0).alias("specuni_s_duel"),
        ),
    )

    assert not (out_dir / "su33_provenance.json").exists()
    rep = mod.run_score_su31(out_dir, ckpt_path=ckpt, prefix="su33_")
    prov_path = out_dir / "su33_provenance.json"
    assert prov_path.is_file()
    prov = json.loads(prov_path.read_text())
    expected_sha = mod._sha256_file(ckpt)
    assert rep["specuni_ckpt_sha256"] == expected_sha
    assert prov["specuni_ckpt_sha256"] == expected_sha
    assert set(prov["parquet_sha256"].keys()) == set(mod.PANELS)
    for p in mod.PANELS:
        assert prov["parquet_sha256"][p] == mod._sha256_file(out_dir / "su33_scores" / f"{p}.parquet")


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
    perm_df = right_df.with_columns((pl.col("sdelta_score") + 0.5).alias("sdelta_score"))
    right_df.write_parquet(sd_dir / "sg_right.parquet")
    perm_df.write_parquet(sd_dir / "sg_perm.parquet")

    # 1. Missing sdelta_provenance.json MUST fail closed (never fail open).
    with pytest.raises(RuntimeError, match="missing sdelta provenance sidecar"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    # 2. Sidecar missing sg_perm_parquet_sha256 MUST fail closed.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps({"sg_perm_donor_sha256": mod._sha256_file(reg_queries)})
    )
    with pytest.raises(RuntimeError, match="missing required"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    packed_dir = tmp_path / "sdelta_packed" / "sg_perm"
    packed_dir.mkdir(parents=True)
    np.save(packed_dir / "x.npy", np.zeros((2, 8, 44), dtype=np.float16))
    np.save(packed_dir / "valid.npy", np.ones((2, 8), dtype=np.bool_))
    pl.DataFrame({"qid": [1, 2], "ik14": ["A", "B"]}).write_parquet(packed_dir / "meta.parquet")
    mod._write_sdelta_packed_provenance(packed_dir, reg_queries)
    valid_packed_prov = json.loads((packed_dir / "packed_provenance.json").read_text())

    # 3. Mismatched sidecar donor SHA-256 MUST fail closed.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": "0" * 64,
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
                "sg_perm_packed_provenance": valid_packed_prov,
            }
        )
    )
    with pytest.raises(RuntimeError, match="sg_perm_donor_sha256"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    # 4. Matching sidecar + distinct permuted scores passes with sidecar_verified=True.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
                "sg_perm_packed_provenance": valid_packed_prov,
            }
        )
    )
    prov_ok = mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)
    assert prov_ok["sidecar_verified"] is True
    assert prov_ok["sdelta_perm_vs_right_diff_frac"] == 1.0

    # 5. Silent substitution of sg_right into sg_perm MUST fail closed even if sidecar matches.
    right_df.write_parquet(sd_dir / "sg_perm.parquet")
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
                "sg_perm_packed_provenance": valid_packed_prov,
            }
        )
    )
    with pytest.raises(RuntimeError, match="possible sg_right substitution"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)


def test_rescore_heavy_duel_ckpt_sha256_fail_closed(tmp_path: Path) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    _write_dummy_su_parquets(out_dir, "su33", mod.PANELS)
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_a.write_bytes(b"checkpoint-A-bytes")
    ckpt_b.write_bytes(b"checkpoint-B-bytes")

    # 1. Missing sidecar MUST fail closed before loading any model.
    with pytest.raises(RuntimeError, match="missing provenance sidecar"):
        mod.run_rescore_heavy_duel(out_dir, ckpt_path=ckpt_a, prefix="su33_")

    # 2. Write sidecar bound to ckpt_a + all 5 parquets.
    sha_a = mod._sha256_file(ckpt_a)
    mod._write_specuni_provenance(out_dir, "su33", ckpt_a, sha_a)
    assert mod._verify_specuni_ckpt_provenance(out_dir, "su33", ckpt_a) == sha_a

    # 3. Calling rescore_heavy_duel with a different checkpoint MUST fail closed.
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        mod.run_rescore_heavy_duel(out_dir, ckpt_path=ckpt_b, prefix="su33_")


def test_rescore_heavy_duel_parquet_sha256_fail_closed(tmp_path: Path) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    _write_dummy_su_parquets(out_dir, "su33", mod.PANELS)
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_a.write_bytes(b"checkpoint-A-bytes")

    sha_a = mod._sha256_file(ckpt_a)
    mod._write_specuni_provenance(out_dir, "su33", ckpt_a, sha_a)

    # Mutate one scored parquet after provenance was written -> MUST fail closed!
    pl.DataFrame(
        {
            "qid": [1],
            "ik14": ["TAMPERED000000"],
            "su33_score": [99.0],
            "su33_ll_fwd": [99.0],
            "su33_r_cross": [0.0],
            "su33_s_duel": [0.0],
        }
    ).write_parquet(out_dir / "su33_scores" / "sg_perm.parquet")

    with pytest.raises(RuntimeError, match="parquet SHA-256 mismatch for sg_perm"):
        mod.run_rescore_heavy_duel(out_dir, ckpt_path=ckpt_a, prefix="su33_")


def test_merge_fails_closed_on_missing_or_stale_specuni_sidecar(tmp_path: Path) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "merge_out"
    out_dir.mkdir()
    _write_dummy_su_parquets(out_dir, "su33", mod.PANELS)
    ckpt = tmp_path / "su33.pt"
    ckpt.write_bytes(b"su33-bytes")

    # 1. Missing su33_provenance.json MUST fail closed before reading/publishing scores.
    with pytest.raises(RuntimeError, match="missing provenance sidecar"):
        mod.run_merge_and_verify(out_dir, prefix="su33_")

    # 2. Write valid sidecar, then mutate w1.parquet -> MUST fail closed on stale hash.
    mod._write_specuni_provenance(out_dir, "su33", ckpt, mod._sha256_file(ckpt))
    pl.DataFrame(
        {
            "qid": [1],
            "ik14": ["STALE000000000"],
            "su33_score": [123.0],
            "su33_ll_fwd": [123.0],
            "su33_r_cross": [0.0],
            "su33_s_duel": [0.0],
        }
    ).write_parquet(out_dir / "su33_scores" / "w1.parquet")

    with pytest.raises(RuntimeError, match="parquet SHA-256 mismatch for w1"):
        mod.run_merge_and_verify(out_dir, prefix="su33_")
    assert not (out_dir / "export" / "w1.parquet").exists()


def test_score_sdelta_verifies_packed_provenance_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "sdelta_out"
    p_dir = out_dir / "sdelta_packed" / "sg_perm"
    p_dir.mkdir(parents=True)
    reg_queries = tmp_path / "queries.parquet"
    pl.DataFrame({"qid": [1, 2, 3]}).write_parquet(reg_queries)
    monkeypatch.setattr(mod, "SG_PERM_QUERIES_PATH", reg_queries)

    np.save(p_dir / "x.npy", np.zeros((2, 8, 44), dtype=np.float16))
    np.save(p_dir / "valid.npy", np.ones((2, 8), dtype=np.bool_))
    pl.DataFrame({"qid": [1, 2], "ik14": ["A", "B"]}).write_parquet(p_dir / "meta.parquet")

    # 1. Missing packed_provenance.json MUST fail closed in run_score_sdelta before loading model.
    with pytest.raises(RuntimeError, match="missing packed provenance sidecar"):
        mod.run_score_sdelta(out_dir, ckpt_path=tmp_path / "unused.pt")

    # 2. Writing packed_provenance.json passes verification.
    mod._write_sdelta_packed_provenance(p_dir, reg_queries)
    prov = mod._verify_sdelta_packed_provenance(p_dir, reg_queries)
    assert prov["sg_perm_donor_sha256"] == mod._sha256_file(reg_queries)

    # 3. Mutating x.npy MUST fail closed in run_score_sdelta.
    np.save(p_dir / "x.npy", np.ones((2, 8, 44), dtype=np.float16))
    with pytest.raises(RuntimeError, match="packed file SHA-256 mismatch for x.npy"):
        mod.run_score_sdelta(out_dir, ckpt_path=tmp_path / "unused.pt")

    # 4. Re-writing packed_provenance.json then changing table_perm/queries.parquet MUST fail closed.
    mod._write_sdelta_packed_provenance(p_dir, reg_queries)
    pl.DataFrame({"qid": [99, 100]}).write_parquet(reg_queries)
    with pytest.raises(RuntimeError, match="packed_provenance sg_perm_donor_sha256"):
        mod.run_score_sdelta(out_dir, ckpt_path=tmp_path / "unused.pt")


def test_sdelta_sg_perm_requires_packed_provenance_fail_closed(tmp_path: Path) -> None:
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
    perm_df = right_df.with_columns((pl.col("sdelta_score") + 0.5).alias("sdelta_score"))
    right_df.write_parquet(sd_dir / "sg_right.parquet")
    perm_df.write_parquet(sd_dir / "sg_perm.parquet")

    # 1. Missing sg_perm_packed_provenance in sdelta_provenance.json MUST fail closed.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
            }
        )
    )
    with pytest.raises(RuntimeError, match="missing required `sg_perm_packed_provenance`"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)

    # 2. Missing x_npy_sha256 inside sg_perm_packed_provenance MUST fail closed.
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
                "sg_perm_packed_provenance": {
                    "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                    "valid_npy_sha256": "b" * 64,
                    "meta_parquet_sha256": "c" * 64,
                },
            }
        )
    )
    with pytest.raises(RuntimeError, match="missing required `x_npy_sha256`"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)


def test_cli_merge_forwards_specuni_ckpt_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module()
    out_dir = tmp_path / "cli_merge"
    out_dir.mkdir()
    _write_dummy_su_parquets(out_dir, "su33", mod.PANELS)
    ckpt_good = tmp_path / "good.pt"
    ckpt_bad = tmp_path / "bad.pt"
    ckpt_good.write_bytes(b"good-ckpt")
    ckpt_bad.write_bytes(b"bad-ckpt")
    mod._write_specuni_provenance(out_dir, "su33", ckpt_good, mod._sha256_file(ckpt_good))

    monkeypatch.setattr(
        mod.sys,
        "argv",
        [
            "score_equal_stagea_physics.py",
            "--stage",
            "merge",
            "--out-dir",
            str(out_dir),
            "--specuni-prefix",
            "su33_",
            "--specuni-ckpt",
            str(ckpt_bad),
        ],
    )
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        mod.main()


def test_sdelta_sg_perm_missing_packed_dir_fails_closed(tmp_path: Path) -> None:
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
    perm_df = right_df.with_columns((pl.col("sdelta_score") + 0.5).alias("sdelta_score"))
    right_df.write_parquet(sd_dir / "sg_right.parquet")
    perm_df.write_parquet(sd_dir / "sg_perm.parquet")

    # Even with a structurally valid sdelta_provenance.json, missing sdelta_packed/sg_perm/ MUST fail closed!
    (sd_dir / "sdelta_provenance.json").write_text(
        json.dumps(
            {
                "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                "sg_perm_parquet_sha256": mod._sha256_file(sd_dir / "sg_perm.parquet"),
                "sg_perm_packed_provenance": {
                    "sg_perm_donor_sha256": mod._sha256_file(reg_queries),
                    "x_npy_sha256": "a" * 64,
                    "valid_npy_sha256": "b" * 64,
                    "meta_parquet_sha256": "c" * 64,
                },
            }
        )
    )
    with pytest.raises(RuntimeError, match="missing packed provenance sidecar"):
        mod._verify_sdelta_sg_perm_provenance(sd_dir, reg_queries)
