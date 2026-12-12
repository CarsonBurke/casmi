"""Unit & contract tests for SpecMaster-ZeroLGBM-Issuer v1 and Morgan big-endian parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.chem import pack_morgan
from casmi.specworld.specmaster_issuer import (
    SpecMasterIssuerConfig,
    SpecMasterZeroLGBMIssuer,
    SpecMasterZeroLGBMIssuerNet,
    assert_clean_feature_names,
    assert_no_lightgbm_loaded,
    extract_specmaster_features,
)


def _make_synthetic_slate(*, seed: int = 7, include_poison: bool = True) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for qid in (101, 102, 103):
        for j in range(8):
            is_db = j < 6
            is_p2 = j >= 6
            rows.append(
                {
                    "qid": qid,
                    "metric_key": f"MK_{qid}_{j // 2 if j == 5 else j}",  # intentional duplicate at j=5 == j=2
                    "ik14": f"IK{qid:03d}00000000{j:02d}",
                    "smiles": "CCO" if j % 2 == 0 else "CCC",
                    "formula": "C10H14O2" if j < 4 else "C10H16O",
                    "is_db": is_db,
                    "is_stagea": not is_p2,
                    "is_wri_stagea": False,
                    "is_edit_stagea": False,
                    "is_pass2_c3": is_p2,
                    "is_gc_v3": is_p2,
                    "is_multi_route": j == 0,
                    "fwd6_lce_bilat": float(rng.normal(0.0, 2.0)),
                    "fwd6_explained": float(rng.uniform(0.3, 0.95)),
                    "e2e_score": float(rng.normal(1.0, 2.5)),
                    "e2e_v2_score": float(rng.normal(1.5, 2.0)),
                    "s1u_v5": float(rng.normal(18.0, 2.0)),
                    "fh_logp": float(rng.normal(-1.0, 0.5)),
                    "fh_prob": float(rng.uniform(0.1, 0.9)),
                    "fh_rank": float(1 + (j % 3)),
                    "abs_ppm": float(rng.uniform(0.2, 4.0)),
                    "ana_lib_max": float(rng.uniform(0.1, 0.85)),
                    "ana_lib_cos_tan": float(rng.uniform(0.1, 0.85)),
                    "ana_uni_max": float(rng.uniform(0.1, 0.85)),
                    "c1_prob": 0.92 if (qid == 101 and j == 0) else 0.15,
                    "c1_max_n_matched": 4.0 if (qid == 101 and j == 0) else 1.0,
                    "c1_verified": bool(qid == 101 and j == 0),
                    "q": float(rng.normal(-5.0, 3.0)),
                    "pmi": float(rng.normal(1.0, 2.0)),
                    "prior": float(rng.normal(-6.0, 2.0)),
                    "pc_literature": float(rng.uniform(0.0, 50.0)) if is_db else 0.0,
                    "pc_synonyms": float(rng.uniform(0.0, 40.0)) if is_db else 0.0,
                    "pc_patents": float(rng.uniform(0.0, 20.0)) if is_db else 0.0,
                    "pc_n_cids": float(rng.uniform(1.0, 10.0)) if is_db else 0.0,
                    "coconut_organisms": float(rng.uniform(0.0, 5.0)) if is_db else 0.0,
                    "lotus_organisms": float(rng.uniform(0.0, 5.0)) if is_db else 0.0,
                    "in_coconut": bool(is_db and j % 2 == 0),
                    "in_lotus": bool(is_db and j % 3 == 0),
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "np_likeness": float(rng.normal(0.5, 1.0)),
                    "n_routes": float(1 + (j % 2)),
                    "guided_flag": 0.0,
                    # Scrapped / poison columns that MUST NEVER enter slim features!
                    **(
                        {
                            "s2": float(rng.normal(0.0, 5.0)),
                            "base_score": float(rng.normal(0.0, 5.0)),
                            "u_member": float(rng.normal(0.0, 5.0)),
                            "release": float(rng.normal(0.0, 5.0)),
                            "pc_sids": float(rng.uniform(10.0, 5000.0)),
                            "in_library": bool(j == 0),
                            "fwd5_lce_bilat": float(rng.normal(0.0, 3.0)),
                            "fwd45_tta_ll": float(rng.normal(0.0, 3.0)),
                            "tc_v3_norag": float(rng.normal(0.0, 3.0)),
                            "tc_rag": float(rng.normal(0.0, 3.0)),
                            "su29_norag": float(rng.normal(0.0, 3.0)),
                            "e2e_p_absent": float(rng.uniform(0.0, 1.0)),
                        }
                        if include_poison
                        else {}
                    ),
                }
            )
    return pl.DataFrame(rows)


def test_x_phys_zero_ulp_invariance_to_legacy_and_priors() -> None:
    """`x_phys` MUST be 0.0 ULP invariant to legacy ranks, priors, C1, analogs, and scrapped engines."""
    df_a = _make_synthetic_slate(seed=11, include_poison=True)
    df_b = df_a.with_columns(
        (pl.col("s2") * -7.0 + 99.0).alias("s2"),
        (pl.col("base_score") * -3.0 + 42.0).alias("base_score"),
        (pl.col("u_member") + 100.0).alias("u_member"),
        (pl.col("release") - 50.0).alias("release"),
        (pl.col("pc_sids") * 100.0).alias("pc_sids"),
        (~pl.col("in_library")).alias("in_library"),
        (pl.col("pc_synonyms") * 0.0 + 999.0).alias("pc_synonyms"),
        (pl.col("pc_literature") * 0.0 + 888.0).alias("pc_literature"),
        (pl.col("pc_n_cids") * 0.0 + 777.0).alias("pc_n_cids"),
        (pl.col("q") * -10.0).alias("q"),
        (pl.col("ana_lib_max") * 0.0).alias("ana_lib_max"),
        (pl.col("c1_prob") * 0.0).alias("c1_prob"),
        (pl.col("fwd5_lce_bilat") * -9.0).alias("fwd5_lce_bilat"),
        (pl.col("fwd45_tta_ll") * -9.0).alias("fwd45_tta_ll"),
        (pl.col("tc_v3_norag") * -9.0).alias("tc_v3_norag"),
        (pl.col("su29_norag") * -9.0).alias("su29_norag"),
        (pl.col("e2e_p_absent") * 0.0 + 1.0).alias("e2e_p_absent"),
    )
    pa = extract_specmaster_features(df_a, slim_engines=True)
    pb = extract_specmaster_features(df_b, slim_engines=True)
    np.testing.assert_array_equal(pa.x_phys, pb.x_phys)


def test_zero_in_library_zero_pcsids_and_slim_engine_guards() -> None:
    """Guard MUST reject `in_library`, `pc_sids`, `s2`, and scrapped slim engines."""
    df = _make_synthetic_slate(seed=13, include_poison=True)
    p = extract_specmaster_features(df, slim_engines=True)
    all_names = list(p.phys_feat_names) + list(p.spec_aux_feat_names) + list(p.prior_feat_names)
    assert_clean_feature_names(all_names, slim_engines=True)
    for forbidden in ("pc_sids", "in_library", "base_score", "fwd5", "fwd45", "tc_v3", "tc_rag", "su29", "e2e_p_absent"):
        assert not any(forbidden in c for c in all_names), f"Unexpected forbidden feature matching {forbidden!r}"
    assert not any(c == "s2" or c.startswith("s2_") or c.endswith("_s2") for c in all_names)

    with pytest.raises(ValueError, match="Forbidden legacy/leak"):
        assert_clean_feature_names(["fwd6_lce__z", "pc_sids"])
    with pytest.raises(ValueError, match="Forbidden legacy/leak"):
        assert_clean_feature_names(["fwd6_lce__z", "in_library"])
    with pytest.raises(ValueError, match="Scrapped engine"):
        assert_clean_feature_names(["fwd5_lce_bilat__z"], slim_engines=True)


def test_morgan_big_endian_parity_with_pack_morgan() -> None:
    """Verify `np.packbits(..., bitorder='big').view(np.uint64)` matches `casmi.chem.pack_morgan` bit-for-bit."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # ibuprofen
    ]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        assert mol is not None
        bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        on_idx = np.flatnonzero(bits).astype(np.int32)
        off = np.array([0, len(on_idx)], dtype=np.int64)
        ref = pack_morgan(on_idx, off, np.array([0], dtype=np.int64))[0]
        got_big = np.packbits(bits, bitorder="big").view(np.uint64)
        got_little = np.packbits(bits, bitorder="little").view(np.uint64)
        np.testing.assert_array_equal(got_big, ref)
        assert not np.array_equal(got_little, ref)


def test_hard_eligibility_mask_canonical_dedupe_and_c1_promotion() -> None:
    """Verify canonical `metric_key` dedupe before cap, C1 promotion, and hard `p2_eligible` mask."""
    df = _make_synthetic_slate(seed=17, include_poison=False)
    p = extract_specmaster_features(df, slim_engines=True)
    cfg = SpecMasterIssuerConfig(
        d_phys=p.x_phys.shape[2],
        d_spec_aux=p.x_spec_aux.shape[2],
        d_prior=p.x_prior.shape[2],
        d_model=32,
        n_heads=2,
        n_phys_layers=1,
        n_aux_layers=1,
        n_prior_layers=1,
        slim_engines=True,
        abs_val_idx=p.abs_val_idx,
        abs_msk_idx=p.abs_msk_idx,
        phys_cons_idx=p.phys_cons_idx,
        c1_hc_aux_idx=p.c1_hc_aux_idx,
    )
    torch.manual_seed(0)
    issuer = SpecMasterZeroLGBMIssuer(cfg, [SpecMasterZeroLGBMIssuerNet(cfg)])
    # Strict threshold: block Pass-2 everywhere when open-support & margin thresholds are impossible
    iss_strict, qs_strict, _, aud_strict = issuer.issue_top25(
        df, k=25, device="cpu", enforce_no_lightgbm=False, p2_open_thr=1.1, p2_phys_margin_thr=99.0
    )
    assert aud_strict["p2_eligible_queries"] == 0
    assert aud_strict["p2_entered_top25_rows"] == 0
    assert not iss_strict["is_pass2"].any()
    # qid 101 has verified C1 >= 0.85 with 4 peaks -> MUST be promoted to Rank 1
    q101_r1 = iss_strict.filter((pl.col("qid") == 101) & (pl.col("rank") == 1))
    assert q101_r1.height == 1 and bool(q101_r1["c1_promoted"][0]) is True
    # Canonical dedupe: every (qid, metric_key) appears at most once!
    assert iss_strict.height == iss_strict.unique(["qid", "metric_key"]).height
    assert qs_strict.height == 3


def test_cold_subprocess_lightgbm_blocked(tmp_path: Path) -> None:
    """Verify `SpecMasterZeroLGBMIssuer` runs cold with `sys.modules['lightgbm'] = None` and 0 NaNs."""
    df = _make_synthetic_slate(seed=23, include_poison=False)
    p = extract_specmaster_features(df, slim_engines=True)
    cfg = SpecMasterIssuerConfig(
        d_phys=p.x_phys.shape[2],
        d_spec_aux=p.x_spec_aux.shape[2],
        d_prior=p.x_prior.shape[2],
        d_model=32,
        n_heads=2,
        n_phys_layers=1,
        n_aux_layers=1,
        n_prior_layers=1,
        slim_engines=True,
        abs_val_idx=p.abs_val_idx,
        abs_msk_idx=p.abs_msk_idx,
        phys_cons_idx=p.phys_cons_idx,
        c1_hc_aux_idx=p.c1_hc_aux_idx,
    )
    ckpt = tmp_path / "sm.pt"
    sl_p = tmp_path / "slate.parquet"
    SpecMasterZeroLGBMIssuer(cfg, [SpecMasterZeroLGBMIssuerNet(cfg)]).save(ckpt)
    df.write_parquet(sl_p)

    code = (
        "import sys, json, numpy as np, polars as pl; "
        "sys.modules['lightgbm'] = None; "
        "from pathlib import Path; "
        "from casmi.specworld.specmaster_issuer import SpecMasterZeroLGBMIssuer, assert_no_lightgbm_loaded; "
        "assert_no_lightgbm_loaded('test'); "
        f"iss = SpecMasterZeroLGBMIssuer.load(Path({str(ckpt)!r}), device='cpu'); "
        f"df = pl.read_parquet({str(sl_p)!r}); "
        "out, qs, sc, aud = iss.issue_top25(df, k=25, device='cpu', enforce_no_lightgbm=True); "
        "assert int(np.isnan(sc).sum()) == 0; "
        "assert_no_lightgbm_loaded('test_end'); "
        "print(json.dumps({'n_out': out.height, 'n_q': qs.height, 'c1': aud['c1_promoted_queries']}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["n_q"] == 3
    assert res["c1"] == 1
    assert_no_lightgbm_loaded("post_subproc_check")
