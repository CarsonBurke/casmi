"""Tests for the two-tier CASMI release invariant gate and confirmed red-team bug fixes."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.v10_native.release_gate import (
    audit_transitive_casmi_imports,
    check_benchmark_report,
    check_stage_receipt,
    check_staged_dataset,
    check_submission_csv,
)

V106_REAL_RECEIPT = Path(
    "/home/marvin/Documents/repositories/casmi/data/tmp/v106_clean_fusion_20261203/kaggle_out_v2/v10_stage_receipt.json"
)


def _synthetic_v106_receipt() -> dict:
    """Self-contained mirror of the actual v10.6 Kaggle commit receipt defects."""
    return {
        "format": "casmi-v10-stage-v1",
        "wall_s": 1390.64,
        "write_stats": {
            "total_rows": 400,
            "v10_rows": 400,
            "stage_a_fallback_rows": 0,
            "const_fallback_rows": 0,
        },
        "submission": {
            "rows": 400,
            "min_answers": 25,
            "max_answers": 25,
            "duplicate_metric_keys": 0,
            "bytes": 436705,
            "sha256": "deadbeef",
        },
        "decision": {
            "coverage": 1.0,
            "dup_metric_key_qids": 0,
            "hyp_rows": 6395,
            "member_rows": 32005,
            "written_rows": 3195,
            "pi_p10": 0.01,
            "pi_p50": 0.0203,
            "pi_p90": 0.067,
            "p_absent_mean": 0.3493,
            "consensus": {"coverage": 1.0, "nan_count": 0},
        },
        "orthogonal_physics": {
            "enabled": True,
            "w_e2e": 0.2,
            "w_tc": 0.15,
            "w_fwd40": 0.2,
            "tc_use_rag": False,
        },
        "shards": [
            {
                "config": {
                    "orthogonal_physics": {"enabled": True, "w_e2e": 0.2, "w_tc": 0.15, "w_fwd40": 0.2},
                },
                "library_sidecar_s": 42.86,
                "c1_live": {"n_quarantined": 1386, "n_active_c1": 79, "peak_vram_gib": 0.567},
                "specuni": {"has_library_sidecar": True, "coverage": 1.0, "peak_vram_gib": 2.803},
                "orthogonal_physics": {
                    "coverage": 1.0,
                    "nan_count": 0,
                    "peak_vram_gib": 2.945,
                    "engines": {
                        "e2e_tta": {"has_library_sidecar": False, "chunks": 2, "coverage": 1.0, "nan_count": 0},
                        "treecross_tta_norag": {"rag_enabled": False, "coverage": 1.0, "nan_count": 0},
                        "forward_v4_0_tta_bilat": {"coverage": 1.0, "nan_count": 0},
                    },
                },
            },
            {
                "config": {
                    "orthogonal_physics": {"enabled": True, "w_e2e": 0.2, "w_tc": 0.15, "w_fwd40": 0.2},
                },
                "library_sidecar_s": 55.24,
                "c1_live": {"n_quarantined": 592, "n_active_c1": 89, "peak_vram_gib": 0.573},
                "specuni": {"has_library_sidecar": True, "coverage": 1.0, "peak_vram_gib": 2.763},
                "orthogonal_physics": {
                    "coverage": 1.0,
                    "nan_count": 0,
                    "peak_vram_gib": 3.002,
                    "engines": {
                        "e2e_tta": {"has_library_sidecar": False, "chunks": 2, "coverage": 1.0, "nan_count": 0},
                        "treecross_tta_norag": {"rag_enabled": False, "coverage": 1.0, "nan_count": 0},
                        "forward_v4_0_tta_bilat": {"coverage": 1.0, "nan_count": 0},
                    },
                },
            },
        ],
    }


def _clean_prod_receipt() -> dict:
    rec = copy.deepcopy(_synthetic_v106_receipt())
    rec["decision"]["pi_p50"] = 0.205
    rec["decision"]["pi_p10"] = 0.08
    rec["decision"]["pi_p90"] = 0.55
    for sh in rec["shards"]:
        sh["config"]["quarantine"] = False
        sh["c1_live"]["n_quarantined"] = 0
        sh["orthogonal_physics"]["engines"]["e2e_tta"]["has_library_sidecar"] = True
    return rec


def test_retroactive_v106_receipt_catches_all_three_defects() -> None:
    """Gate MUST hard-fail on v10.6 quarantine + dropped E2E RAG and loudly warn on 9.4x pi_p50 collapse."""
    data = json.loads(V106_REAL_RECEIPT.read_text()) if V106_REAL_RECEIPT.is_file() else _synthetic_v106_receipt()
    rep = check_stage_receipt(data, production_mode=True)

    assert not rep.passed
    fail_codes = {f.code for f in rep.hard_fails}
    warn_codes = {w.code for w in rep.warnings}
    assert "PROD_QUARANTINE_VETOED_C1" in fail_codes
    assert "E2E_RAG_SILENTLY_DROPPED" in fail_codes
    assert "CHANNEL_SHIFT_PI_P50" in warn_codes
    assert rep.metrics["n_quarantined_total"] == 1978
    text = rep.format_report()
    assert "HARD FAIL" in text
    assert "9.4x collapse" in text


def test_clean_receipt_passes_and_dev_vs_prod_quarantine_contract() -> None:
    clean = _clean_prod_receipt()
    rep_prod = check_stage_receipt(clean, production_mode=True)
    assert rep_prod.passed
    assert not rep_prod.warnings

    # Dev/eval mode MUST fail if quarantine=False
    rep_dev_bad = check_stage_receipt(clean, production_mode=False)
    assert not rep_dev_bad.passed
    assert any(f.code == "DEV_QUARANTINE_DISABLED" for f in rep_dev_bad.hard_fails)

    # Dev/eval mode passes with quarantine=True (even with non-zero n_quarantined)
    dev_rec = copy.deepcopy(clean)
    for sh in dev_rec["shards"]:
        sh["config"]["quarantine"] = True
        sh["c1_live"]["n_quarantined"] = 3
    rep_dev_ok = check_stage_receipt(dev_rec, production_mode=False)
    assert rep_dev_ok.passed


def test_receipt_structural_hard_fails() -> None:
    rec = _clean_prod_receipt()
    rec["write_stats"]["v10_rows"] = 398
    rec["write_stats"]["stage_a_fallback_rows"] = 2
    rec["shards"][0]["config"]["orthogonal_physics"]["tc_use_rag"] = True
    rec["shards"][0]["orthogonal_physics"]["engines"]["treecross_tta_norag"]["nan_count"] = 1
    rep = check_stage_receipt(
        rec,
        production_mode=True,
        ledger_events=[{"event": "fell_back", "stage": "v10_release"}],
    )
    codes = {f.code for f in rep.hard_fails}
    assert "LEDGER_FALLBACK" in codes
    assert "ROW_COVERAGE_MISMATCH" in codes
    assert "FALLBACK_ROWS_PRESENT" in codes
    assert "TREECROSS_RAG_SILENTLY_DROPPED" in codes
    assert "NONFINITE_SCORES" in codes


def test_benchmark_report_tier2_warnings_without_hard_blocking() -> None:
    """Distribution drops (C3, [M+Na]+) emit loud Tier-2 warnings without brittle Tier-1 hard-blocks."""
    bench = {
        "arms": {
            "v106_like": {
                "w1_oof_vs_v8": {
                    "all": {"arm": 0.710, "base": 0.73912, "ci95": [-0.04, -0.02]},
                    "C1": {"arm": 0.835, "base": 0.82510, "ci95": [0.001, 0.02]},
                    "C2": {"arm": 0.873, "base": 0.85329, "ci95": [0.01, 0.03]},
                    "C3": {"arm": 0.14536, "base": 0.58384, "ci95": [-0.46, -0.41]},
                },
                "w1_c3_diag": {"pi_p50": 0.0203, "hyp_at_1_c3": 0.01},
                "h1_vs_v8": {"arm": 0.625, "base": 0.55219, "ci95": [0.04, 0.10]},
                "np500_vs_v8": {"arm": 0.840, "base": 0.83488, "ci95": [-0.005, 0.015]},
                "np500_strata_vs_v8": {
                    "has_na": {"arm": 0.7746, "base": 0.7960, "ci95": [-0.04, -0.002]},
                },
                "swapguard": {"right_mrr": 0.672, "perm_mrr": 0.105, "median_rho": 0.11, "gate_pass": False},
            }
        }
    }
    rep = check_benchmark_report(bench, arm_name="v106_like")
    assert rep.passed  # Zero Tier-1 structural bugs!
    warn_codes = {w.code for w in rep.warnings}
    assert "CHANNEL_REGRESSION" in warn_codes
    assert "W1_C3_PI_SHIFT" in warn_codes
    assert "SWAPGUARD_DRIFT" in warn_codes

    # Adding a real structural bug (v4_leak_check != 0) MUST hard-fail
    bench["arms"]["v106_like"]["v4_leak_check"] = 2
    rep_leak = check_benchmark_report(bench, arm_name="v106_like")
    assert not rep_leak.passed
    assert any(f.code == "V4_LEAK_VIOLATION" for f in rep_leak.hard_fails)


def test_submission_csv_checker(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("molecule_id,smiles\nm1,CCO\nm2,CCO\n")

    good = tmp_path / "good.csv"
    good.write_text("molecule_id,smiles\nm1,CCO;CCC\nm2,c1ccccc1\n")
    rep_ok = check_submission_csv(good, sample, workers=1)
    assert rep_ok.passed

    bad = tmp_path / "bad.csv"
    # Duplicate tautomer/identical SMILES on m1 + unparseable SMILES on m2
    bad.write_text("molecule_id,smiles\nm1,CCO;OCC\nm2,NOT_A_SMILES\n")
    rep_bad = check_submission_csv(bad, sample, workers=1)
    assert not rep_bad.passed
    codes = {f.code for f in rep_bad.hard_fails}
    assert "SUBMISSION_DUPLICATE_KEYS" in codes
    assert "SUBMISSION_INVALID_SMILES" in codes


def test_staged_dataset_compliance_and_integrity(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "src/casmi").mkdir(parents=True)
    (ds / "src/casmi/__init__.py").write_text("VALUE = 1\n")
    (ds / "scripts/v10_release").mkdir(parents=True)
    (ds / "scripts/v10_release/run_v10_stage.py").write_text("from casmi import VALUE\n")
    pl.DataFrame({"qid": [1], "smiles": ["CCO"]}).write_parquet(ds / "gnps-nist14-matches.parquet")
    (ds / "casmi-v10-release.json").write_text(json.dumps({"zero_nist": True, "zero_pc_sids": True, "quarantine": False}))

    manifest = {}
    for f in sorted(ds.rglob("*")):
        if f.is_file():
            rel = f.relative_to(ds).as_posix()
            manifest[rel] = {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (ds / "casmi-release.json").write_text(json.dumps({"format": "casmi-release-v1", "files": manifest}))

    rep_ok = check_staged_dataset(ds)
    assert rep_ok.passed, rep_ok.format_report()

    # Inject pc_sids column + forbidden NIST20 filename + broken import
    pl.DataFrame({"qid": [1], "pc_sids": [42]}).write_parquet(ds / "nist20_leak.parquet")
    (ds / "scripts/v10_release/run_v10_stage.py").write_text("from casmi import MISSING_SYM\n")
    rep_bad = check_staged_dataset(ds)
    assert not rep_bad.passed
    codes = {f.code for f in rep_bad.hard_fails}
    assert "FORBIDDEN_NIST_FILES" in codes
    assert "FORBIDDEN_PC_SIDS_COLUMNS" in codes
    assert "MANIFEST_FILE_MISMATCH" in codes
    assert "MISSING_TRANSITIVE_IMPORTS" in codes


def test_repo_transitive_imports_clean() -> None:
    repo = Path(__file__).resolve().parents[1]
    missing = audit_transitive_casmi_imports(
        [
            repo / "scripts/v10_release/run_v10_stage.py",
            repo / "scripts/v10_release/verify_release_invariants.py",
        ],
        repo / "src",
    )
    assert missing == []


# ---- Red-team regression tests for P0/P1 bug fixes ----


def test_fix_z_per_group_does_not_poison_finite_rows_on_nan() -> None:
    from casmi.v8_unify.serve_specuni import _z_per_group

    vals = np.array([1.0, 3.0, np.nan, 10.0, 20.0], dtype=np.float64)
    gids = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    z = _z_per_group(vals, gids)
    np.testing.assert_allclose(z[[0, 1]], [-1.0, 1.0], atol=1e-12)
    assert np.isnan(z[2])
    np.testing.assert_allclose(z[[3, 4]], [-1.0, 1.0], atol=1e-12)


def test_fix_formula_recall_nan_sort_and_softmax_and_cap() -> None:
    from casmi.v8_unify.formula_recall import (
        _softmax_logp,
        attach_formula_head_scores,
        select_shelf_with_quotas,
    )

    p = _softmax_logp(np.array([-1.0, np.nan, -3.0]))
    assert np.isfinite(p).all()
    assert p[1] == 0.0
    assert p[0] > p[2] > 0.0
    assert math.isclose(float(p.sum()), 1.0, abs_tol=1e-12)

    p_all_nan = _softmax_logp(np.array([np.nan, np.nan]))
    np.testing.assert_array_equal(p_all_nan, [0.0, 0.0])

    # attach_formula_head_scores must NOT pick NaN over finite duplicate
    sl = pl.DataFrame({"qid": [1], "formula": ["CH4"]})
    fh = pl.DataFrame({"qid": [1, 1], "formula": ["CH4", "CH4"], "fh_logp": [float("nan"), -2.5], "fh_prob": [0.1, 0.8], "fh_rank": [1, 1]})
    att = attach_formula_head_scores(sl, fh)
    assert math.isclose(float(att["fh_logp"][0]), -2.5)

    # select_shelf_with_quotas must NOT promote NaN to Rank #1 and must never exceed top_k
    wide = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "ik14": ["A", "B", "C", "D"],
            "formula": ["CH4", "CH4", "C2H6", "C3H8"],
            "score": [float("nan"), 1.0, 2.0, 3.0],
            "spec": [float("nan"), 5.0, 4.0, 1.0],
        }
    )
    fh_q = pl.DataFrame({"qid": [1, 1], "formula": ["CH4", "C2H6"], "fh_rank": [1, 1]})
    out = select_shelf_with_quotas(
        wide, top_k=2, score_col="score", spectral_col="spec", spectral_quota=1, fh_df=fh_q, fh_top_k=1, fh_quota_per_formula=1
    )
    assert out.height == 2
    assert "A" not in out["ik14"].to_list()


def test_fix_forward_bounds_and_nan_breakdown_safety() -> None:
    from casmi.forward.model import ConditionEncoder, ForwardConfig
    from casmi.forward.physics_v5 import (
        BaseChemCondition,
        PhysicsV5Config,
        _dom_lookup,
        compute_breakdown_features,
    )

    cfg_v5 = PhysicsV5Config(n_adducts=4, d_model=16)
    bc = BaseChemCondition(cfg_v5).eval()
    # Out-of-range adduct_id (99, -1) and mode (5, -2) must NOT raise IndexError
    h = bc(torch.tensor([-1, 99, 2]), torch.tensor([-2, 5, 1]), torch.tensor([200.0, 300.0, 400.0]))
    assert torch.isfinite(h).all()

    tbl = torch.randn(5, 3)
    out_dom = _dom_lookup(tbl, torch.tensor([-1, 0, 99]))
    assert torch.isfinite(out_dom).all()

    # Masked/invalid peak with NaN mz must NOT poison breakdown features (0 * NaN)
    bf = compute_breakdown_features(
        torch.tensor([100.0, float("nan")]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([True, False]),
        torch.tensor([0, 0]),
        torch.tensor([200.0]),
        torch.tensor([1]),
    )
    assert torch.isfinite(bf).all()

    ce_enc = ConditionEncoder(ForwardConfig(d_model=16, n_adducts=4, library=True)).eval()
    out_ce = ce_enc(
        torch.tensor([-1, 99]),
        torch.tensor([-1, 99]),
        torch.tensor([-1, 99]),
        torch.tensor([-1, 99]),
        torch.tensor([[20.0, float("nan")], [0.0, float("nan")]]),
        torch.tensor([200.0, 300.0]),
    )
    assert torch.isfinite(out_ce).all()


def test_fix_specuni_ce_zero_tta_and_max_lib_sim_masking() -> None:
    from casmi.isoformer.library import LibraryEvidence
    from casmi.specuni.model import SpecUni
    from casmi.specuni.tta import _transform_ce_nuisance

    ce_zero = torch.tensor([[0.0, math.nan]], dtype=torch.float32)
    ce_nan = torch.tensor([[math.nan, math.nan]], dtype=torch.float32)
    valid = torch.tensor([True])
    t_zero = _transform_ce_nuisance(ce_zero, valid, fill_nan=30.0, shift=10.0)
    t_nan = _transform_ce_nuisance(ce_nan, valid, fill_nan=30.0, shift=10.0)
    torch.testing.assert_close(t_zero, t_nan, equal_nan=True)
    assert float(t_zero[0, 0]) == 30.0

    # R == 0 donor tensor must not crash amax, and invalid/padded donors must be masked out
    cand_valid = torch.tensor([[True, True]])
    ev_empty = LibraryEvidence(
        donor=torch.zeros((1, 0, 4)),
        pair=torch.zeros((1, 2, 0, 4)),
        same_key=torch.zeros((1, 2, 0), dtype=torch.bool),
        peak=torch.zeros((1, 4, 0, 4)),
        peak_valid=torch.zeros((1, 4, 0), dtype=torch.bool),
        direct=torch.zeros((1, 4, 0), dtype=torch.bool),
        donor_valid=torch.zeros((1, 0), dtype=torch.bool),
    )
    assert SpecUni._max_valid_lib_sim(ev_empty, cand_valid) is None

    donor = torch.tensor([[[0.25, 0, 0, 0], [0.99, 0, 0, 0]]], dtype=torch.float32)
    d_valid = torch.tensor([[True, False]])
    ev_masked = LibraryEvidence(
        donor=donor,
        pair=torch.zeros((1, 2, 2, 4)),
        same_key=torch.zeros((1, 2, 2), dtype=torch.bool),
        peak=torch.zeros((1, 4, 2, 4)),
        peak_valid=torch.zeros((1, 4, 2), dtype=torch.bool),
        direct=torch.zeros((1, 4, 2), dtype=torch.bool),
        donor_valid=d_valid,
    )
    sim = SpecUni._max_valid_lib_sim(ev_masked, cand_valid)
    assert sim is not None and math.isclose(float(sim[0]), 0.25, abs_tol=1e-6)


def test_fix_treecross_scan_energy_and_formula_mask() -> None:
    from casmi.treecross.data import _scan_energy_features
    from casmi.treecross.model import _formula_group_mask
    from casmi.treecross.tta import _recompute_scan_energy

    mz_np = np.array([100.0, 150.0, 200.0, 300.0], dtype=np.float64)
    w_np = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    ref = _scan_energy_features(mz_np, w_np, 300.0)
    got = _recompute_scan_energy(
        torch.from_numpy(mz_np[None, :]).float(),
        torch.full((1, 4), 300.0, dtype=torch.float32),
        torch.from_numpy(w_np[None, :]).float(),
        torch.ones((1, 4), dtype=torch.bool),
        torch.zeros((1, 4), dtype=torch.long),
        torch.ones((1, 1), dtype=torch.bool),
        grass_schema=False,
    )[0, 0].numpy()
    np.testing.assert_allclose(got, ref, atol=1e-5)

    # Unknown formula_id == -1 must NOT group unrelated candidates as same-formula peers
    cv = torch.tensor([[True, True, True]])
    fids = torch.tensor([[-1, -1, 0]])
    peers = _formula_group_mask(cv, fids)
    assert not bool(peers[0, 0, 1])
    assert not bool(peers[0, 1, 0])
    assert bool(peers[0, 2, 2])


def test_fix_c1_sidecar_nan_sort_and_carrier_bounds() -> None:
    from casmi.isoformer.c1_sidecar import C1CandidateStore

    df = pl.DataFrame(
        {
            "qid": [1, 1],
            "row": [0, 0],
            "c1_logit": [float("nan"), 3.0],
            "c1_prob": [float("nan"), 0.92],
            "c1_max_n_matched": [5, 5],
            "c1_compat_pol_match_frac": [0.5, 0.8],
        }
    )
    st = C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=0.8)
    assert math.isclose(float(st.feats[0, 1]), 0.92, abs_tol=1e-5)
    assert float(st.feats[0, 4]) == 1.0


def test_fix_v10_native_treecross_rag_wiring_no_bad_constructor() -> None:
    src = (Path(__file__).resolve().parents[1] / "src/casmi/v10_native/serve.py").read_text()
    assert "LibrarySidecar(check_unsealed(" not in src
    assert "LibrarySidecar.open(" in src
    assert "c1_store=active_c1," in src
