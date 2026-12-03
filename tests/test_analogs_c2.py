"""Unit tests for `C2-SpecEmbed-404k` (`casmi.analogs_c2`)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.analogs_c2 import (
    _aggregate_donor_tanimoto,
    merge_se_flash_donors,
    score_c2_tanimoto,
)
from casmi.chem import morgan_fingerprints


def test_withhold_own_masks_exact_self_match() -> None:
    """When `withhold_own=True`, a candidate sharing a donor's `metric_key` must NOT self-match (T=1.0)."""
    slate = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "smiles": ["c1ccccc1O", "Cc1ccccc1O", "CCCCCCCC"],
            "metric_key": ["KEY_A", "KEY_B", "KEY_C"],
        }
    )
    donors = pl.DataFrame(
        {
            "qid": [1, 1],
            "key": ["KEY_A", "KEY_D"],
            "mol_id": [10, 20],
            "sim": [0.90, 0.50],
            "smiles": ["c1ccccc1O", "CCc1ccccc1O"],
        }
    )
    c_fp = morgan_fingerprints(slate["smiles"].to_list())
    d_fp = morgan_fingerprints(donors["smiles"].to_list())

    q_raw, s1_raw, tel_raw = score_c2_tanimoto(
        slate, donors, agg="max_st", withhold_own=False, cand_fp_override=c_fp, donor_fp_override=d_fp
    )
    q_wo, s1_wo, tel_wo = score_c2_tanimoto(
        slate, donors, agg="max_st", withhold_own=True, cand_fp_override=c_fp, donor_fp_override=d_fp
    )

    assert tel_raw["self_masked_rows"] == 0
    assert tel_wo["self_masked_rows"] == 1
    # Raw allows self-match: KEY_A gets 0.90 * 1.0 = 0.90
    assert q_raw[0] == pytest.approx(0.90, abs=1e-6)
    # Withhold_own masks KEY_A donor for candidate KEY_A, scoring only against KEY_D (sim=0.50, T<1.0)
    assert q_wo[0] < 0.50
    # Other candidates unaffected
    assert q_wo[1] == pytest.approx(q_raw[1], abs=1e-12)
    assert q_wo[2] == pytest.approx(q_raw[2], abs=1e-12)
    # Query-level s1 stays identical
    np.testing.assert_allclose(s1_wo, s1_raw)


def test_withhold_own_single_donor_returns_nan_for_self() -> None:
    """If the only donor for a query is the candidate itself, `withhold_own=True` returns NaN."""
    slate = pl.DataFrame({"qid": [1, 1], "smiles": ["CCO", "CCCO"], "metric_key": ["K1", "K2"]})
    donors = pl.DataFrame({"qid": [1], "key": ["K1"], "mol_id": [1], "sim": [0.8], "smiles": ["CCO"]})
    c_fp = morgan_fingerprints(slate["smiles"].to_list())
    d_fp = morgan_fingerprints(donors["smiles"].to_list())

    q_wo, _, _ = score_c2_tanimoto(
        slate, donors, agg="max_st", withhold_own=True, cand_fp_override=c_fp, donor_fp_override=d_fp
    )
    assert np.isnan(q_wo[0])
    assert np.isfinite(q_wo[1])


def test_merge_se_flash_donors_dedup_and_scale() -> None:
    se = pl.DataFrame(
        {"qid": [1, 1], "key": ["K1", "K2"], "mol_id": [1, 2], "sim": [0.70, 0.40], "smiles": ["CCO", "CCCO"]}
    )
    fl = pl.DataFrame(
        {"qid": [1, 1], "key": ["K2", "K3"], "mol_id": [2, 3], "sim": [0.80, 0.60], "smiles": ["CCCO", "CCCCO"]}
    )
    merged = merge_se_flash_donors(se, fl, se_top=10, fl_top=10, flash_scale=0.85)
    assert merged.height == 3
    assert set(merged["key"].to_list()) == {"K1", "K2", "K3"}
    # K2 gets max(0.40, 0.80 * 0.85 = 0.68) = 0.68
    k2_sim = merged.filter(pl.col("key") == "K2")["sim"].item()
    assert k2_sim == pytest.approx(0.68, abs=1e-6)


@pytest.mark.parametrize("agg", ["max_st", "wmean_p4", "wmean_sm", "lse", "blend"])
def test_aggregations_monotone_and_finite(agg: str) -> None:
    t = np.array([[0.9, 0.2, 0.1], [0.1, 0.1, 0.1]], dtype=np.float64)
    s = np.array([0.8, 0.4, 0.2], dtype=np.float64)
    sc = _aggregate_donor_tanimoto(t, s, agg=agg)
    assert np.isfinite(sc).all()
    assert sc[0] > sc[1]


def test_swapguard_permuted_donors_break_true_ranking() -> None:
    """Scoring candidates against unrelated permuted donors must drop true-candidate advantage."""
    # Query 1 is aromatic phenols; Query 2 is aliphatic amines
    slate = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "smiles": ["c1ccccc1O", "CCCCCCCCN", "CCCCCCCCN", "c1ccccc1O"],
            "metric_key": ["K_PH", "K_AM", "K_AM", "K_PH"],
        }
    )
    donors_right = pl.DataFrame(
        {
            "qid": [1, 2],
            "key": ["D_PH", "D_AM"],
            "mol_id": [1, 2],
            "sim": [0.85, 0.85],
            "smiles": ["Cc1ccccc1O", "CCCCCCCN"],
        }
    )
    donors_perm = donors_right.with_columns(pl.Series("qid", [2, 1], dtype=pl.Int64))
    c_fp = morgan_fingerprints(slate["smiles"].to_list())
    dr_fp = morgan_fingerprints(donors_right["smiles"].to_list())
    dp_fp = morgan_fingerprints(donors_perm.sort(["qid", "sim"], descending=[False, True])["smiles"].to_list())

    q_right, _, _ = score_c2_tanimoto(slate, donors_right, agg="max_st", cand_fp_override=c_fp, donor_fp_override=dr_fp)
    q_perm, _, _ = score_c2_tanimoto(slate, donors_perm, agg="max_st", cand_fp_override=c_fp, donor_fp_override=dp_fp)

    # Right donors put true candidate first on both queries
    assert q_right[0] > q_right[1]
    assert q_right[2] > q_right[3]
    # Permuted donors invert both queries
    assert q_perm[0] < q_perm[1]
    assert q_perm[2] < q_perm[3]


def test_hinge_t_min_zeroes_unrelated_background_hubness() -> None:
    """`t_min=0.30` zeroes out weak unrelated background Tanimoto while preserving real analogs."""
    t = np.array([[0.75, 0.20], [0.22, 0.18]], dtype=np.float64)
    s = np.array([0.80, 0.60], dtype=np.float64)
    sc = _aggregate_donor_tanimoto(t, s, agg="max_st", t_min=0.30)
    assert sc[0] == pytest.approx(0.80 * (0.75 - 0.30), abs=1e-12)
    assert sc[1] == pytest.approx(0.0, abs=1e-12)


def test_v10_native_allocate_with_ana_tan_gate_and_invariance() -> None:
    """`allocate_v10_native_slots` applies gated `ana_tan` cleanly and stays finite & zero-dup."""
    from casmi.v10_native.serve import V10NativeDecisionParams, allocate_v10_native_slots

    smiles = [
        "C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CO", "CCO", "CCCO", "CCCCO",
        "CN", "CCN", "CCCN", "CCCCN", "CC=O", "CCC=O", "CC(=O)O", "CCC(=O)O",
        "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "Fc1ccccc1",
        "Clc1ccccc1", "Brc1ccccc1",
    ]
    n = len(smiles)
    df = pl.DataFrame(
        {
            "qid": [1] * n,
            "ik14": [f"IK01{i:010d}" for i in range(n)],
            "smiles": smiles,
            "written": [False] * n,
            "member": [True] * n,
            "generated": [False] * n,
            "q": [-10.0 - 0.1 * i for i in range(n)],
            "prior": [-12.0] * n,
            "f0": [-2.0] * n,
            "specuni_rag": [2.0 - 0.05 * i for i in range(n)],
            "specuni_p_absent": [0.10] * n,
        }
    )
    sc_base, _, km, _ = allocate_v10_native_slots(df, workers=1)
    # Adding ana_tan with w_ana_tan=0.0 is bit-identical to absent ana_tan
    df_ana = df.with_columns(
        pl.Series("ana_tan", [0.0 if i != 3 else 0.65 for i in range(n)], dtype=pl.Float64),
        pl.Series("ana_s1", [0.80] * n, dtype=pl.Float64),
    )
    sc_zero, _, _, _ = allocate_v10_native_slots(
        df_ana, params=V10NativeDecisionParams(w_ana_tan=0.0), key_map=km, workers=1
    )
    np.testing.assert_allclose(sc_base, sc_zero, rtol=0.0, atol=0.0)

    # With w_ana_tan=0.15 and high ana_s1=0.80, candidate 3 is boosted
    sc_boost, top25, _, diag = allocate_v10_native_slots(
        df_ana, params=V10NativeDecisionParams(w_ana_tan=0.15), key_map=km, workers=1
    )
    assert np.isfinite(sc_boost).all()
    assert diag["dup_metric_key_qids"] == 0
    assert top25.height == 1
    assert sc_boost[3] - sc_boost[0] > sc_base[3] - sc_base[0]

