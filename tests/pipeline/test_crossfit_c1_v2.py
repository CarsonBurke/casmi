from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from casmi.core.chem import PROTON, metric_key
from casmi.pipeline.crossfit import c1_gate, entropy, inference, pipeline_cfg


def _ref_modcos_nl_noprec(m1, i1, p1, m2, i2, p2, tol, tol_ppm=0.0):
    k1 = np.isfinite(m1) & np.isfinite(i1) & (m1 < (p1 - 0.5 if np.isfinite(p1) else 1e9)) & (m1 > 0) & (i1 > 0)
    k2 = np.isfinite(m2) & np.isfinite(i2) & (m2 < (p2 - 0.5 if np.isfinite(p2) else 1e9)) & (m2 > 0) & (i2 > 0)
    a_m, a_i = m1[k1].astype(np.float64), i1[k1].astype(np.float64)
    b_m, b_i = m2[k2].astype(np.float64), i2[k2].astype(np.float64)
    if not len(a_m) or not len(b_m):
        return 0.0, 0
    w1 = np.sqrt(a_m * a_i)
    w2 = np.sqrt(b_m * b_i)
    denom = np.sqrt(np.sum(w1 * w1) * np.sum(w2 * w2))
    dm = (p1 - p2) if (np.isfinite(p1) and np.isfinite(p2)) else None
    ppm_frac = min(tol_ppm * 1e-6, 0.5) if tol_ppm > 0 else 0.0
    edges = []
    for x in range(len(a_m)):
        for y in range(len(b_m)):
            eff = max(tol, max(a_m[x], b_m[y]) * ppm_frac)
            ok = abs(a_m[x] - b_m[y]) <= eff
            if not ok and dm is not None:
                ok = abs(a_m[x] - (b_m[y] + dm)) <= eff
            if ok:
                edges.append((w1[x] * w2[y], x, y))
    edges.sort(key=lambda t: -t[0])
    u1, u2 = set(), set()
    tot = 0.0
    matched = 0
    for sc, x, y in edges:
        if x not in u1 and y not in u2:
            tot += sc
            u1.add(x)
            u2.add(y)
            matched += 1
    return min(1.0, tot / denom), matched


def test_modcos_nl_noprec_direct_nl_shift_precursor_exclusion_oob_and_symmetry():
    mx_b = 600.074246912
    my_b = mx_b / (1.0 - 1e-5)
    p1_b = 800.0
    p2_b = p1_b - (mx_b - my_b)
    m1_b = np.array([mx_b], dtype=np.float64)
    i1_b = np.array([1.0], dtype=np.float64)
    m2_b = np.array([my_b], dtype=np.float64)
    i2_b = np.array([1.0], dtype=np.float64)
    sc_b_fwd, nf_b_fwd = entropy.modcos_nl_noprec_stats(m1_b, i1_b, p1_b, m2_b, i2_b, p2_b, 0.005, 10.0)
    sc_b_rev, nf_b_rev = entropy.modcos_nl_noprec_stats(m2_b, i2_b, p2_b, m1_b, i1_b, p1_b, 0.005, 10.0)
    assert abs(sc_b_fwd - 1.0) < 1e-12 and nf_b_fwd == 1
    assert abs(sc_b_fwd - sc_b_rev) < 1e-12 and nf_b_fwd == nf_b_rev

    assert np.all(entropy.weight(np.array([0.0, 0.0], dtype=np.float64)) == 0.0)
    assert np.all(entropy.weight(np.array([np.nan, -1.0], dtype=np.float64)) == 0.0)
    assert entropy.modcos_nl_noprec(
        np.array([np.nan, 100.0], dtype=np.float64),
        np.array([1.0, np.nan], dtype=np.float64),
        300.0,
        np.array([100.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        300.0,
        0.005,
    ) == 0.0

    m_prec_only = np.array([299.6, 300.0, 300.2], dtype=np.float32)
    i_prec_only = np.array([0.4, 1.0, 0.3], dtype=np.float32)
    assert entropy.modcos_nl_noprec(m_prec_only, i_prec_only, 300.0, m_prec_only, i_prec_only, 300.0, 0.005) == 0.0

    m1 = np.array([100.0, 150.0, 299.9], dtype=np.float32)
    i1 = np.array([0.25, 1.0, 1.0], dtype=np.float32)
    m2 = np.array([100.002, 200.0, 299.9], dtype=np.float32)
    i2 = np.array([0.25, 0.5, 1.0], dtype=np.float32)
    direct = entropy.modcos_nl_noprec(m1, i1, 300.0, m2, i2, 300.0, 0.005)
    expected_direct = np.sqrt(100.0 * 0.25) * np.sqrt(100.002 * 0.25) / np.sqrt((100.0 * 0.25 + 150.0 * 1.0) * (100.002 * 0.25 + 200.0 * 0.5))
    assert abs(direct - expected_direct) < 1e-6

    dm = 21.9819
    p_mh = 301.1000
    p_mna = p_mh + dm
    m_mh = np.array([120.0500, 180.0800, 240.0900], dtype=np.float32)
    i_mh = np.array([0.4, 0.8, 1.0], dtype=np.float32)
    m_mna = (m_mh + dm).astype(np.float32)
    i_mna = i_mh.copy()
    assert entropy.similarity(m_mna, i_mna, m_mh, i_mh, 0.005) == 0.0
    mc_nl, nf_nl = entropy.modcos_nl_noprec_stats(m_mna, i_mna, p_mna, m_mh, i_mh, p_mh, 0.005)
    mc_nl_rev, nf_nl_rev = entropy.modcos_nl_noprec_stats(m_mh, i_mh, p_mh, m_mna, i_mna, p_mna, 0.005)
    assert mc_nl > 0.995 and nf_nl == 3
    assert abs(mc_nl - mc_nl_rev) < 1e-12 and nf_nl == nf_nl_rev

    rng = np.random.default_rng(77)
    for _ in range(40):
        p1 = float(rng.uniform(180.0, 700.0))
        shift = float(rng.choice([0.0, 21.9819, -18.0106, 17.0265, -21.9819]))
        p2 = p1 - shift
        a_m = rng.uniform(50.0, p1 + 0.5, 12).astype(np.float32)
        a_i = rng.uniform(0.05, 1.0, 12).astype(np.float32)
        b_m = rng.uniform(50.0, max(60.0, p2 + 0.5), 12).astype(np.float32)
        b_i = rng.uniform(0.05, 1.0, 12).astype(np.float32)
        b_m[:3] = a_m[:3] + rng.uniform(-0.004, 0.004, 3).astype(np.float32)
        b_m[3:6] = np.maximum(50.0, a_m[3:6] - shift + rng.uniform(-0.004, 0.004, 3)).astype(np.float32)
        got, got_nf = entropy.modcos_nl_noprec_stats(a_m, a_i, p1, b_m, b_i, p2, 0.005, 10.0)
        got_rev, got_nf_rev = entropy.modcos_nl_noprec_stats(b_m, b_i, p2, a_m, a_i, p1, 0.005, 10.0)
        ref, ref_nf = _ref_modcos_nl_noprec(a_m, a_i, p1, b_m, b_i, p2, 0.005, 10.0)
        assert abs(got - ref) < 1e-12 and got_nf == ref_nf
        assert abs(got - got_rev) < 1e-12 and got_nf == got_nf_rev

    mz_cat = np.concatenate([np.sort(m_mna), np.sort(m_mh)]).astype(np.float32)
    it_cat = np.concatenate([i_mna, i_mh]).astype(np.float32)
    off = np.array([0, len(m_mna), len(m_mna) + len(m_mh)], dtype=np.int64)
    pmz = np.array([p_mna, p_mh], dtype=np.float64)
    sa, sn, nfd, smc, nfnl = entropy.score_pairs_v2(
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        mz_cat,
        it_cat,
        off,
        pmz,
        0.005,
        15.0,
    )
    assert sa[0] == 0.0 and sn[0] == 0.0 and nfd[0] == 0 and abs(smc[0] - mc_nl) < 1e-12 and nfnl[0] == 3


def test_library_index_extra_ms2_parquets_massbank_exact_mass_and_masking(tmp_path):
    m_eth = c1_gate.formula_mass("C2H6O")
    m_pent = c1_gate.formula_mass("C5H12O")
    m_hex = c1_gate.formula_mass("C6H14O")
    mk_eth = metric_key("CCO")
    mk_pent = metric_key("CCCCCO")
    mk_hex = metric_key("CCCCCCO")

    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": [mk_eth],
        "normalized_smiles": ["CCO"],
        "molecular_formula": ["C2H6O"],
        "precursor_mz": [m_eth + PROTON],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [[29.01, 31.02, 45.03]],
        "ms2_normalized_intensities": [[0.3, 0.7, 1.0]],
    }).write_parquet(train_p)

    mb_p = tmp_path / "massbank_2026_11_netnew_ms2_hr.parquet"
    pl.DataFrame({
        "inchikey14": ["ALTIKPENT00001", mk_hex, mk_hex, mk_hex],
        "raw_ik14": ["RAWIKPENT00001", mk_hex, mk_hex, mk_hex],
        "metric_key": [mk_pent, mk_hex, mk_hex, mk_hex],
        "normalized_smiles": ["CCCCCO", "CCCCCCO", "CCCCCCO", "CCCCCCO"],
        "molecular_formula": [None, None, None, None],
        "precursor_mz": [m_pent + PROTON, m_hex + 22.989218, None, m_hex + PROTON],
        "ionization_mode": ["positive", "positive", "positive", "positive"],
        "adduct": ["[M+H]+", None, "[M+H]+", "[M+H]+"],
        "high_res": [True, True, True, False],
        "admissible": [True, True, True, True],
        "ms2_mzs": [[43.05, 57.07, 71.08], [43.05, 57.07, 85.10], [43.05], [43.05]],
        "ms2_normalized_intensities": [[0.4, 0.8, 1.0], [0.5, 0.7, 1.0], [1.0], [1.0]],
    }).write_parquet(mb_p)

    lib = c1_gate.LibraryIndex(train_p, extra_ms2_parquets=[mb_p])
    assert lib.n_train == 1
    assert lib.n_extra == 2
    assert lib.n == 3
    assert lib.row_ids.tolist() == [0, -1, -2]
    assert abs(float(lib.mass[2]) - m_hex) < 1e-4

    q_df = pl.DataFrame({
        "molecule_id": ["Q_ETH", "Q_PENT", "Q_HEX"],
        "precursor_mz": [m_eth + PROTON, m_pent + PROTON, m_hex + PROTON],
        "ionization_mode": ["positive", "positive", "positive"],
        "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
        "ms2_mzs": [[29.01, 31.02, 45.03], [43.05, 57.07, 71.08], [43.05, 57.07, 85.10]],
        "ms2_normalized_intensities": [[0.3, 0.7, 1.0], [0.4, 0.8, 1.0], [0.5, 0.7, 1.0]],
    })
    hits = c1_gate.search_library(q_df, lib, hidden_electron_shift=False, top_k=5, rank_mode="v2")
    assert hits["Q_PENT"][0]["key"] == mk_pent
    assert hits["Q_PENT"][0]["smiles"] == "CCCCCO"
    assert hits["Q_PENT"][0]["s_noprec"] > 0.99
    assert hits["Q_HEX"][0]["key"] == mk_hex
    assert hits["Q_HEX"][0]["smiles"] == "CCCCCCO"

    hits_masked = c1_gate.search_library(
        q_df,
        lib,
        removed_keys={"RAWIKPENT00001"},
        per_mol_removed_keys={"Q_HEX": {mk_hex}},
        hidden_electron_shift=False,
        top_k=5,
        rank_mode="v2",
    )
    assert "Q_ETH" in hits_masked
    assert "Q_PENT" not in hits_masked
    assert "Q_HEX" not in hits_masked


def test_mixed_ce_bag_non_dilution_and_cross_adduct_support(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    pmz_na = m0 + 22.989218
    dm = pmz_na - pmz_h
    frag_mzs = [60.0 + 4.5 * k for k in range(20)]
    frag_its = [0.2 + 0.04 * k for k in range(20)]
    tr_df = pl.DataFrame({
        "inchikey14": ["TRUTHIK0000001"],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2"],
        "molecular_formula": ["C10H14N2"],
        "precursor_mz": [pmz_h],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [frag_mzs + [pmz_h]],
        "ms2_normalized_intensities": [frag_its + [0.3]],
    })
    train_p = tmp_path / "train.parquet"
    tr_df.write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    own_map = {"TRUTHIK0000001": "KEY_TRUTH"}

    q_1scan = pl.DataFrame({
        "molecule_id": ["BAG_1"],
        "precursor_mz": [pmz_h],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [frag_mzs + [pmz_h]],
        "ms2_normalized_intensities": [frag_its + [0.4]],
    })
    q_2scan = pl.DataFrame({
        "molecule_id": ["BAG_2", "BAG_2"],
        "precursor_mz": [pmz_h, pmz_h],
        "ionization_mode": ["POSITIVE", "POSITIVE"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "ms2_mzs": [[pmz_h], frag_mzs + [pmz_h]],
        "ms2_normalized_intensities": [[1.0], frag_its + [0.4]],
    })
    h1 = c1_gate.search_library(q_1scan, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")["BAG_1"][0]
    h2 = c1_gate.search_library(q_2scan, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")["BAG_2"][0]
    assert abs(h2["s_noprec_mean"] - h1["s_noprec_mean"]) < 1e-12
    assert abs(h2["modcos_nl_mean"] - h1["modcos_nl_mean"]) < 1e-12
    assert h2["frac_scans_ge50"] == 1.0

    q_xadd = pl.DataFrame({
        "molecule_id": ["BAG_XADD"],
        "precursor_mz": [pmz_na],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+Na]+"],
        "ms2_mzs": [[m + dm for m in frag_mzs]],
        "ms2_normalized_intensities": [frag_its],
    })
    hx = c1_gate.search_library(q_xadd, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")["BAG_XADD"][0]
    assert hx["modcos_nl"] > 0.99
    assert hx["n_frag"] == 20 and hx["n_matched_frag"] == 20
    assert hx["frac_scans_ge50"] == 1.0
    assert hx["n_ge70"] == 1
    assert hx["smiles"] == "CN1CCC[C@H]1c2cccnc2"


def test_c1_gate_v1_v2_v3_load_save_predict_parity_and_deadzone_drift(tmp_path):
    legacy_payload = {
        "feature_names": list(c1_gate.FEATURE_NAMES),
        "mean": [0.7, 0.15, 0.65, 2.0, 0.9, 0.3, 0.2],
        "spread": [0.15, 0.15, 0.2, 0.8, 0.25, 0.5, 0.4],
        "weight": [0.3, 0.5, 0.8, 0.2, 0.1, -0.7, -0.1],
        "bias": -1.5,
        "fold_generation": "s2",
        "held_fold": 0,
        "min_s1": 0.45,
    }
    p_v1 = tmp_path / "gate_v1.json"
    p_v1.write_text(json.dumps(legacy_payload))
    g_v1 = c1_gate.C1Gate.load(p_v1)
    assert not g_v1.is_v3
    assert g_v1.schema_version == c1_gate.C1_GATE_SCHEMA_V1
    hit_sample = {
        "s1": 0.92,
        "s1_mean": 0.88,
        "margin": 0.22,
        "s_noprec": 0.90,
        "s_noprec_mean": 0.85,
        "modcos_nl": 0.91,
        "modcos_nl_mean": 0.86,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 20,
        "same_adduct": 1.0,
        "pmz_err_ppm": 1.0,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.92,
    }
    p_before = g_v1.predict_prob(hit_sample)
    p_v1_rt = tmp_path / "gate_v1_rt.json"
    g_v1.save(p_v1_rt)
    g_v1_reloaded = c1_gate.C1Gate.load(p_v1_rt)
    assert g_v1_reloaded == g_v1
    assert abs(g_v1_reloaded.predict_prob(hit_sample) - p_before) < 1e-12

    g_v3 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.6, 0.0, 0.55, 0.5, 0.6, 0.5, 0.5, 2.0, 0.9, 0.05, 0.3, 0.1, 0.03, 0.005),
        spread=(0.2, 0.25, 0.2, 0.2, 0.2, 0.2, 0.4, 1.0, 0.3, 0.2, 0.5, 0.15, 0.06, 0.02),
        weight=(0.0, 0.3, 0.0, 0.0, 0.7, 0.3, 0.5, 0.2, 0.1, -0.8, -0.2, -0.4, 0.4, 0.3),
        bias=-3.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
        cal_scale=1.0,
        cal_bias=0.0,
    )
    p_v3 = tmp_path / "gate_v3.json"
    g_v3.save(p_v3)
    g_v3_reloaded = c1_gate.C1Gate.load(p_v3)
    assert g_v3_reloaded == g_v3
    assert g_v3_reloaded.is_v3
    assert abs(g_v3_reloaded.predict_prob(hit_sample) - g_v3.predict_prob(hit_sample)) < 1e-12

    p0 = g_v3_reloaded.predict_prob({**hit_sample, "pmz_err_ppm": 0.0})
    p2 = g_v3_reloaded.predict_prob({**hit_sample, "pmz_err_ppm": 2.0})
    p4 = g_v3_reloaded.predict_prob({**hit_sample, "pmz_err_ppm": 4.0})
    p6 = g_v3_reloaded.predict_prob({**hit_sample, "pmz_err_ppm": 6.0})
    p_nan = g_v3_reloaded.predict_prob({**hit_sample, "pmz_err_ppm": float("nan")})
    assert p0 == p2 == p4
    assert p6 < p4
    assert np.isfinite(p_nan) and p_nan < p6

    cross_adduct_hit = {
        **hit_sample,
        "s1": 0.0,
        "s_noprec": 0.0,
        "s_noprec_mean": 0.0,
        "modcos_nl": 0.96,
        "modcos_nl_mean": 0.96,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 20,
        "same_adduct": 0.0,
        "gap_to_best": 0.0,
    }
    assert g_v1.predict_prob(cross_adduct_hit) == 0.0
    assert g_v3_reloaded.predict_prob(cross_adduct_hit) > 0.70


def test_fit_c1_gate_same_adduct_nonneg_constraint_cross_adduct_and_mlp_guard():
    rng = np.random.default_rng(101)
    rows = []
    labels = []
    groups = []
    for i in range(240):
        is_tp = i < 80
        is_xadd_tp = is_tp and (i % 4 == 0)
        mc_v = float(rng.uniform(0.84, 0.98) if is_tp else rng.uniform(0.25, 0.75))
        mc_m = float(rng.uniform(0.76, 0.96) if is_tp else rng.uniform(0.20, 0.65))
        sn_v = 0.0 if is_xadd_tp else float(rng.uniform(0.80, 0.98) if is_tp else rng.uniform(0.25, 0.78))
        sn_m = 0.0 if is_xadd_tp else float(rng.uniform(0.70, 0.96) if is_tp else rng.uniform(0.20, 0.68))
        s1_v = 0.0 if is_xadd_tp else float(rng.uniform(0.84, 0.99) if is_tp else rng.uniform(0.48, 0.82))
        hit = {
            "s1": s1_v,
            "s1_mean": s1_v * 0.95,
            "margin": float(rng.uniform(0.08, 0.40) if is_tp else rng.uniform(-0.15, 0.10)),
            "s_noprec": sn_v,
            "s_noprec_mean": sn_m,
            "modcos_nl": mc_v,
            "modcos_nl_mean": mc_m,
            "frac_scans_ge50": float(rng.uniform(0.75, 1.0) if is_tp else rng.uniform(0.0, 0.7)),
            "n_matched_frag": int(rng.integers(12, 50) if is_tp else rng.integers(1, 12)),
            "same_adduct": 0.0 if (is_xadd_tp or (is_tp and rng.random() < 0.75)) else (1.0 if (not is_tp and rng.random() < 0.85) else float(rng.integers(0, 2))),
            "pmz_err_ppm": float(rng.uniform(0.1, 2.0) if is_tp else rng.uniform(1.0, 14.0)),
            "n_ge70": int(rng.integers(1, 3) if is_tp else rng.integers(1, 7)),
            "gap_to_best": float(rng.uniform(0.0, 0.03) if is_tp else rng.uniform(0.0, 0.35)),
            "rank_score": float(max(0.45 * sn_v + 0.25 * sn_m + 0.30 * mc_v, 0.70 * mc_v + 0.30 * mc_m)),
        }
        rows.append(c1_gate.hit_features(hit, c1_gate.FEATURE_NAMES_V3))
        labels.append(1.0 if is_tp else 0.0)
        groups.append(i % 4)
    x = np.vstack(rows)
    y = np.asarray(labels, dtype=np.float64)
    g = np.asarray(groups, dtype=np.int64)

    nonneg = (
        "s1",
        "s_noprec",
        "s_noprec_mean",
        "modcos_nl",
        "modcos_nl_mean",
        "frac_scans_ge50",
        "log1p_n_frag",
        "same_adduct",
        "best_sim_hinge80",
        "best_sim_hinge90",
    )
    nonpos = ("pmz_err_ppm_excess", "log1p_n_comp_ge70", "gap_to_best")
    gate = c1_gate.fit_c1_gate(
        x,
        y,
        l2=1.0,
        feature_names=c1_gate.FEATURE_NAMES_V3,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
        nonneg_features=nonneg,
        nonpos_features=nonpos,
        calibrate=True,
        cv_groups=g,
    )
    sa_idx = gate.feature_names.index("same_adduct")
    assert gate.weight[sa_idx] >= 0.0
    probe0 = {
        "s1": 0.96,
        "s1_mean": 0.94,
        "margin": 0.25,
        "s_noprec": 0.95,
        "s_noprec_mean": 0.93,
        "modcos_nl": 0.96,
        "modcos_nl_mean": 0.94,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 47,
        "same_adduct": 0.0,
        "pmz_err_ppm": 0.5,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.96,
    }
    probe1 = {**probe0, "same_adduct": 1.0}
    p0 = gate.predict_prob(probe0)
    p1 = gate.predict_prob(probe1)
    assert p1 >= p0 - 1e-12
    assert p1 > 0.85

    xadd_probe = {
        "s1": 0.0,
        "s1_mean": 0.0,
        "margin": 0.20,
        "s_noprec": 0.0,
        "s_noprec_mean": 0.0,
        "modcos_nl": 0.96,
        "modcos_nl_mean": 0.96,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 20,
        "same_adduct": 0.0,
        "pmz_err_ppm": 1.0,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.96,
    }
    assert gate.predict_prob(xadd_probe) > 0.70

    with pytest.raises(ValueError, match="requires at least 2 unconstrained features"):
        c1_gate.fit_c1_gate(
            x,
            y,
            l2=1.0,
            feature_names=c1_gate.FEATURE_NAMES_V3,
            schema_version=c1_gate.C1_GATE_SCHEMA_V3,
            rank_aware=True,
            nonneg_features=nonneg,
            nonpos_features=nonpos,
            hidden_dim=4,
        )


def test_fuse_bayes_top1_envelope_no_saturation_no_half_kill_and_scored_in_slate():
    n_f = len(c1_gate.FEATURE_NAMES)
    base_kw = dict(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(10.0,) + (0.0,) * (n_f - 1),
        bias=-8.5,
        min_s1=0.45,
        neural_temp=1.0,
        absent_floor=0.25,
    )
    g_v1 = c1_gate.C1Gate(**base_kw, schema_version=c1_gate.C1_GATE_SCHEMA_V1, rank_aware=False)
    g_v3 = c1_gate.C1Gate(**base_kw, schema_version=c1_gate.C1_GATE_SCHEMA_V3, rank_aware=True)

    keys = ["CAT1", "CAT2", "CAT3"]
    scores = np.array([2.0, 1.5, 1.0])

    def _mk_hit(k: str, s1: float) -> dict:
        return {
            "key": k,
            "smiles": f"C_{k}",
            "s1": s1,
            "margin": 0.01,
            "s_noprec": s1,
            "n_matched_frag": 15,
            "same_adduct": 1.0,
            "pmz_err_ppm": 1.0,
            "n_ge70": 2,
        }

    tied_med = [_mk_hit("LIB0", 0.80), _mk_hit("LIB1", 0.80)]
    r_v1_med = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(keys, scores, tied_med, g_v1))
    r_v3_med = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(keys, scores, tied_med, g_v3))
    assert "LIB1" not in r_v1_med
    assert "LIB1" in r_v3_med and abs(r_v3_med["LIB1"] - r_v3_med["LIB0"]) < 1e-12

    tied_hi = [_mk_hit("LIB0", 0.90), _mk_hit("LIB1", 0.90)]
    r_v1_hi = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(keys, scores, tied_hi, g_v1))
    r_v3_hi = dict((k, sc) for k, _, sc in c1_gate.fuse_bayes(keys, scores, tied_hi, g_v3))
    assert r_v1_hi["LIB1"] < r_v1_hi["LIB0"] * 0.6
    assert abs(r_v3_hi["LIB1"] - r_v3_hi["LIB0"]) < 1e-12

    many_hits = [_mk_hit(f"LIB{i}", 0.80) for i in range(6)]
    r_v1_def = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, many_hits, g_v1)]
    r_v3_def = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, many_hits, g_v3)]
    assert "LIB5" not in r_v1_def
    assert "LIB5" in r_v3_def

    low_absent_hit = [_mk_hit("EXT_LOW", 0.70)]
    assert 0.0 < g_v3.predict_prob(low_absent_hit[0]) < g_v3.absent_floor
    r_drop = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, low_absent_hit, g_v3, scored_in_slate=False)]
    r_drop_uninj = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, low_absent_hit, g_v3, scored_in_slate=True)]
    r_keep = [
        k
        for k, _, _ in c1_gate.fuse_bayes(
            keys + ["EXT_LOW"],
            np.append(scores, 0.5),
            low_absent_hit,
            g_v3,
            scored_in_slate=True,
        )
    ]
    assert "EXT_LOW" not in r_drop
    assert "EXT_LOW" not in r_drop_uninj
    assert "EXT_LOW" in r_keep

    g_sat = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(0.0,) * n_f,
        bias=float(np.log(0.10 / 0.90)),
        min_s1=0.45,
        neural_temp=1.0,
        absent_floor=0.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    weak_8 = [_mk_hit(f"WEAK{i}", 0.65) for i in range(8)]
    c2_keys = ["C2_TRUE", "C2_ALT1", "C2_ALT2"]
    c2_scores = np.array([0.0, -0.42, -0.42], dtype=np.float64)
    fused_sat = c1_gate.fuse_bayes(c2_keys, c2_scores, weak_8, g_sat, scored_in_slate=True)
    fused_map = {k: sc for k, _, sc in fused_sat}
    assert fused_sat[0][0] == "C2_TRUE"
    assert sum(fused_map[f"WEAK{i}"] for i in range(8)) <= 0.10 + 1e-9
    assert fused_map["C2_TRUE"] > 0.35


def test_inference_rebuild_c1_hit_stats_v2_and_pipeline_cfg_roundtrip():
    hits = [
        {"key": "K1", "s1": 0.60, "s_noprec": 0.55, "modcos_nl": 0.90, "rank_score": 0.85},
        {"key": "K2", "s1": 0.70, "s_noprec": 0.65, "modcos_nl": 0.75, "rank_score": 0.70},
        {"key": "K3", "s1": 0.50, "s_noprec": 0.45, "modcos_nl": 0.40, "rank_score": 0.45},
    ]
    rebuilt = inference._rebuild_c1_hit_stats(hits, rank_mode="v2")
    assert rebuilt[0]["gap_to_best"] == 0.0
    assert abs(rebuilt[1]["gap_to_best"] - 0.15) < 1e-12
    assert abs(rebuilt[0]["margin"] - 0.15) < 1e-12
    assert abs(rebuilt[1]["margin"] - (-0.15)) < 1e-12
    assert abs(rebuilt[0]["s_noprec_margin"] - 0.15) < 1e-12
    assert rebuilt[0]["n_ge70"] == 2 and rebuilt[0]["n_ge80"] == 1

    cfg = pipeline_cfg.PipelineConfig(
        use_c1_gate=True,
        use_c1_extlib=True,
        use_c1_massbank2026=True,
        c1_top_lib_hits=8,
        c1_inject_in_slate=True,
        c1_slate_min_sim=0.45,
    )
    cfg_rt = pipeline_cfg.PipelineConfig.from_dict(cfg.to_dict())
    assert cfg_rt == cfg
    legacy_dict = {
        k: v
        for k, v in cfg.to_dict().items()
        if k not in ("c1_top_lib_hits", "use_c1_massbank2026", "c1_inject_in_slate", "c1_slate_min_sim")
    }
    cfg_leg = pipeline_cfg.PipelineConfig.from_dict(legacy_dict)
    assert cfg_leg.c1_top_lib_hits is None
    assert cfg_leg.use_c1_massbank2026 is True
    assert cfg_leg.c1_inject_in_slate is None


def test_inference_c1_v2_massbank2026_discovery_and_unified_slate(tmp_path):
    from tests.pipeline.test_serve_eval_parity import (
        _build_synthetic_static,
        _write_synthetic_train_lib,
        _write_tiny_scorer,
    )

    static = tmp_path / "static"
    _build_synthetic_static(static)
    _write_synthetic_train_lib(static / "train.parquet")

    ext_dir = static / "library_open_v2"
    ext_dir.mkdir()
    (ext_dir / "library.json").write_text(json.dumps({"format": 3}), encoding="utf-8")
    m_ext = c1_gate.formula_mass("C4H10O")
    mk_ext = metric_key("CCC(C)O")
    pl.DataFrame({
        "mol_id": pl.Series([1], dtype=pl.UInt32),
        "key": [mk_ext],
        "smiles": ["CCC(C)O"],
        "formula": ["C4H10O"],
        "mass": [m_ext],
    }).write_parquet(ext_dir / "structures.parquet")
    pl.DataFrame({
        "spec_id": pl.Series([1], dtype=pl.UInt32),
        "mol_id": pl.Series([1], dtype=pl.UInt32),
        "high_res": [True],
        "adduct": ["[M+H]+"],
        "mode": ["positive"],
        "precursor_mz": [m_ext + PROTON],
        "mz": [[31.02, 45.03, 59.05]],
        "intensity": [[0.4, 0.8, 1.0]],
    }).write_parquet(ext_dir / "spectra.parquet")

    mb_dir = static / "external/massbank_2026_11"
    mb_dir.mkdir(parents=True)
    mb_smi = "CCCCCO"
    mb_mk = metric_key(mb_smi)
    m_mb = c1_gate.formula_mass("C5H12O")
    pl.DataFrame({
        "inchikey14": [mb_mk],
        "raw_ik14": [mb_mk],
        "metric_key": [mb_mk],
        "normalized_smiles": [mb_smi],
        "molecular_formula": [None],
        "precursor_mz": [m_mb + PROTON],
        "ionization_mode": ["positive"],
        "adduct": ["[M+H]+"],
        "high_res": [True],
        "admissible": [True],
        "ms2_mzs": [[43.054, 57.070, 71.086]],
        "ms2_normalized_intensities": [[0.5, 0.8, 1.0]],
    }).write_parquet(mb_dir / "massbank_2026_11_netnew_ms2_hr.parquet")

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    d = len(c1_gate.FEATURE_NAMES_V3)
    g_v3 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.5,) * d,
        spread=(0.25,) * d,
        weight=(0.0, 0.3, 0.0, 0.0, 0.9, 0.3, 0.5, 0.2, 0.0, -0.8, -0.2, -0.4, 0.5, 0.5),
        bias=-2.0,
        min_s1=0.45,
        absent_floor=0.95,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    g_v3.save(bundle / "artifacts/c1_gate.json")

    cfg = pipeline_cfg.PipelineConfig(
        stage1_kind="crossfit",
        use_c1_gate=True,
        use_c1_extlib=True,
        use_c1_massbank2026=True,
        c1_inject_in_slate=True,
        c1_absent_floor=0.95,
        hidden_electron_shift="false",
    )
    assets = inference.InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c1_lib is not None and assets.c1_lib.n_ext == 1 and assets.c1_lib.n_extra == 1
    assert assets.c1_gate_model is not None and assets.c1_gate_model.is_v3

    q_df = pl.DataFrame([{
        "molecule_id": "Q_MB26",
        "precursor_mz": m_mb + PROTON,
        "adduct": "[M+H]+",
        "ionization_mode": "positive",
        "ms2_mzs": [43.054, 57.070, 71.086],
        "ms2_normalized_intensities": [0.5, 0.8, 1.0],
    }])
    res = inference.predict_dataframe(q_df, assets, cfg, strict=True, return_intermediates=True)
    assert res.ranked_keys["Q_MB26"][0] == mb_mk
    assert res.ranked_smiles["Q_MB26"][0] == mb_smi
    assert res.report["has_c1_massbank2026"] is True
    assert res.report["c1_n_extra"] == 1
    assert res.intermediates is not None and len(res.intermediates["Q_MB26"]["c1_hits"]) >= 1

    empty_res = inference.predict_dataframe(q_df.head(0), assets, cfg, strict=True)
    assert empty_res.report["has_c1_massbank2026"] is True
    assert empty_res.report["c1_n_extra"] == 1


def test_c1_slate_chunked_scoring_over_256_and_error_guard():
    import torch

    n = 300
    mol_ids = [f"M{i}" for i in range(n)]
    query_mass = [200.0] * n
    bag_scans_by_mid = {m: np.zeros(7, dtype=np.int32) for m in mol_ids}
    inj_q_idx = list(range(n))
    inj_smis_list = [["CCO"] for _ in range(n)]
    inj_keys_list = [[f"K{i}"] for i in range(n)]
    valid_inj = list(range(n))
    cand_smis = [[] for _ in range(n)]
    cand_keys = [[] for _ in range(n)]
    cand_base = [np.zeros(0, dtype=np.float64) for _ in range(n)]
    cand_prior = [np.zeros(0, dtype=np.float64) for _ in range(n)]
    c1_injected_pos: dict[int, list[int]] = {}
    errors: list[str] = []
    seen_chunks: list[int] = []

    class _DummyModel(torch.nn.Module):
        cross = None

    def _fake_score(model, spec, scans, mass, smis_v, dev, *, workers, score_cross):
        seen_chunks.append(len(smis_v))
        return [np.array([2.5]) for _ in smis_v], [np.array([0.0]) for _ in smis_v]

    inference._score_c1_slate_chunked(
        _DummyModel(),
        object(),
        bag_scans_by_mid,
        mol_ids,
        query_mass,
        inj_q_idx,
        inj_smis_list,
        inj_keys_list,
        valid_inj,
        cand_smis,
        cand_keys,
        cand_base,
        cand_prior,
        c1_injected_pos,
        errors,
        torch.device("cpu"),
        stage_gpu=False,
        w_cross=0.0,
        strict=True,
        score_fn=_fake_score,
    )
    assert seen_chunks == [256, 44]
    assert len(c1_injected_pos) == n
    assert not errors
    assert cand_keys[0] == ["K0"] and cand_keys[299] == ["K299"]
    assert abs(float(cand_base[299][0]) - 2.5) < 1e-12

    cand_smis2 = [[] for _ in range(n)]
    cand_keys2 = [[] for _ in range(n)]
    cand_base2 = [np.zeros(0, dtype=np.float64) for _ in range(n)]
    cand_prior2 = [np.zeros(0, dtype=np.float64) for _ in range(n)]
    c1_inj2: dict[int, list[int]] = {}
    errors2: list[str] = []
    call_idx = [0]

    def _flaky_score(model, spec, scans, mass, smis_v, dev, *, workers, score_cross):
        call_idx[0] += 1
        if call_idx[0] == 1:
            raise RuntimeError("oom")
        return [np.array([1.5]) for _ in smis_v], [np.array([0.0]) for _ in smis_v]

    inference._score_c1_slate_chunked(
        _DummyModel(),
        object(),
        bag_scans_by_mid,
        mol_ids,
        query_mass,
        inj_q_idx,
        inj_smis_list,
        inj_keys_list,
        valid_inj,
        cand_smis2,
        cand_keys2,
        cand_base2,
        cand_prior2,
        c1_inj2,
        errors2,
        torch.device("cpu"),
        stage_gpu=False,
        w_cross=0.0,
        strict=False,
        score_fn=_flaky_score,
    )
    assert errors2 == ["c1_slate: oom"]
    assert 0 not in c1_inj2 and 255 not in c1_inj2
    assert len(c1_inj2) == 44 and 256 in c1_inj2 and 299 in c1_inj2

    call_idx[0] = 0
    with pytest.raises(RuntimeError, match="oom"):
        inference._score_c1_slate_chunked(
            _DummyModel(),
            object(),
            bag_scans_by_mid,
            mol_ids,
            query_mass,
            inj_q_idx,
            inj_smis_list,
            inj_keys_list,
            valid_inj,
            cand_smis2,
            cand_keys2,
            cand_base2,
            cand_prior2,
            {},
            [],
            torch.device("cpu"),
            stage_gpu=False,
            w_cross=0.0,
            strict=True,
            score_fn=_flaky_score,
        )


def test_v1_log1p_n_comp_ge70_parity_and_guards(tmp_path):
    hit_v1 = {
        "s1": 0.80,
        "margin": 0.20,
        "s_noprec": 0.40,
        "modcos_nl": 0.40,
        "n_matched_frag": 5,
        "same_adduct": 1.0,
        "pmz_err_ppm": 1.0,
        "n_ge70": 1,
    }
    feat = c1_gate.hit_features(hit_v1, c1_gate.FEATURE_NAMES)
    assert feat[c1_gate.FEATURE_NAMES.index("log1p_n_comp_ge70")] == 0.0

    g_v1 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.0,) * 7,
        spread=(1.0,) * 7,
        weight=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0),
        bias=0.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V1,
        rank_aware=False,
    )
    hit_with_rk = {**hit_v1, "rank_score": 0.40}
    assert abs(g_v1.predict_prob(hit_v1) - g_v1.predict_prob(hit_with_rk)) < 1e-12
    assert abs(g_v1.predict_prob(hit_with_rk) - 0.5) < 1e-12

    m_eth = c1_gate.formula_mass("C2H6O")
    train_p = tmp_path / "train.parquet"
    pl.DataFrame({
        "inchikey14": [metric_key("CCO")],
        "normalized_smiles": ["CCO"],
        "molecular_formula": ["C2H6O"],
        "precursor_mz": [m_eth + PROTON],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [[29.01, 31.02, 45.03]],
        "ms2_normalized_intensities": [[0.3, 0.7, 1.0]],
    }).write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    q_df = pl.DataFrame({
        "molecule_id": ["Q1"],
        "precursor_mz": [m_eth + PROTON],
        "ionization_mode": ["POSITIVE"],
        "adduct": ["[M+H]+"],
        "ms2_mzs": [[29.01, 31.02, 45.03]],
        "ms2_normalized_intensities": [[0.3, 0.7, 1.0]],
    })
    hits_v1 = c1_gate.search_library(q_df, lib, hidden_electron_shift=False, rank_mode="v1")
    assert "rank_score" not in hits_v1["Q1"][0]

    sim_nan = entropy._similarity_weighted(
        np.array([100.0], dtype=np.float32),
        np.array([1.0], dtype=np.float64),
        np.array([np.nan, 100.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float64),
        0.01,
        0.0,
    )
    assert sim_nan > 0.99

    agg = c1_gate._score_bag_hits(
        [0, 1],
        [0, 0],
        np.array([0.40, 0.00], dtype=np.float64),
        np.array([0.40, 0.00], dtype=np.float64),
        np.array([3, 0], dtype=np.int32),
        np.array([0.40, 0.95], dtype=np.float64),
        np.array([3, 18], dtype=np.int32),
        {0: True, 1: True},
        ["BAGX", "BAGX"],
        ["[M+H]+", "[M+Na]+"],
        np.array([m_eth, m_eth], dtype=np.float64),
        lib,
        None,
    )
    rec = next(iter(agg["BAGX"].values()))
    assert rec["qi"] == 1
    assert rec["same_adduct"] == 0.0
    assert rec["n_frag"] == 18


