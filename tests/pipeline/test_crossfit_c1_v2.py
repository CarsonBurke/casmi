from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.core.chem import PROTON, metric_key
from casmi.pipeline.crossfit import c1_gate, entropy


def _ref_modcos_nl_noprec(m1, i1, p1, m2, i2, p2, tol, tol_ppm=0.0):
    k1 = (m1 < (p1 - 0.5 if np.isfinite(p1) else 1e9)) & (m1 > 0) & (i1 > 0)
    k2 = (m2 < (p2 - 0.5 if np.isfinite(p2) else 1e9)) & (m2 > 0) & (i2 > 0)
    a_m, a_i = m1[k1].astype(np.float64), i1[k1].astype(np.float64)
    b_m, b_i = m2[k2].astype(np.float64), i2[k2].astype(np.float64)
    if not len(a_m) or not len(b_m):
        return 0.0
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
    for sc, x, y in edges:
        if x not in u1 and y not in u2:
            tot += sc
            u1.add(x)
            u2.add(y)
    return min(1.0, tot / denom)


def test_modcos_nl_noprec_direct_nl_shift_precursor_exclusion_and_symmetry():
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
    mc_nl = entropy.modcos_nl_noprec(m_mna, i_mna, p_mna, m_mh, i_mh, p_mh, 0.005)
    mc_nl_rev = entropy.modcos_nl_noprec(m_mh, i_mh, p_mh, m_mna, i_mna, p_mna, 0.005)
    assert mc_nl > 0.995
    assert abs(mc_nl - mc_nl_rev) < 1e-12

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
        got = entropy.modcos_nl_noprec(a_m, a_i, p1, b_m, b_i, p2, 0.005, 10.0)
        got_rev = entropy.modcos_nl_noprec(b_m, b_i, p2, a_m, a_i, p1, 0.005, 10.0)
        ref = _ref_modcos_nl_noprec(a_m, a_i, p1, b_m, b_i, p2, 0.005, 10.0)
        assert abs(got - ref) < 1e-12
        assert abs(got - got_rev) < 1e-12

    mz_cat = np.concatenate([np.sort(m_mna), np.sort(m_mh)]).astype(np.float32)
    it_cat = np.concatenate([i_mna, i_mh]).astype(np.float32)
    off = np.array([0, len(m_mna), len(m_mna) + len(m_mh)], dtype=np.int64)
    pmz = np.array([p_mna, p_mh], dtype=np.float64)
    sa, sn, nf, smc = entropy.score_pairs_v2(
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        mz_cat,
        it_cat,
        off,
        pmz,
        0.005,
        0.0,
    )
    assert sa[0] == 0.0 and sn[0] == 0.0 and nf[0] == 0 and abs(smc[0] - mc_nl) < 1e-12


def test_library_index_extra_ms2_parquets_massbank_style_and_masking(tmp_path):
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
        "precursor_mz": [m_pent + PROTON, m_hex + PROTON, None, m_hex + PROTON],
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


def test_search_library_v2_bag_aggregation_and_smiles_preservation(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    pmz_h = m0 + PROTON
    pmz_na = m0 + 22.989218
    tr_df = pl.DataFrame({
        "inchikey14": ["TRUTHIK0000001", "DECOYIK0000002"],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2", "CCc1cccnc1N(C)C"],
        "molecular_formula": ["C10H14N2", "C10H14N2"],
        "precursor_mz": [pmz_h, pmz_h],
        "ionization_mode": ["POSITIVE", "POSITIVE"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "ms2_mzs": [
            [84.081, 117.057, 130.065, 132.081, pmz_h],
            [70.065, 95.049, pmz_h],
        ],
        "ms2_normalized_intensities": [
            [0.6, 0.7, 0.9, 1.0, 0.3],
            [0.05, 0.05, 1.0],
        ],
    })
    train_p = tmp_path / "train.parquet"
    tr_df.write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    own_map = {"TRUTHIK0000001": "KEY_TRUTH", "DECOYIK0000002": "KEY_DECOY"}
    dm = pmz_na - pmz_h
    q_df = pl.DataFrame({
        "molecule_id": ["BAG1", "BAG1", "BAG1"],
        "precursor_mz": [pmz_h, pmz_h, pmz_na],
        "ionization_mode": ["POSITIVE", "POSITIVE", "POSITIVE"],
        "adduct": ["[M+H]+", "[M+H]+", "[M+Na]+"],
        "ms2_mzs": [
            [pmz_h],
            [84.081, 117.057, 130.065, 132.081, pmz_h],
            [84.081 + dm, 117.057 + dm, 130.065 + dm, 132.081 + dm],
        ],
        "ms2_normalized_intensities": [
            [1.0],
            [0.6, 0.7, 0.9, 1.0, 0.4],
            [0.6, 0.7, 0.9, 1.0],
        ],
    })
    hits_v2 = c1_gate.search_library(q_df, lib, own_map=own_map, hidden_electron_shift=False, top_k=5, rank_mode="v2")
    h0, h1 = hits_v2["BAG1"][0], hits_v2["BAG1"][1]
    assert h0["key"] == "KEY_TRUTH"
    assert h0["smiles"] == "CN1CCC[C@H]1c2cccnc2"
    assert h1["smiles"] == "CCc1cccnc1N(C)C"
    assert h0["gap_to_best"] == 0.0
    assert h1["gap_to_best"] > 0.5
    assert h0["s_noprec"] > 0.99
    assert h0["modcos_nl"] > 0.99
    assert h0["n_frag"] == 4 and h0["n_matched_frag"] == 4
    assert 0.3 < h0["frac_scans_ge50"] < 0.7
    assert h0["s_noprec_mean"] < h0["s_noprec"]
    assert h0["s_noprec_margin"] > 0.95


def test_c1_gate_v1_v2_v3_load_save_predict_parity(tmp_path):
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
    }
    p_before = g_v1.predict_prob(hit_sample)
    p_v1_rt = tmp_path / "gate_v1_rt.json"
    g_v1.save(p_v1_rt)
    g_v1_reloaded = c1_gate.C1Gate.load(p_v1_rt)
    assert g_v1_reloaded == g_v1
    assert abs(g_v1_reloaded.predict_prob(hit_sample) - p_before) < 1e-12

    d = len(c1_gate.FEATURE_NAMES_V3)
    g_v3 = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.5,) * d,
        spread=(0.25,) * d,
        weight=(0.2, 0.2, 0.6, 0.3, 0.7, 0.3, 0.2, 0.3, 0.1, -0.5, -0.1, -0.4),
        bias=-0.5,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
        cal_scale=1.25,
        cal_bias=0.1,
        mlp_w1=(tuple([0.1] * d), tuple([-0.05] * d)),
        mlp_b1=(0.05, -0.05),
        mlp_w2=(0.4, -0.3),
    )
    p_v3 = tmp_path / "gate_v3.json"
    g_v3.save(p_v3)
    g_v3_reloaded = c1_gate.C1Gate.load(p_v3)
    assert g_v3_reloaded == g_v3
    assert g_v3_reloaded.is_v3
    assert abs(g_v3_reloaded.predict_prob(hit_sample) - g_v3.predict_prob(hit_sample)) < 1e-12

    cross_adduct_hit = {**hit_sample, "s1": 0.20, "s_noprec": 0.15, "modcos_nl": 0.88, "same_adduct": 0.0}
    assert g_v1.predict_prob(cross_adduct_hit) == 0.0
    assert g_v3_reloaded.predict_prob(cross_adduct_hit) > 0.0


def test_fit_c1_gate_same_adduct_nonneg_constraint_and_calibration():
    rng = np.random.default_rng(101)
    rows = []
    labels = []
    groups = []
    for i in range(180):
        is_tp = i < 60
        hit = {
            "s1": float(rng.uniform(0.84, 0.99) if is_tp else rng.uniform(0.48, 0.82)),
            "s1_mean": float(rng.uniform(0.75, 0.97) if is_tp else rng.uniform(0.35, 0.72)),
            "margin": float(rng.uniform(0.08, 0.40) if is_tp else rng.uniform(-0.15, 0.10)),
            "s_noprec": float(rng.uniform(0.80, 0.98) if is_tp else rng.uniform(0.25, 0.78)),
            "s_noprec_mean": float(rng.uniform(0.70, 0.96) if is_tp else rng.uniform(0.20, 0.68)),
            "modcos_nl": float(rng.uniform(0.82, 0.98) if is_tp else rng.uniform(0.25, 0.75)),
            "modcos_nl_mean": float(rng.uniform(0.72, 0.95) if is_tp else rng.uniform(0.20, 0.65)),
            "frac_scans_ge50": float(rng.uniform(0.7, 1.0) if is_tp else rng.uniform(0.0, 0.7)),
            "n_matched_frag": int(rng.integers(12, 50) if is_tp else rng.integers(1, 12)),
            "same_adduct": 0.0 if (is_tp and rng.random() < 0.75) else (1.0 if (not is_tp and rng.random() < 0.85) else float(rng.integers(0, 2))),
            "pmz_err_ppm": float(rng.uniform(0.1, 2.0) if is_tp else rng.uniform(1.0, 14.0)),
            "n_ge70": int(rng.integers(1, 3) if is_tp else rng.integers(1, 7)),
            "gap_to_best": float(rng.uniform(0.0, 0.03) if is_tp else rng.uniform(0.0, 0.35)),
        }
        rows.append(c1_gate.hit_features(hit, c1_gate.FEATURE_NAMES_V3))
        labels.append(1.0 if is_tp else 0.0)
        groups.append(i % 4)
    x = np.vstack(rows)
    y = np.asarray(labels, dtype=np.float64)
    g = np.asarray(groups, dtype=np.int64)

    for hdim in (0, 6):
        gate = c1_gate.fit_c1_gate(
            x,
            y,
            l2=1.0,
            feature_names=c1_gate.FEATURE_NAMES_V3,
            schema_version=c1_gate.C1_GATE_SCHEMA_V3,
            rank_aware=True,
            nonneg_features=("same_adduct", "log1p_n_frag"),
            nonpos_features=("pmz_err_ppm_scaled", "gap_to_best"),
            hidden_dim=hdim,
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
        }
        probe1 = {**probe0, "same_adduct": 1.0}
        p0 = gate.predict_prob(probe0)
        p1 = gate.predict_prob(probe1)
        assert p1 >= p0 - 1e-12
        assert p1 > 0.85


def test_fuse_bayes_v3_rank_aware_no_half_kill_and_scored_in_slate():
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
    r_top8 = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, many_hits, g_v3, top_lib_hits=8)]
    r_top3 = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, many_hits, g_v3, top_lib_hits=3)]
    assert "LIB5" in r_top8
    assert "LIB5" not in r_top3

    low_absent_hit = [_mk_hit("EXT_LOW", 0.70)]
    assert 0.0 < g_v3.predict_prob(low_absent_hit[0]) < g_v3.absent_floor
    r_drop = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, low_absent_hit, g_v3, scored_in_slate=False)]
    r_keep = [k for k, _, _ in c1_gate.fuse_bayes(keys, scores, low_absent_hit, g_v3, scored_in_slate=True)]
    assert "EXT_LOW" not in r_drop
    assert "EXT_LOW" in r_keep
