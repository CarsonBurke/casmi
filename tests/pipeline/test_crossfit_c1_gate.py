from __future__ import annotations

import numpy as np

from casmi.pipeline.crossfit import c1_gate


def test_formula_mass_polarity_dimer_and_null_pmz():
    assert abs(c1_gate.formula_mass("C6H12O6") - 180.063388) < 1e-4
    assert np.isfinite(c1_gate.formula_mass("C4H12Sn"))
    assert np.isnan(c1_gate.formula_mass(None))
    assert c1_gate.is_dimer_adduct("[2M+Na]+")
    assert c1_gate.is_dimer_adduct("[2M-H]-")
    assert not c1_gate.is_dimer_adduct("[M+H]+")
    assert c1_gate.polarity_code("POSITIVE", "[M+H]+") == 1
    assert c1_gate.polarity_code(None, "[M-H]-") == -1
    assert np.isnan(c1_gate.query_neutral_mass(None, "[M+H]+"))


def test_fit_c1_gate_separates_tp_from_fp_and_respects_min_s1():
    rng = np.random.default_rng(13)
    tp = np.column_stack([
        rng.uniform(0.80, 0.99, 60),
        rng.uniform(0.18, 0.50, 60),
        rng.uniform(0.75, 0.95, 60),
        np.log1p(rng.integers(8, 30, 60)),
        np.ones(60),
        rng.uniform(0.05, 0.4, 60),
        np.log1p(rng.integers(1, 2, 60)),
    ])
    fp = np.column_stack([
        rng.uniform(0.50, 0.82, 120),
        rng.uniform(0.00, 0.08, 120),
        rng.uniform(0.40, 0.78, 120),
        np.log1p(rng.integers(2, 12, 120)),
        rng.integers(0, 2, 120),
        rng.uniform(0.1, 1.5, 120),
        np.log1p(rng.integers(2, 8, 120)),
    ])
    x = np.vstack([tp, fp])
    y = np.concatenate([np.ones(len(tp)), np.zeros(len(fp))])
    gate = c1_gate.fit_c1_gate(x, y, l2=1.0, min_s1=0.45)

    p_tp = gate.predict_prob({
        "s1": 0.92, "margin": 0.30, "s_noprec": 0.88, "n_matched_frag": 15,
        "same_adduct": 1.0, "pmz_err_ppm": 1.0, "n_ge70": 1,
    })
    p_fp = gate.predict_prob({
        "s1": 0.68, "margin": 0.02, "s_noprec": 0.60, "n_matched_frag": 5,
        "same_adduct": 0.0, "pmz_err_ppm": 8.0, "n_ge70": 5,
    })
    p_low = gate.predict_prob({
        "s1": 0.40, "margin": 0.30, "s_noprec": 0.40, "n_matched_frag": 10,
        "same_adduct": 1.0, "pmz_err_ppm": 1.0, "n_ge70": 0,
    })
    assert p_tp > 0.85
    assert p_fp < 0.15
    assert p_low == 0.0


def test_fuse_bayes_places_high_at_rank1_and_medium_at_rank2():
    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.0,) * 7,
        spread=(1.0,) * 7,
        weight=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        bias=-7.5,
        min_s1=0.45,
        neural_temp=1.0,
        absent_floor=0.20,
    )
    keys = ["CAT1", "CAT2", "CAT3"]
    scores = np.array([4.0, 1.5, 0.0])

    hi_hit = [{"key": "ABSENT_C1", "smiles": "CCO", "s1": 0.95, "margin": 0.4, "s_noprec": 0.9, "n_matched_frag": 12, "same_adduct": 1.0, "pmz_err_ppm": 1.0, "n_ge70": 1}]
    ranked_hi = c1_gate.fuse_bayes(keys, scores, hi_hit, gate)
    assert ranked_hi[0][0] == "ABSENT_C1"
    assert ranked_hi[1][0] == "CAT1"

    med_hit = [{"key": "FP_MED", "smiles": "CCC", "s1": 0.64, "margin": 0.05, "s_noprec": 0.6, "n_matched_frag": 6, "same_adduct": 1.0, "pmz_err_ppm": 2.0, "n_ge70": 3}]
    ranked_med = c1_gate.fuse_bayes(keys, scores, med_hit, gate)
    assert ranked_med[0][0] == "CAT1"
    assert ranked_med[1][0] == "FP_MED"

    low_hit = [{"key": "ABSENT_LOW", "smiles": "CCCC", "s1": 0.50, "margin": 0.02, "s_noprec": 0.4, "n_matched_frag": 3, "same_adduct": 0.0, "pmz_err_ppm": 5.0, "n_ge70": 4}]
    ranked_low = c1_gate.fuse_bayes(keys, scores, low_hit, gate)
    assert "ABSENT_LOW" not in [k for k, _, _ in ranked_low]
    assert ranked_low[0][0] == "CAT1"
