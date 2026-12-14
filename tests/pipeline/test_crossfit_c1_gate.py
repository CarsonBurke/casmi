from __future__ import annotations

import numpy as np
import polars as pl

from casmi.core.chem import ELECTRON, PROTON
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
    tp = np.vstack([
        c1_gate.hit_features({
            "s1": float(rng.uniform(0.80, 0.99)),
            "margin": float(rng.uniform(0.18, 0.50)),
            "s_noprec": float(rng.uniform(0.75, 0.95)),
            "n_matched_frag": int(rng.integers(8, 30)),
            "same_adduct": 1.0,
            "pmz_err_ppm": float(rng.uniform(0.2, 2.0)),
            "n_ge70": int(rng.integers(1, 2)),
        })
        for _ in range(60)
    ])
    fp = np.vstack([
        c1_gate.hit_features({
            "s1": float(rng.uniform(0.50, 0.82)),
            "margin": float(rng.uniform(0.00, 0.08)),
            "s_noprec": float(rng.uniform(0.40, 0.78)),
            "n_matched_frag": int(rng.integers(2, 12)),
            "same_adduct": float(rng.integers(0, 2)),
            "pmz_err_ppm": float(rng.uniform(1.0, 15.0)),
            "n_ge70": int(rng.integers(2, 8)),
        })
        for _ in range(120)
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
    n_f = len(c1_gate.FEATURE_NAMES)
    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(10.0,) + (0.0,) * (n_f - 1),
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


def test_c1_gate_v1_feature_names_backwards_compatible():
    v1_names = ("s1", "margin", "s_noprec", "log1p_n_frag", "same_adduct", "pmz_err_ppm_scaled", "log1p_n_ge70")
    gate = c1_gate.C1Gate(
        feature_names=v1_names,
        mean=(0.0,) * 7,
        spread=(1.0,) * 7,
        weight=(2.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        bias=-1.0,
    )
    p = gate.predict_prob({"s1": 0.9, "margin": 0.2, "s_noprec": 0.8, "n_matched_frag": 10, "same_adduct": 1.0, "pmz_err_ppm": 1.0, "n_ge70": 1})
    assert 0.6 < p < 0.75


def test_c1_gate_monotonic_in_s1_and_s_noprec():
    rng = np.random.default_rng(29)
    tp = np.vstack([
        c1_gate.hit_features({
            "s1": float(rng.uniform(0.75, 0.99)),
            "margin": float(rng.uniform(0.15, 0.45)),
            "s_noprec": float(rng.uniform(0.70, 0.96)),
            "n_matched_frag": int(rng.integers(6, 25)),
            "same_adduct": 1.0,
            "pmz_err_ppm": float(rng.uniform(0.2, 2.5)),
            "n_ge70": 1,
        })
        for _ in range(80)
    ])
    fp = np.vstack([
        c1_gate.hit_features({
            "s1": float(rng.uniform(0.50, 0.90)),
            "margin": float(rng.uniform(0.0, 0.12)),
            "s_noprec": float(rng.uniform(0.30, 0.85)),
            "n_matched_frag": int(rng.integers(2, 15)),
            "same_adduct": float(rng.integers(0, 2)),
            "pmz_err_ppm": float(rng.uniform(1.0, 15.0)),
            "n_ge70": int(rng.integers(1, 6)),
        })
        for _ in range(160)
    ])
    gate = c1_gate.fit_c1_gate(np.vstack([tp, fp]), np.concatenate([np.ones(len(tp)), np.zeros(len(fp))]), l2=2.0)
    probs = [
        gate.predict_prob({"s1": s, "margin": 0.25, "s_noprec": s, "n_matched_frag": 12, "same_adduct": 1.0, "pmz_err_ppm": 1.0, "n_ge70": 1})
        for s in (0.55, 0.70, 0.85, 0.95, 0.99)
    ]
    assert all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))


def test_search_library_auto_electron_shift(tmp_path):
    m0 = c1_gate.formula_mass("C10H14N2")
    n_ref = 6
    ref_df = pl.DataFrame({
        "inchikey14": [f"IKREF{i:09d}" for i in range(n_ref)],
        "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2"] * n_ref,
        "molecular_formula": ["C10H14N2"] * n_ref,
        "precursor_mz": [m0 + PROTON] * n_ref,
        "ionization_mode": ["POSITIVE"] * n_ref,
        "adduct": ["[M+H]+"] * n_ref,
        "ms2_mzs": [[80.0 + i * 5.0, 100.0 + i * 5.0, 130.0 + i * 5.0] for i in range(n_ref)],
        "ms2_normalized_intensities": [[0.4, 0.7, 1.0]] * n_ref,
    })
    lib_p = tmp_path / "train.parquet"
    ref_df.write_parquet(lib_p)
    lib = c1_gate.LibraryIndex(lib_p)
    own_map = {f"IKREF{i:09d}": f"KEY{i}" for i in range(n_ref)}

    def _make_q(shift: float) -> pl.DataFrame:
        return pl.DataFrame({
            "molecule_id": [f"q{i}" for i in range(n_ref)],
            "precursor_mz": [m0 + PROTON + shift] * n_ref,
            "ionization_mode": ["POSITIVE"] * n_ref,
            "adduct": ["[M+H]+"] * n_ref,
            "ms2_mzs": [[80.0 + i * 5.0 + shift, 100.0 + i * 5.0 + shift, 130.0 + i * 5.0 + shift] for i in range(n_ref)],
            "ms2_normalized_intensities": [[0.4, 0.7, 1.0]] * n_ref,
        })

    hits_shifted = c1_gate.search_library(_make_q(ELECTRON), lib, own_map=own_map, hidden_electron_shift="auto", top_k=1)
    hits_true = c1_gate.search_library(_make_q(ELECTRON), lib, own_map=own_map, hidden_electron_shift=True, top_k=1)
    hits_unshifted = c1_gate.search_library(_make_q(0.0), lib, own_map=own_map, hidden_electron_shift="auto", top_k=1)
    hits_false = c1_gate.search_library(_make_q(0.0), lib, own_map=own_map, hidden_electron_shift=False, top_k=1)
    ppm_sh = [v[0]["pmz_err_ppm"] for v in hits_shifted.values()]
    ppm_un = [v[0]["pmz_err_ppm"] for v in hits_unshifted.values()]
    assert len(ppm_sh) == n_ref and max(ppm_sh) < 0.1
    assert len(ppm_un) == n_ref and max(ppm_un) < 0.1
    for qid in hits_shifted:
        assert abs(hits_shifted[qid][0]["s1"] - hits_true[qid][0]["s1"]) < 1e-9
        assert abs(hits_unshifted[qid][0]["s1"] - hits_false[qid][0]["s1"]) < 1e-9
