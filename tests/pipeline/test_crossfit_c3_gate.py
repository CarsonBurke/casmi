from __future__ import annotations

import numpy as np

from casmi.pipeline.crossfit import c3_gate


def test_bayesian_interleave_is_shift_invariant_under_isophys_offset() -> None:
    cat_k = ["C1", "C2", "C3"]
    cat_s = np.array([10.0, 8.0, 5.0])
    cat_i = np.array([-2.0, -3.0, -4.0])
    gen_k = ["G1", "G2"]
    gen_s1 = np.array([12.0, 9.0])
    gen_cr = np.array([1.0, 0.5])
    gen_i = np.array([0.5, -1.0])
    gen_an = np.array([0.4, 0.2])
    gen_pm = np.array([0.8, 0.0])

    r1 = c3_gate.interleave_c3_bayesian(cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, gen_pms3=gen_pm)
    r2 = c3_gate.interleave_c3_bayesian(
        cat_k, cat_s + 10.0, cat_i + 2.5, gen_k, gen_s1, gen_cr, gen_i + 2.5, gen_an, gen_pms3=gen_pm
    )
    assert r1 == r2
    assert r1[0] == "G1"


def test_bayesian_interleave_vetoes_c1_and_protects_confident_c2() -> None:
    cat_k = ["C1", "C2", "C3"]
    cat_s = np.array([25.0, 12.0, 8.0])
    cat_i = np.array([2.0, -1.0, -3.0])
    gen_k = ["G1", "G2"]
    gen_s1 = np.array([15.0, 10.0])
    gen_cr = np.array([0.0, 0.0])
    gen_i = np.array([0.5, -1.0])
    gen_an = np.array([0.2, 0.1])

    r_c1 = c3_gate.interleave_c3_bayesian(cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, c1_prob=0.90)
    assert r_c1 == cat_k

    r_c2 = c3_gate.interleave_c3_bayesian(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, c1_prob=0.0, cat_top1_prior=4.0
    )
    assert r_c2[0] == "C1"


def test_bayesian_interleave_dedups_duplicate_keys_before_margin() -> None:
    cat_k = ["C1", "C1", "C2", "C3"]
    cat_s = np.array([25.0, 24.9, 12.0, 8.0])
    cat_i = np.array([2.0, 1.9, -1.0, -3.0])
    gen_k = ["G1", "G1", "G2"]
    gen_s1 = np.array([15.0, 14.9, 10.0])
    gen_cr = np.array([0.0, 0.0, 0.0])
    gen_i = np.array([0.5, 0.4, -1.0])
    gen_an = np.array([0.2, 0.1, 0.1])

    r_dup = c3_gate.interleave_c3_bayesian(cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, c1_prob=0.0, cat_top1_prior=4.0)
    r_uniq = c3_gate.interleave_c3_bayesian(
        ["C1", "C2", "C3"],
        np.array([25.0, 12.0, 8.0]),
        np.array([2.0, -1.0, -3.0]),
        ["G1", "G2"],
        np.array([15.0, 10.0]),
        np.array([0.0, 0.0]),
        np.array([0.5, -1.0]),
        np.array([0.2, 0.1]),
        c1_prob=0.0,
        cat_top1_prior=4.0,
    )
    assert r_dup == r_uniq
    assert len(r_dup) == len(set(r_dup))
    assert c3_gate.interleave_c3_bayesian(cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, max_rank=0) == []
