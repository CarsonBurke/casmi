from __future__ import annotations

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import c3_guided


def test_rgroup_exchange_recovers_non_hardcoded_swap() -> None:
    vocab = {"C2H5": [("*CC", 2, 100)], "C3H5": [("*C1CC1", 3, 100)]}
    seed = "CCc1ccc(O)cc1"
    out = c3_guided.expand_rgroup_exchange([seed], ["C9H10O"], vocab)
    keys = {k for _, k, _ in out}
    assert metric_key("Oc1ccc(C2CC2)cc1") in keys


def test_isomer_moves_and_derivative_exclusion() -> None:
    outs = c3_guided.expand_isomer_moves(["Cc1ccc(O)cc1"])
    keys = {k for _, k, _ in outs}
    assert metric_key("Cc1cccc(O)c1") in keys
    assert c3_guided.is_derivative_seed_leak("COc1ccccc1", "Oc1ccccc1", "detach") is True
    assert c3_guided.is_derivative_seed_leak("Oc1ccccc1", "COc1ccccc1", "attach") is False


def test_expand_retrosynthetic_couple_swaps_ester_partner() -> None:
    from casmi.core.chem import formula_vector, parse_formula

    seed = "CC(=O)Oc1ccccc1"
    discs = c3_guided.gen_couple.hydrolyse("CCC(=O)Oc1ccccc1")
    assert discs
    _, e_smi, e_site, _, _ = discs[0]
    bank = {("acid", "C3H6O2"): [(e_smi, e_site, 100)]}
    tf = formula_vector(parse_formula("C9H10O2"))
    outs = c3_guided.expand_retrosynthetic_couple([seed], [tf], bank, max_out=16)
    got_keys = {k for _, k, _ in outs}
    expected = c3_guided.metric_key("CCC(=O)Oc1ccccc1")
    expected_k = expected.decode() if isinstance(expected, bytes) else str(expected)
    assert expected_k in got_keys


def test_c3_gate_protects_c1_and_high_iso_catalogue() -> None:
    import numpy as np

    from casmi.pipeline.crossfit import c3_gate

    s1 = np.array([10.0, 10.0])
    cr = np.array([2.0, 2.0])
    iso = np.array([0.8, -0.5])
    an = np.array([0.5, 0.5])
    sc_c3 = c3_gate.c3_candidate_scores(s1, cr, iso, an, c1_prob=0.0, cat_top1_iso=-0.2, cat_top1_prior=0.0)
    sc_c1 = c3_gate.c3_candidate_scores(s1, cr, iso, an, c1_prob=0.95, cat_top1_iso=0.9, cat_top1_prior=2.0)
    assert sc_c3[0] > sc_c1[0] + 10.0
    assert sc_c3[0] > sc_c3[1] + 5.0


def test_direct_couple_and_post_fusion_splice() -> None:
    import numpy as np

    from casmi.core.chem import formula_vector, parse_formula
    from casmi.pipeline.crossfit import c3_gate

    discs = c3_guided.gen_couple.hydrolyse("CC(=O)Oc1ccccc1")
    assert discs
    _, e_smi, e_site, _, _ = discs[0]
    bank = {("acid", "C2H4O2"): [(e_smi, e_site, 100)]}
    tf = formula_vector(parse_formula("C8H8O2"))
    outs = c3_guided.expand_direct_couple(["Oc1ccccc1"], [tf], bank, max_out=8)
    expected = c3_guided.metric_key("CC(=O)Oc1ccccc1")
    expected_k = expected.decode() if isinstance(expected, bytes) else str(expected)
    assert expected_k in {k for _, k, _ in outs}

    cat = ["C0", "C1", "C2", "C3", "C4", "C5"]
    sp_prot = c3_gate.splice_c3_post_fusion(
        cat,
        cat_top1_sc=20.0,
        cat_top1_iso=6.0,
        gen_keys=["G0", "G1"],
        gen_s1=np.array([15.0, 12.0]),
        gen_cross=np.array([2.0, 1.0]),
        gen_iso=np.array([7.0, 3.0]),
        gen_an=np.array([0.2, 0.1]),
        c1_prob=0.9,
    )
    assert sp_prot[:4] == ["C0", "C1", "C2", "C3"]
    assert "G0" in sp_prot[:6]

    sp_prom = c3_gate.splice_c3_post_fusion(
        cat,
        cat_top1_sc=20.0,
        cat_top1_iso=1.0,
        gen_keys=["G0"],
        gen_s1=np.array([18.0]),
        gen_cross=np.array([3.0]),
        gen_iso=np.array([6.0]),
        gen_an=np.array([0.5]),
        c1_prob=0.02,
    )
    assert sp_prom[0] == "G0"
