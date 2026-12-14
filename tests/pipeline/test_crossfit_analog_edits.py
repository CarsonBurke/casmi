from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import analog_edits as ae

EDIT_BY_NAME = {e.name: e for e in ae.ALL_EDITS}


def _keys(smis: set[str]) -> set[str]:
    out = set()
    for s in smis:
        mk = metric_key(s)
        if mk:
            out.add(mk.decode() if isinstance(mk, bytes) else str(mk))
    return out


def test_o_to_nh_real_c3_pair() -> None:
    ref = "CC1(O)CCN(C(=O)NC2Cc3ccccc3C2N)CC1"
    truth = "CC1(N)CCN(C(=O)NC2Cc3ccccc3C2N)CC1"
    out = ae.apply_extended_edit(ref, EDIT_BY_NAME["swap:O_to_NH"])
    assert metric_key(truth) in _keys(out)


def test_detach_fluoro_real_c3_pair() -> None:
    ref = "COCC1(C(=O)O)CCCN1S(=O)(=O)c1cncc(F)c1"
    truth = "COCC1(C(=O)O)CCCN1S(=O)(=O)c1cccnc1"
    out = ae.apply_extended_edit(ref, EDIT_BY_NAME["detach:fluoro"])
    assert metric_key(truth) in _keys(out)


def test_move_ring_n_real_c3_pair() -> None:
    ref = "Cc1noc(C2CCCOC2C2CCN(c3ccnc(C(C)(C)C)n3)CC2)n1"
    truth = "Cc1noc(C2CCCOC2C2CCN(c3nccc(C(C)(C)C)n3)CC2)n1"
    out = ae.apply_extended_edit(ref, EDIT_BY_NAME["move:ring_N"])
    assert metric_key(truth) in _keys(out)


def test_ch_to_n_and_back() -> None:
    ref = "c1ccccc1"
    e_fwd = EDIT_BY_NAME["swap:CH_to_N"]
    e_rev = EDIT_BY_NAME["swap:N_to_CH"]
    pyrs = ae.apply_extended_edit(ref, e_fwd)
    assert "c1ccncc1" in pyrs
    backs = ae.apply_extended_edit("c1ccncc1", e_rev)
    assert "c1ccccc1" in backs


def test_exact_mass_conservation_across_extended_edits() -> None:
    probes = [
        ("c1ccc(F)cc1O", "detach:fluoro"),
        ("c1ccc(F)cc1O", "swap:F_to_Cl"),
        ("c1ccc(F)cc1O", "swap:O_to_NH"),
        ("c1ccc(F)cc1O", "swap:CH_to_N"),
        ("c1ccccc1", "attach:fluoro"),
        ("c1ccccc1", "attach:chloro"),
        ("c1ccccc1", "attach:amino"),
        ("c1ccccc1", "attach:ethyl"),
        ("c1ccccc1", "attach:carboxyl"),
        ("c1ccccc1", "attach:cyano"),
        ("c1ccccc1", "attach:trifluoromethyl"),
        ("CCCCCC", "oxo:CH2_to_CO"),
        ("CCC(=O)CC", "oxo:CO_to_CH2"),
        ("CC=CC", "hyd:add_H2O"),
        ("CCC(O)C", "hyd:rem_H2O"),
        ("Cc1ccncc1", "move:ring_N"),
    ]
    for smi, ename in probes:
        e = EDIT_BY_NAME[ename]
        outs = ae.apply_extended_edit(smi, e)
        assert len(outs) > 0, f"{ename} produced no outputs on {smi}"
        m0 = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
        for gs in outs:
            m1 = Descriptors.ExactMolWt(Chem.MolFromSmiles(gs))
            assert (m1 - m0) == pytest.approx(e.mass, abs=1e-4), f"{ename}: {m1 - m0} != {e.mass}"


def test_targeted_2edits_mass_conservation() -> None:
    smi = "c1ccccc1"
    m0 = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
    for dm in (28.03130, 30.01056):
        outs = ae.apply_targeted_2edits(smi, dm, 0.015)
        assert len(outs) > 0
        for gs, _ in outs:
            m1 = Descriptors.ExactMolWt(Chem.MolFromSmiles(gs))
            assert (m1 - m0) == pytest.approx(dm, abs=0.015)


def test_attach_extra_chiral_and_aromatic_nh() -> None:
    e_fl = EDIT_BY_NAME["attach:fluoro"]
    chiral_out = ae.apply_extended_edit("C[C@H](O)N", e_fl)
    assert any("F" in s and Chem.MolFromSmiles(s) is not None for s in chiral_out)
    assert any(
        abs(Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) - Descriptors.ExactMolWt(Chem.MolFromSmiles("C[C@H](O)N")) - e_fl.mass) < 1e-4
        for s in chiral_out
    )
    nh_out = ae.apply_extended_edit("c1c[nH]cc1", EDIT_BY_NAME["attach:ethyl"])
    assert any(Chem.MolToSmiles(Chem.MolFromSmiles(s)) == "CCn1cccc1" for s in nh_out)


def test_detach_ethyl_asymmetric_pair() -> None:
    e_det = EDIT_BY_NAME["detach:ethyl"]
    ref = "CCc1ccc(O)cc1"
    outs = ae.apply_extended_edit(ref, e_det)
    assert metric_key("Oc1ccccc1") in _keys(outs)
    ref_sym = "CCC(O)CC"
    outs_b = ae.apply_extended_edit(ref_sym, e_det)
    assert metric_key("CCCO") in _keys(outs_b)


def test_expanded_biochemical_edits_and_regioisomer_shifts() -> None:
    assert metric_key("CCCCCCCC(=O)O") in _keys(ae.apply_extended_edit("CCCCCC(=O)O", EDIT_BY_NAME["chain:elongate_C2H4"]))
    assert metric_key("CCCCCC(=O)O") in _keys(ae.apply_extended_edit("CCCCCCCC(=O)O", EDIT_BY_NAME["chain:shorten_C2H4"]))
    assert metric_key("CC1CCCC(O)CCCCCc2cc(O)cc(O)c2C(=O)O1") in _keys(
        ae.apply_extended_edit("CC1CCCC(O)CCCc2cc(O)cc(O)c2C(=O)O1", EDIT_BY_NAME["chain:elongate_C2H4"])
    )
    assert metric_key("Oc1ccccc1") in _keys(ae.apply_extended_edit("Cc1ccccc1", EDIT_BY_NAME["swap:CH2_to_O"]))
    assert metric_key("Cc1ccccc1") in _keys(ae.apply_extended_edit("Oc1ccccc1", EDIT_BY_NAME["swap:O_to_CH2"]))
    assert metric_key("COc1ccccc1") in _keys(ae.apply_extended_edit("Cc1ccccc1", EDIT_BY_NAME["oxy:add_O"]))
    assert metric_key("Cc1ccccc1") in _keys(ae.apply_extended_edit("COc1ccccc1", EDIT_BY_NAME["oxy:rem_O"]))
    assert metric_key("CC1OC1C") in _keys(ae.apply_extended_edit("CC=CC", EDIT_BY_NAME["oxy:add_O"]))
    assert metric_key("CC=CC") in _keys(ae.apply_extended_edit("CC1OC1C", EDIT_BY_NAME["oxy:rem_O"]))
    assert metric_key("O=C(O)c1ccccc1") in _keys(ae.apply_extended_edit("Cc1ccccc1", EDIT_BY_NAME["carbox:Me_to_COOH"]))
    assert metric_key("Cc1ccccc1") in _keys(ae.apply_extended_edit("O=C(O)c1ccccc1", EDIT_BY_NAME["carbox:COOH_to_Me"]))
    assert metric_key("COc1ccccc1") in _keys(ae.apply_extended_edit("COC(=O)c1ccccc1", EDIT_BY_NAME["carb:rem_CO"]))
    assert metric_key("COC(=O)c1ccccc1") in _keys(ae.apply_extended_edit("COc1ccccc1", EDIT_BY_NAME["carb:add_CO"]))
    assert metric_key("O=C(O)CCCCO") in _keys(ae.apply_extended_edit("O=C1CCCCO1", EDIT_BY_NAME["hyd:add_H2O"]))
    assert metric_key("O=C1CCCCO1") in _keys(ae.apply_extended_edit("O=C(O)CCCCO", EDIT_BY_NAME["hyd:rem_H2O"]))
    assert metric_key("CC=CCC") in _keys(ae.apply_extended_edit("C=CCCC", EDIT_BY_NAME["move:double_bond"]))
    assert metric_key("CC(=O)CCC") in _keys(ae.apply_extended_edit("CCC(=O)CC", EDIT_BY_NAME["move:carbonyl"]))
    assert metric_key("COc1ccc(OC(=O)C)c(O)c1") in _keys(
        ae.apply_extended_edit("CC(=O)Oc1ccc(OC)c(O)c1", EDIT_BY_NAME["move:swap_O_groups"])
    )
    assert metric_key("O=C(O)CNC(=O)c1ccccc1") in _keys(
        ae.apply_extended_edit("O=C(O)c1ccccc1", EDIT_BY_NAME["conj:add_gly"])
    )
    assert metric_key("O=C(O)c1ccccc1") in _keys(
        ae.apply_extended_edit("O=C(O)CNC(=O)c1ccccc1", EDIT_BY_NAME["conj:rem_gly"])
    )
