from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import metric_key
from casmi.models.generate import couple as gen_couple
from casmi.pipeline.crossfit import c3_pseudo_ms3


def test_clean_partner_specs_filters_tiny_glycosyl_junk() -> None:
    bank = {
        ("glycosyl", "CH4O2"): [("OCO", 0, 500)],
        ("glycosyl", "C2H6O2"): [("COCO", 0, 400)],
        ("glycosyl", "C5H10O5"): [("OC1COC(O)C(O)C1O", 0, 300)],
        ("glycosyl", "C6H12O6"): [("OCC1OC(O)C(O)C(O)C1O", 0, 1800)],
        ("acid", "CH2O2"): [("O=CO", 0, 600)],
        ("acid", "C5H8O2"): [("CC=C(C)C(=O)O", 0, 1200)],
    }
    specs = c3_pseudo_ms3.clean_partner_specs(bank)
    keys = {(r, f) for r, f, _, _ in specs}
    assert ("glycosyl", "CH4O2") not in keys
    assert ("glycosyl", "C2H6O2") not in keys
    assert ("acid", "CH2O2") not in keys
    assert ("glycosyl", "C5H10O5") in keys
    assert ("glycosyl", "C6H12O6") in keys
    assert ("acid", "C5H8O2") in keys


def test_detect_neutral_losses_and_couple_targeted_cores() -> None:
    baicalein = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    pentose = "OC1COC(O)C(O)C1O"
    truth = "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    bank = {("glycosyl", "C5H10O5"): [(pentose, p_site, 293)]}
    specs = c3_pseudo_ms3.clean_partner_specs(bank)
    nl_pent = specs[0][3]
    pmz = Descriptors.ExactMolWt(Chem.MolFromSmiles(truth)) + 1.007276
    ag_pmz = pmz - nl_pent
    q_scans = [
        {
            "precursor_mz": pmz,
            "adduct": "[M+H]+",
            "mz": np.array([103.054, 169.013, ag_pmz, pmz], dtype=np.float64),
            "intensity": np.array([0.2, 0.4, 1.0, 0.3], dtype=np.float32),
        }
    ]
    det = c3_pseudo_ms3.detect_neutral_losses(q_scans, specs)
    assert len(det) == 1
    assert det[0][0] == "glycosyl"
    assert det[0][1] == "C5H10O5"
    assert det[0][4] == 1.0

    prods = c3_pseudo_ms3.couple_targeted_cores([(baicalein, "glycosyl", "C5H10O5", 0.855)], bank)
    tk = metric_key(truth)
    assert any(metric_key(p[0]) == tk for p in prods)
    assert all(p[2] == "pms3:acetal:C5H10O5" and abs(p[3] - 0.855) < 1e-5 for p in prods)


def test_composite_pseudo_ms3_reaches_dipentoside() -> None:
    baicalein = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    pentose = "OC1COC(O)C(O)C1O"
    truth = "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(OC3OCC(O)C(O)C3O)c(O)c12"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    bank = {("glycosyl", "C5H10O5"): [(pentose, p_site, 293)]}
    cspecs = c3_pseudo_ms3.composite_partner_specs(bank)
    assert any(r == "comp:glycosyl+glycosyl" and f == "C5H10O5+C5H10O5" for r, f, _, _ in cspecs)
    prods = c3_pseudo_ms3.couple_targeted_cores([(baicalein, "comp:glycosyl+glycosyl", "C5H10O5+C5H10O5", 0.706)], bank, max_out=32, max_per_core=16)
    tk = metric_key(truth)
    assert any(metric_key(p[0]) == tk for p in prods)


def test_edit_conjugate_pseudo_ms3_reaches_phosphoethanolamine() -> None:
    specs = c3_pseudo_ms3.edit_conjugate_specs()
    assert any(r == "edit:attach:phosphoethanolamine" for r, _, _, _ in specs)
    assert abs(c3_pseudo_ms3.partner_nl_mass("edit:attach:phosphoethanolamine", "attach:phosphoethanolamine") - 123.0085) < 0.01
    prods = c3_pseudo_ms3.couple_targeted_cores(
        [("CC(C)O", "edit:attach:phosphoethanolamine", "attach:phosphoethanolamine", 0.908)],
        {},
        max_out=16,
        max_per_core=8,
    )
    assert len(prods) == 1
    assert prods[0][2] == "pms3:attach:phosphoethanolamine"
    assert abs(prods[0][3] - 0.908) < 1e-5


def test_detect_neutral_losses_cross_adduct_and_dehydrated() -> None:
    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    bank = {("glycosyl", "C5H10O5"): [(pentose, p_site, 293)]}
    specs = c3_pseudo_ms3.clean_partner_specs(bank)
    nl_pent = specs[0][3]
    base_mass = 402.0951
    pmz_nh4 = base_mass + 18.034374
    ag_mh = pmz_nh4 - 17.026549 - nl_pent
    q_nh4 = [
        {
            "precursor_mz": pmz_nh4,
            "adduct": "[M+NH4]+",
            "mz": np.array([103.05, 169.01, ag_mh, pmz_nh4], dtype=np.float64),
            "intensity": np.array([0.2, 0.3, 0.9, 0.2], dtype=np.float32),
        }
    ]
    det_nh4 = c3_pseudo_ms3.detect_neutral_losses(q_nh4, specs)
    assert len(det_nh4) == 1 and det_nh4[0][1] == "C5H10O5"

    pmz_mh = base_mass + 1.007276
    ag_dehyd = pmz_mh - nl_pent - c3_pseudo_ms3.M_H2O
    q_dehyd = [
        {
            "precursor_mz": pmz_mh,
            "adduct": "[M+H]+",
            "mz": np.array([103.05, 169.01, ag_dehyd, pmz_mh], dtype=np.float64),
            "intensity": np.array([0.2, 0.3, 0.8, 0.2], dtype=np.float32),
        }
    ]
    det_d = c3_pseudo_ms3.detect_neutral_losses(q_dehyd, specs)
    assert len(det_d) == 1 and det_d[0][1] == "C5H10O5"
