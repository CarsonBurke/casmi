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


def test_search_pseudo_ms3_cores_checks_sim_before_metric_key(monkeypatch) -> None:
    from types import SimpleNamespace

    enol = "CC(O)=CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = str(metric_key(enol))
    assert enol_ik != canon_mk
    mass_e = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(enol)))
    ag_pmz = mass_e + 1.007276

    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    specs = c3_pseudo_ms3.clean_partner_specs({("glycosyl", "C5H10O5"): [(pentose, p_site, 300)]})
    nl_da = float(specs[0][3])

    fake_pidx = SimpleNamespace(
        row_ids=np.array([0, 1, 2], dtype=np.int64),
        keys=np.asarray(["DEC_KEY_1", "DEC_KEY_2", enol_ik], dtype=object),
        ik14s=np.asarray(["DEC_KEY_1", "DEC_KEY_2", enol_ik], dtype=object),
        adducts=np.asarray(["[M+H]+", "[M+H]+", "[M+H]+"], dtype=object),
        pmz=np.array([ag_pmz, ag_pmz + 0.002, ag_pmz - 0.001], dtype=np.float64),
        mz=np.array(
            [
                55.05, 67.05, 79.05,
                53.04, 65.04, 77.04,
                43.02, 85.03, 99.04,
            ],
            dtype=np.float32,
        ),
        inten=np.array([0.4, 0.7, 1.0, 0.4, 0.7, 1.0, 0.5, 0.8, 1.0], dtype=np.float32),
        off=np.array([0, 3, 6, 9], dtype=np.int64),
    )
    fake_an = SimpleNamespace(
        by_pol={1: fake_pidx},
        ref_smiles={
            "DEC_KEY_1": "CCC(=O)CC",
            "DEC_KEY_2": "CCCC(=O)C",
            enol_ik: enol,
        },
    )
    pms3_idx = c3_pseudo_ms3.AnalogPseudoMS3Index(fake_an)

    q_scans = {
        "Q1": [
            {
                "precursor_mz": ag_pmz + nl_da,
                "adduct": "[M+H]+",
                "mz": np.array([43.02, 85.03, 99.04, ag_pmz], dtype=np.float64),
                "intensity": np.array([0.5, 0.8, 1.0, 1.0], dtype=np.float32),
            }
        ]
    }
    det = {"Q1": c3_pseudo_ms3.detect_neutral_losses(q_scans["Q1"], specs)}
    assert len(det["Q1"]) == 1

    mk_calls: list[str] = []

    def _spy_mk(smi: str) -> str:
        mk_calls.append(smi)
        return str(metric_key(smi))

    monkeypatch.setattr(c3_pseudo_ms3, "_cached_metric_key", _spy_mk)

    hits_open = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {}, analog_index=pms3_idx)
    assert len(hits_open["Q1"]) == 1
    assert hits_open["Q1"][0][0] == enol_ik
    assert mk_calls == []

    hits_excl = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {"Q1": {canon_mk}}, analog_index=pms3_idx)
    assert hits_excl["Q1"] == []
    assert mk_calls == [enol]


def test_detect_neutral_losses_scales_tolerance_for_high_mass() -> None:
    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    specs = c3_pseudo_ms3.clean_partner_specs({("glycosyl", "C5H10O5"): [(pentose, p_site, 293)]})
    nl_pent = specs[0][3]
    pmz = 1350.6250
    ag_pmz = pmz - nl_pent + 0.024
    q_scans = [
        {
            "precursor_mz": pmz,
            "adduct": "[M+H]+",
            "mz": np.array([150.1, 250.1, ag_pmz, pmz], dtype=np.float64),
            "intensity": np.array([0.3, 0.2, 1.0, 0.3], dtype=np.float32),
        }
    ]
    det = c3_pseudo_ms3.detect_neutral_losses(q_scans, specs, mz_tol=0.02)
    assert len(det) == 1
    assert det[0][1] == "C5H10O5"


def test_search_pseudo_ms3_cores_pairs_h2o_shift_only_with_dehydrated_adduct() -> None:
    from types import SimpleNamespace

    core_smi = "Oc1ccccc1C(=O)O"
    core_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(core_smi)))
    dehyd_pmz = core_mass - c3_pseudo_ms3.M_H2O + 1.007276
    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    specs = c3_pseudo_ms3.clean_partner_specs({("glycosyl", "C5H10O5"): [(pentose, p_site, 300)]})
    nl_da = float(specs[0][3])

    fake_pidx = SimpleNamespace(
        row_ids=np.array([0, 1], dtype=np.int64),
        keys=np.asarray(["WRONG_MH_KEY", "RIGHT_DEHYD_KEY"], dtype=object),
        ik14s=np.asarray(["WRONG_MH_KEY", "RIGHT_DEHYD_KEY"], dtype=object),
        adducts=np.asarray(["[M+H]+", "[M-H2O+H]+"], dtype=object),
        pmz=np.array([dehyd_pmz, dehyd_pmz], dtype=np.float64),
        mz=np.array([65.0, 93.0, 121.0, 65.0, 93.0, 121.0], dtype=np.float32),
        inten=np.array([0.4, 0.8, 1.0, 0.4, 0.8, 1.0], dtype=np.float32),
        off=np.array([0, 3, 6], dtype=np.int64),
    )
    fake_an = SimpleNamespace(
        by_pol={1: fake_pidx},
        ref_smiles={"WRONG_MH_KEY": "c1ccccc1O", "RIGHT_DEHYD_KEY": core_smi},
    )
    pms3_idx = c3_pseudo_ms3.AnalogPseudoMS3Index(fake_an)
    q_scans = {
        "Q1": [
            {
                "precursor_mz": core_mass + nl_da + 1.007276,
                "adduct": "[M+H]+",
                "mz": np.array([65.0, 93.0, 121.0, dehyd_pmz], dtype=np.float64),
                "intensity": np.array([0.4, 0.8, 1.0, 0.9], dtype=np.float32),
            }
        ]
    }
    det = {"Q1": c3_pseudo_ms3.detect_neutral_losses(q_scans["Q1"], specs)}
    assert len(det["Q1"]) == 1
    hits = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {}, analog_index=pms3_idx)
    hit_keys = [h[0] for h in hits["Q1"]]
    assert hit_keys == ["RIGHT_DEHYD_KEY"]
