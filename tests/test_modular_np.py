"""Unit tests for `casmi.generate.modular_np` (Parts-Not-Wholes NP assembler)."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key
from casmi.generate.modular_np import (
    BLOCK_BY_NAME,
    PROTON,
    DonorRecord,
    ModularNPConfig,
    ModularNPIndex,
    QueryScan,
    SpectralDonorIndex,
    assemble_query,
    couple_donors,
    enumerate_tailoring_products,
    formula_to_vec,
)


def _rec(smiles: str, *, prior: float = 2.0, in_lib: bool = True, is_np: bool = True) -> DonorRecord:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    fm = CalcMolFormula(mol)
    fv = formula_to_vec(fm)
    assert fv is not None
    ik = Chem.MolToInchiKey(mol)[:14]
    return DonorRecord(
        ik14=ik,
        smiles=Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True),
        formula=fm,
        formula_vec=fv,
        mass=float(ExactMolWt(mol)),
        prior=prior,
        in_lib=in_lib,
        is_np=is_np,
    )


def test_tailoring_1step_and_2step_disaccharide_exact_formula():
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    isoquercitrin = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    rutin = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"

    truth_mk = metric_key(isoquercitrin)
    prods = enumerate_tailoring_products(
        quercetin,
        (BLOCK_BY_NAME["hexose"],),
        "C21H20O12",
        max_products=8,
    )
    assert len(prods) >= 3
    assert all(CalcMolFormula(Chem.MolFromSmiles(s)) == "C21H20O12" for s, _, _ in prods)
    assert truth_mk in {mk for _, mk, _ in prods}

    # 2-step disaccharide: Quercetin + hexose + deoxyhexose -> Rutin (6'-OH sugar linkage prioritized!)
    rutin_mk = metric_key(rutin)
    prods_rutin = enumerate_tailoring_products(
        quercetin,
        (BLOCK_BY_NAME["hexose"], BLOCK_BY_NAME["deoxyhexose"]),
        "C27H30O16",
        max_products=6,
    )
    assert len(prods_rutin) >= 2
    assert all(CalcMolFormula(Chem.MolFromSmiles(s)) == "C27H30O16" for s, _, _ in prods_rutin)
    assert rutin_mk in {mk for _, mk, _ in prods_rutin}


def test_couple_donors_amide_imide_and_ester_exact_formula():
    # Standard primary amine + carboxylic acid -> amide
    acid = "CCCCCCCC(=O)O"
    amine = "NCCc1c[nH]c2ccccc12"
    target = "CCCCCCCC(=O)NCCc1c[nH]c2ccccc12"
    tf = CalcMolFormula(Chem.MolFromSmiles(target))
    tmk = metric_key(target)
    prods = couple_donors(acid, amine, "amide", tf, max_products=4)
    assert len(prods) == 1
    assert prods[0][1] == tmk
    assert CalcMolFormula(Chem.MolFromSmiles(prods[0][0])) == tf

    # Imide fallback: secondary amide NH + carboxylic acid -> di-acylated imide
    sec_amide = "CC(=O)NCCc1ccccc1"
    imide_target = "CC(=O)N(CCc1ccccc1)C(=O)c1ccccc1"
    im_f = CalcMolFormula(Chem.MolFromSmiles(imide_target))
    im_mk = metric_key(imide_target)
    im_prods = couple_donors("O=C(O)c1ccccc1", sec_amide, "amide", im_f, max_products=4)
    assert any(mk == im_mk for _, mk, _ in im_prods)

    # Ester: benzoic acid + benzyl alcohol -> benzyl benzoate
    ester_target = "O=C(OCc1ccccc1)c1ccccc1"
    ef = CalcMolFormula(Chem.MolFromSmiles(ester_target))
    emk = metric_key(ester_target)
    eprods = couple_donors("O=C(O)c1ccccc1", "OCc1ccccc1", "ester", ef, max_products=4)
    assert any(mk == emk for _, mk, _ in eprods)


def test_assemble_query_lane1_lane2_adduct_and_exclusion():
    quercetin_smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    isoquercitrin_smi = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    acid_smi = "CCCCCCCC(=O)O"
    amine_smi = "NCCc1c[nH]c2ccccc12"
    amide_smi = "CCCCCCCC(=O)NCCc1c[nH]c2ccccc12"

    r_q = _rec(quercetin_smi, prior=3.0)
    r_iso = _rec(isoquercitrin_smi, prior=5.0)
    r_ac = _rec(acid_smi, prior=2.5)
    r_am = _rec(amine_smi, prior=2.5)

    donors = [r_q, r_am]
    cc_off = [0]
    cc_mz: list[float] = []
    cc_w: list[float] = []
    peaks_per = [
        ([303.050, 153.018, 229.050], [1.0, 0.7, 0.4]),
        ([144.081, 161.107, 117.070], [1.0, 0.6, 0.3]),
    ]
    for mzs, ws in peaks_per:
        cc_mz.extend(mzs)
        cc_w.extend(ws)
        cc_off.append(len(cc_mz))
        for _ in range(3):
            cc_off.append(len(cc_mz))

    spec_idx = SpectralDonorIndex(
        donor_ik14=[d.ik14 for d in donors],
        donor_mass=np.asarray([d.mass for d in donors], dtype=np.float64),
        cc_off=np.asarray(cc_off, dtype=np.int64),
        cc_mz=np.asarray(cc_mz, dtype=np.float32),
        cc_w=np.asarray(cc_w, dtype=np.float32),
    )
    index = ModularNPIndex([r_q, r_iso, r_ac, r_am], spectral_index=spec_idx)

    # 1. Lane 1 with [M+NH4]+ adduct (precursor shifted +18 Da, core ion still [C+H]+ = 303.050!)
    iso_m = float(ExactMolWt(Chem.MolFromSmiles(isoquercitrin_smi)))
    scan1 = QueryScan(
        precursor_mz=iso_m + 18.03382,
        polarity=1,
        mz=np.asarray([303.050, 153.018, 229.050], dtype=np.float64),
        intensity=np.asarray([1.0, 0.6, 0.3], dtype=np.float32),
        adduct="[M+NH4]+",
    )
    cands1 = assemble_query(
        [scan1],
        [("C21H20O12", 0.95)],
        index,
        exclude_ik14s={r_iso.ik14},
        cfg=ModularNPConfig(max_candidates=32),
    )
    assert len(cands1) <= 32
    assert len({c.metric_key for c in cands1}) == len(cands1)
    assert metric_key(isoquercitrin_smi) in {c.metric_key for c in cands1}
    # Verify vectorized score buffer resets cleanly to exact 0
    assert float(np.abs(spec_idx._score_buf).max()) == 0.0

    # Excluding the required core blocks reconstruction
    cands1_blocked = assemble_query(
        [scan1],
        [("C21H20O12", 0.95)],
        index,
        exclude_ik14s={r_iso.ik14, r_q.ik14},
        cfg=ModularNPConfig(max_candidates=32),
    )
    assert metric_key(isoquercitrin_smi) not in {c.metric_key for c in cands1_blocked}

    # 2. Lane 2 amide conjugate with strict exclusion of truth from donor lookup
    am_m = float(ExactMolWt(Chem.MolFromSmiles(amide_smi)))
    scan2 = QueryScan(
        precursor_mz=am_m + PROTON,
        polarity=1,
        mz=np.asarray([144.081, 161.107, 127.112, am_m + PROTON], dtype=np.float64),
        intensity=np.asarray([1.0, 0.7, 0.5, 0.3], dtype=np.float32),
    )
    am_f = CalcMolFormula(Chem.MolFromSmiles(amide_smi))
    am_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(amide_smi))[:14]
    cands2 = assemble_query(
        [scan2],
        [(am_f, 0.95)],
        index,
        exclude_ik14s={am_ik14},
        cfg=ModularNPConfig(max_candidates=32),
    )
    assert len(cands2) <= 32
    assert metric_key(amide_smi) in {c.metric_key for c in cands2}
    assert float(np.abs(spec_idx._score_buf).max()) == 0.0
