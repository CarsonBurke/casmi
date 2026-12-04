"""Unit tests for `casmi.generate.modular_np` (Parts-Not-Wholes NP assembler)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.aligned.analog_store import N_CARRIERS, carrier_of_adduct
from casmi.chem import metric_key
from casmi.generate.donor_retriever import (
    ConjugateDonorRetriever,
    DonorEmbeddingBank,
    DonorRetrieverConfig,
    multi_positive_infonce,
    pack_query_scans_for_retriever,
)
from casmi.generate.modular_np import (
    BLOCK_BY_NAME,
    M_H2O,
    PROTON,
    DonorRecord,
    ModularCandidate,
    ModularNPConfig,
    ModularNPIndex,
    QueryScan,
    SpectralDonorIndex,
    _cleavage_evidence_peaks,
    _merge_lane_candidates,
    _resolve_pair_cleavage_support,
    assemble_query,
    couple_donors,
    enumerate_tailoring_products,
    finalize_batch_candidates,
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
    # Verify thread-local score buffer resets cleanly to exact 0
    assert float(np.abs(spec_idx._get_thread_score_buf()).max()) == 0.0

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
    assert float(np.abs(spec_idx._get_thread_score_buf()).max()) == 0.0


def _write_minimal_assets(
    root: Path,
    *,
    db_rows: list[dict],
    hyd_rows: list[dict],
    lib_rows: list[dict] | None = None,
) -> None:
    """Create minimal on-disk assets for testing ``ModularNPIndex.load_default``."""
    dstore = root / "cache/specgen_v4_donor_store_v4clean"
    dstore.mkdir(parents=True, exist_ok=True)
    lib_dir = root / "library_open_v2"
    lib_dir.mkdir(parents=True, exist_ok=True)
    db_dir = root / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    hyd_dir = root / "cache/rdkit-2026.03.3/hydrolysis_11c0c43a7547"
    hyd_dir.mkdir(parents=True, exist_ok=True)

    lib_rows = lib_rows or []
    if lib_rows:
        pl.DataFrame(
            {
                "donor_idx": list(range(len(lib_rows))),
                "key": [r["key"] for r in lib_rows],
                "mass": [r["mass"] for r in lib_rows],
            }
        ).write_parquet(dstore / "donor_keys.parquet")
        pl.DataFrame(lib_rows).write_parquet(lib_dir / "structures.parquet")
    else:
        pl.DataFrame(
            schema={"donor_idx": pl.Int32, "key": pl.String, "mass": pl.Float64}
        ).write_parquet(dstore / "donor_keys.parquet")
        pl.DataFrame(
            schema={
                "key": pl.String,
                "smiles": pl.String,
                "formula": pl.String,
                "mass": pl.Float64,
                "n_spectra": pl.UInt32,
            }
        ).write_parquet(lib_dir / "structures.parquet")

    n_d = len(lib_rows)
    np.save(dstore / "donor_cc_off.npy", np.zeros(n_d * N_CARRIERS + 1, dtype=np.int64))
    np.save(dstore / "donor_cc_mz.npy", np.empty(0, dtype=np.float32))
    np.save(dstore / "donor_cc_w.npy", np.empty(0, dtype=np.float32))
    np.save(dstore / "donor_mass.npy", np.asarray([r["mass"] for r in lib_rows], dtype=np.float64))

    pl.DataFrame(db_rows).write_parquet(db_dir / "structures.parquet")
    pl.DataFrame(
        hyd_rows,
        schema={
            "smiles": pl.String,
            "kind": pl.List(pl.String),
            "e_smiles": pl.List(pl.String),
            "e_site": pl.List(pl.Int32),
            "n_smiles": pl.List(pl.String),
            "n_site": pl.List(pl.Int32),
        },
    ).write_parquet(hyd_dir / "0000.parquet")


def _db_row(smiles: str, *, is_np: bool = True, lit: int = 5) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    return {
        "ik14": Chem.MolToInchiKey(mol)[:14],
        "smiles": smiles,
        "formula": CalcMolFormula(mol),
        "mono": float(ExactMolWt(mol)),
        "in_coconut": is_np,
        "in_lotus": False,
        "np_likeness": 1.0 if is_np else 0.0,
        "coconut_organisms": 1 if is_np else 0,
        "lotus_organisms": 0,
        "pc_literature": float(lit),
        "pc_synonyms": 1,
    }


def test_p1_1_v4_embargo_required_and_blocks_db_and_hydrolysis(tmp_path: Path):
    # Keto/enol tautomer pair: acetylacetone keto vs enol (different raw ik14, same metric_key)
    keto = "CC(=O)CC(=O)C"
    enol = "CC(O)=CC(=O)C"
    mk_keto = metric_key(keto)
    assert mk_keto == metric_key(enol)
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(keto))[:14] != Chem.MolToInchiKey(
        Chem.MolFromSmiles(enol)
    )[:14]

    # Two NP parents; one is embargoed via its tautomer metric_key!
    parent_embargoed = enol
    parent_clean = "CC(=O)Oc1ccccc1"
    part_only_via_embargo = "O=C(O)CCCc1ccccc1"  # needs >=2 surviving non-embargoed parents

    _write_minimal_assets(
        tmp_path,
        db_rows=[_db_row(parent_embargoed, is_np=True), _db_row(parent_clean, is_np=True)],
        hyd_rows=[
            {
                "smiles": parent_embargoed,
                "kind": ["ester"],
                "e_smiles": [part_only_via_embargo],
                "e_site": [0],
                "n_smiles": [],
                "n_site": [],
            },
            {
                "smiles": parent_clean,
                "kind": ["ester"],
                "e_smiles": [part_only_via_embargo],
                "e_site": [0],
                "n_smiles": [],
                "n_site": [],
            },
        ],
    )

    # Without V4 embargo files or explicit v4_embargo_keys, v4_clean=True must fail closed!
    with pytest.raises(FileNotFoundError, match="V4 embargo"):
        ModularNPIndex.load_default(tmp_path, v4_clean=True)

    # Empty embargo set must also be rejected!
    with pytest.raises(ValueError, match="non-empty"):
        ModularNPIndex.load_default(tmp_path, v4_clean=True, v4_embargo_keys=set())

    # With verified V4 embargo containing mk_keto:
    # 1. enol (tautomer of keto) is excluded BEFORE indexing.
    # 2. part_only_via_embargo now has only 1 surviving parent (<2), so it is NOT derived!
    idx = ModularNPIndex.load_default(tmp_path, v4_clean=True, v4_embargo_keys={mk_keto})
    assert idx.lookup_formula("C5H8O2", exclude_ik14s=set()) == []
    part_fm = CalcMolFormula(Chem.MolFromSmiles(part_only_via_embargo))
    assert idx.lookup_formula(part_fm, exclude_ik14s=set()) == []
    # Clean parent remains available
    assert len(idx.lookup_formula(CalcMolFormula(Chem.MolFromSmiles(parent_clean)), exclude_ik14s=set())) == 1


def test_p1_2_tautomer_exclusion_and_hydrolysis_parent_exclusion():
    # Part A: keto-enol tautomer exclusion by canonical metric_key (even when DonorRecord has raw ik14)
    enol_smi = "CC(O)=CC(=O)C"
    keto_smi = "CC(=O)CC(=O)C"
    keto_mk = metric_key(keto_smi)
    enol_rec = _rec(enol_smi, prior=3.0)
    assert enol_rec.ik14 != keto_mk  # raw ik14 differs from canonical tautomer metric_key

    # Part B: hydrolysis parts retaining parent metric_keys
    p1, p2, p3 = "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"
    part_2p_smi = "O=C(O)CCCCc1ccccc1"
    part_3p_smi = "O=C(O)CCCCCc1ccccc1"
    m2 = Chem.MolFromSmiles(part_2p_smi)
    m3 = Chem.MolFromSmiles(part_3p_smi)
    rec_2p = DonorRecord(
        ik14=Chem.MolToInchiKey(m2)[:14],
        smiles=part_2p_smi,
        formula=CalcMolFormula(m2),
        formula_vec=formula_to_vec(CalcMolFormula(m2)),
        mass=float(ExactMolWt(m2)),
        prior=0.65 + 0.22 * float(np.log1p(2.0)),
        in_lib=False,
        is_np=True,
        is_hydro_part=True,
        parent_mkeys=frozenset({p1, p2}),
        hydro_min_parents=2,
    )
    rec_3p = DonorRecord(
        ik14=Chem.MolToInchiKey(m3)[:14],
        smiles=part_3p_smi,
        formula=CalcMolFormula(m3),
        formula_vec=formula_to_vec(CalcMolFormula(m3)),
        mass=float(ExactMolWt(m3)),
        prior=0.65 + 0.22 * float(np.log1p(3.0)),
        in_lib=False,
        is_np=True,
        is_hydro_part=True,
        parent_mkeys=frozenset({p1, p2, p3}),
        hydro_min_parents=2,
    )

    idx = ModularNPIndex([enol_rec, rec_2p, rec_3p])

    # Tautomer excluded from formula and mass lookups when excluding canonical metric_key
    assert len(idx.lookup_formula(enol_rec.formula, exclude_ik14s=set())) == 1
    assert idx.lookup_formula(enol_rec.formula, exclude_ik14s={keto_mk}) == []
    assert idx.lookup_mass_window(enol_rec.mass, exclude_ik14s={keto_mk}) == []

    # Hydrolysis part with 2 parents {p1, p2} is dropped when p1 is excluded (remaining=1 < min 2)
    assert len(idx.lookup_formula(rec_2p.formula, exclude_ik14s=set())) == 1
    assert idx.lookup_formula(rec_2p.formula, exclude_ik14s={p1}) == []
    assert idx.lookup_mass_window(rec_2p.mass, exclude_ik14s={p1}) == []

    # Hydrolysis part with 3 parents {p1, p2, p3}: excluding p1 keeps it (remaining=2 >= 2)
    # AND lowers its effective prior from log1p(3) to log1p(2)!
    assert len(idx.lookup_formula(rec_3p.formula, exclude_ik14s={p1})) == 1
    assert idx.effective_prior(rec_3p, {p1}) == pytest.approx(0.65 + 0.22 * float(np.log1p(2.0)))
    assert idx.effective_prior(rec_3p, {p1}) < rec_3p.prior
    # Excluding 2 of 3 parents drops it (remaining=1 < 2)
    assert idx.lookup_formula(rec_3p.formula, exclude_ik14s={p1, p2}) == []


def test_p2_1_pos_k_carrier_stays_positive():
    assert carrier_of_adduct("[M+K]+") == 2
    assert carrier_of_adduct("[M-H]-") == 3

    # Donor 0: peaks ONLY in slot 2 (pos_K)
    # Donor 1: peaks ONLY in slot 3 (neg_H)
    cc_off = [0, 0, 0, 2, 2, 2, 2, 2, 4]
    cc_mz = np.asarray([211.050, 315.100, 189.030, 275.080], dtype=np.float32)
    cc_w = np.asarray([1.0, 0.7, 1.0, 0.6], dtype=np.float32)

    spec_idx = SpectralDonorIndex(
        donor_ik14=["DONORPOSK00001", "DONORNEGH00002"],
        donor_mass=np.asarray([300.0, 300.0], dtype=np.float64),
        cc_off=np.asarray(cc_off, dtype=np.int64),
        cc_mz=cc_mz,
        cc_w=cc_w,
    )

    # Positive query matching donor 0's pos_K peaks
    q_pos_mz = np.asarray([211.050, 315.100], dtype=np.float64)
    q_pos_w = np.asarray([1.0, 0.7], dtype=np.float32)
    q_pos_sw = np.sqrt(q_pos_w) / float(np.linalg.norm(np.sqrt(q_pos_w)))

    pos_hits = spec_idx.retrieve_subspectrum_donors(
        q_pos_mz, q_pos_w, polarity=1, max_donor_mass=400.0, exclude_ik14s=set()
    )
    assert [d for d, _ in pos_hits] == [0]
    cos_pos_d0, _ = spec_idx.score_donor_cosine("DONORPOSK00001", q_pos_mz, q_pos_sw, polarity=1)
    cos_pos_d1, _ = spec_idx.score_donor_cosine("DONORNEGH00002", q_pos_mz, q_pos_sw, polarity=1)
    assert cos_pos_d0 > 0.99
    assert cos_pos_d1 == 0.0

    # Negative query with donor 0's pos_K peaks must NOT retrieve donor 0 or score it!
    neg_hits_posk = spec_idx.retrieve_subspectrum_donors(
        q_pos_mz, q_pos_w, polarity=-1, max_donor_mass=400.0, exclude_ik14s=set()
    )
    assert neg_hits_posk == []
    cos_neg_d0, _ = spec_idx.score_donor_cosine("DONORPOSK00001", q_pos_mz, q_pos_sw, polarity=-1)
    assert cos_neg_d0 == 0.0

    # Negative query matching donor 1's neg_H peaks retrieves ONLY donor 1
    q_neg_mz = np.asarray([189.030, 275.080], dtype=np.float64)
    q_neg_w = np.asarray([1.0, 0.6], dtype=np.float32)
    q_neg_sw = np.sqrt(q_neg_w) / float(np.linalg.norm(np.sqrt(q_neg_w)))
    neg_hits = spec_idx.retrieve_subspectrum_donors(
        q_neg_mz, q_neg_w, polarity=-1, max_donor_mass=400.0, exclude_ik14s=set()
    )
    assert [d for d, _ in neg_hits] == [1]
    cos_neg_d1, _ = spec_idx.score_donor_cosine("DONORNEGH00002", q_neg_mz, q_neg_sw, polarity=-1)
    assert cos_neg_d1 > 0.99


def test_p2_2_single_peak_no_two_piece_bonus():
    acid_smi = "CCCCCCCC(=O)O"
    amine_smi = "NCCc1c[nH]c2ccccc12"
    amide_smi = "CCCCCCCC(=O)NCCc1c[nH]c2ccccc12"
    r_ac = _rec(acid_smi, prior=2.5, in_lib=False)
    r_am = _rec(amine_smi, prior=2.5, in_lib=False)
    t_mass = float(ExactMolWt(Chem.MolFromSmiles(amide_smi)))
    t_formula = CalcMolFormula(Chem.MolFromSmiles(amide_smi))
    cfg = ModularNPConfig()

    # Only [amine + H]+ observed (even repeated in 2 scans at different CEs).
    # Mathematically this equals ref_pmz - (M_acid - M_H2O), so it matches BOTH pieces!
    ion_am = r_am.mass + PROTON
    scans_single = [
        (np.asarray([ion_am], dtype=np.float64), np.asarray([1.0], dtype=np.float32), t_mass + PROTON, 1),
        (np.asarray([ion_am], dtype=np.float64), np.asarray([0.8], dtype=np.float32), t_mass + PROTON, 1),
    ]
    ev_am = _cleavage_evidence_peaks(scans_single, t_mass, r_am.mass, cfg)
    ev_ac = _cleavage_evidence_peaks(scans_single, t_mass, r_ac.mass, cfg)
    assert len(ev_am) == 1 and len(ev_ac) == 1
    cl_a1, cl_b1, distinct1 = _resolve_pair_cleavage_support(ev_am, ev_ac, cfg)
    assert not distinct1
    assert cl_a1 > 0.0 and cl_b1 == 0.0

    # Adding a genuinely distinct observed ion [acid - H2O + H]+ enables the two-piece bonus!
    ion_ac = r_ac.mass - M_H2O + PROTON
    scans_two = [
        (
            np.asarray(sorted([ion_ac, ion_am]), dtype=np.float64),
            np.asarray([0.6, 1.0], dtype=np.float32),
            t_mass + PROTON,
            1,
        )
    ]
    ev_am2 = _cleavage_evidence_peaks(scans_two, t_mass, r_am.mass, cfg)
    ev_ac2 = _cleavage_evidence_peaks(scans_two, t_mass, r_ac.mass, cfg)
    cl_a2, cl_b2, distinct2 = _resolve_pair_cleavage_support(ev_am2, ev_ac2, cfg)
    assert distinct2
    assert cl_a2 > 0.0 and cl_b2 > 0.0

    # End-to-end check: two distinct peaks score >= 1.35 higher than one repeated peak
    idx = ModularNPIndex([r_ac, r_am])
    q_single = [
        QueryScan(t_mass + PROTON, 1, np.asarray([ion_am]), np.asarray([1.0], dtype=np.float32)),
        QueryScan(t_mass + PROTON, 1, np.asarray([ion_am]), np.asarray([0.8], dtype=np.float32)),
    ]
    q_two = [
        QueryScan(
            t_mass + PROTON,
            1,
            np.asarray([ion_ac, ion_am]),
            np.asarray([0.6, 1.0], dtype=np.float32),
        )
    ]
    c_single = assemble_query(q_single, [(t_formula, 0.95)], idx, cfg=cfg)
    c_two = assemble_query(q_two, [(t_formula, 0.95)], idx, cfg=cfg)
    tmk = metric_key(amide_smi)
    s_single = next(c.score for c in c_single if c.metric_key == tmk)
    s_two = next(c.score for c in c_two if c.metric_key == tmk)
    assert s_two - s_single >= 1.35


def test_p2_3_lane_quota_preserves_highest_score_for_metric_key():
    def _cand(mk: str, score: float, lane: str) -> ModularCandidate:
        return ModularCandidate(
            smiles="CCO",
            metric_key=mk,
            ik14=mk,
            formula="C2H6O",
            score=score,
            lane=lane,
            detail=lane,
        )

    cfg = ModularNPConfig(max_candidates=4, lane1_quota=2, lane2_quota=2)
    l1 = [_cand("MK_A", 10.0, "lane1_nl"), _cand("MK_B", 9.0, "lane1_nl"), _cand("MK_X", 8.0, "lane1_nl")]
    l2 = [_cand("MK_X", 5.0, "lane2_cleavage"), _cand("MK_C", 4.0, "lane2_cleavage")]
    merged = _merge_lane_candidates(l1, l2, cfg)
    by_mk = {c.metric_key: c for c in merged}
    assert set(by_mk) == {"MK_A", "MK_B", "MK_X", "MK_C"}
    assert by_mk["MK_X"].score == 8.0
    assert by_mk["MK_X"].lane == "lane1_nl"
    assert [c.metric_key for c in merged] == ["MK_A", "MK_B", "MK_X", "MK_C"]


def test_p2_4_concurrent_retrieval_thread_safe():
    rng = np.random.default_rng(42)
    n_donors = 128
    cc_off = [0]
    cc_mz_list: list[float] = []
    cc_w_list: list[float] = []
    for _d in range(n_donors):
        peaks = np.sort(rng.uniform(80.0, 450.0, size=10)).astype(np.float32)
        weights = rng.uniform(0.1, 1.0, size=10).astype(np.float32)
        cc_mz_list.extend(peaks.tolist())
        cc_w_list.extend(weights.tolist())
        cc_off.append(len(cc_mz_list))
        for _ in range(N_CARRIERS - 1):
            cc_off.append(len(cc_mz_list))

    spec_idx = SpectralDonorIndex(
        donor_ik14=[f"DONOR{d:09d}" for d in range(n_donors)],
        donor_mass=np.full(n_donors, 350.0, dtype=np.float64),
        cc_off=np.asarray(cc_off, dtype=np.int64),
        cc_mz=np.asarray(cc_mz_list, dtype=np.float32),
        cc_w=np.asarray(cc_w_list, dtype=np.float32),
    )

    queries = []
    for q in range(16):
        s0, s1 = cc_off[q * N_CARRIERS], cc_off[q * N_CARRIERS + 1]
        qmz = np.asarray(cc_mz_list[s0:s1], dtype=np.float64)
        qw = np.asarray(cc_w_list[s0:s1], dtype=np.float32)
        queries.append((qmz, qw))

    ref = [
        spec_idx.retrieve_subspectrum_donors(
            qmz, qw, polarity=1, max_donor_mass=400.0, exclude_ik14s=set(), top_k=16
        )
        for qmz, qw in queries
    ]

    def _run_one(qi: int) -> tuple[int, list[tuple[int, float]]]:
        qmz, qw = queries[qi]
        res = spec_idx.retrieve_subspectrum_donors(
            qmz, qw, polarity=1, max_donor_mass=400.0, exclude_ik14s=set(), top_k=16
        )
        return qi, res

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_run_one, [i % len(queries) for i in range(128)]))

    for qi, res in results:
        assert res == ref[qi]


def test_p2_5_hydrolysis_cutoff_deterministic(tmp_path: Path):
    parents = ["CC(=O)Oc1ccccc1", "CCC(=O)Oc1ccccc1"]
    parts = [
        "O=C(O)CCCc1ccccc1",
        "O=C(O)CCCCc1ccccc1",
        "O=C(O)CCCCCc1ccccc1",
        "O=C(O)CCCCCCc1ccccc1",
    ]
    hyd_a = [
        {
            "smiles": p,
            "kind": ["ester"] * len(parts),
            "e_smiles": list(parts),
            "e_site": [0] * len(parts),
            "n_smiles": [],
            "n_site": [],
        }
        for p in parents
    ]
    hyd_b = [
        {
            "smiles": p,
            "kind": ["ester"] * len(parts),
            "e_smiles": list(reversed(parts)),
            "e_site": [0] * len(parts),
            "n_smiles": [],
            "n_site": [],
        }
        for p in reversed(parents)
    ]

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    db_rows = [_db_row(p, is_np=True) for p in parents]
    _write_minimal_assets(dir_a, db_rows=db_rows, hyd_rows=hyd_a)
    _write_minimal_assets(dir_b, db_rows=list(reversed(db_rows)), hyd_rows=hyd_b)

    idx_a = ModularNPIndex.load_default(dir_a, v4_clean=True, v4_embargo_keys={"DUMMYEMBARGO00"})
    idx_b = ModularNPIndex.load_default(dir_b, v4_clean=True, v4_embargo_keys={"DUMMYEMBARGO00"})
    hydro_a = [r.smiles for r in idx_a.mass_sorted_records if r.is_hydro_part]
    hydro_b = [r.smiles for r in idx_b.mass_sorted_records if r.is_hydro_part]
    assert hydro_a == hydro_b
    assert len(hydro_a) == len(parts)


def test_p2_6_missing_assets_raise_unless_allow_degraded(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="allow_degraded=True"):
        ModularNPIndex.load_default(tmp_path, v4_clean=False)

    with pytest.warns(RuntimeWarning, match="degraded mode"):
        idx = ModularNPIndex.load_default(tmp_path, v4_clean=False, allow_degraded=True)
    assert len(idx.mass_sorted_records) == 0


def test_donor_retriever_forward_loss_and_guided_assembly(tmp_path: Path):
    import torch

    cfg_r = DonorRetrieverConfig(d_model=32, n_layers=1, n_heads=4, mol_hidden=64, mol_blocks=1, max_peaks=16)
    model = ConjugateDonorRetriever(cfg_r).eval()

    # Forward + multi-positive InfoNCE (verifies duplicate targets in batch are NOT treated as negatives)
    p_mz = torch.tensor([[120.0, 200.0, 0.0], [150.0, 250.0, 300.0]], dtype=torch.float32)
    p_nl = torch.tensor([[180.0, 100.0, 0.0], [200.0, 100.0, 50.0]], dtype=torch.float32)
    p_int = torch.tensor([[1.0, 0.5, 0.0], [0.9, 0.4, 0.2]], dtype=torch.float32)
    p_pol = torch.tensor([[1, 1, 0], [1, 2, 2]], dtype=torch.long)
    p_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    nm = torch.tensor([300.0, 350.0], dtype=torch.float32)

    zw, ze, zn = model.spec_enc(p_mz, p_nl, p_int, p_pol, p_mask, nm)
    assert zw.shape == (2, 32) and ze.shape == (2, 32) and zn.shape == (2, 32)
    assert torch.allclose(zn.norm(dim=-1), torch.ones(2), atol=1e-4)

    fp_u8 = torch.randint(0, 256, (3, 256), dtype=torch.uint8)
    fv = torch.tensor([[6, 12, 0, 6] + [0] * 12, [15, 10, 0, 7] + [0] * 12, [8, 16, 0, 2] + [0] * 12], dtype=torch.int16)
    masses = torch.tensor([180.06, 302.04, 144.11], dtype=torch.float32)
    roles = torch.tensor([16, 12, 1], dtype=torch.int32)
    pool_m = model.mol_enc(fp_u8, fv, masses, roles)
    assert pool_m.shape == (3, 32)
    assert torch.allclose(pool_m.norm(dim=-1), torch.ones(3), atol=1e-4)

    loss = multi_positive_infonce(
        zn,
        torch.tensor([1, 1], dtype=torch.long),
        pool_m,
        torch.tensor([0, 1, 2], dtype=torch.long),
        model.temperature_scale(),
    )
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0

    # End-to-end retriever-guided assembly: core has NO reference spectrum, found strictly via DonorEmbeddingBank!
    quercetin_smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    isoquercitrin_smi = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    r_q = _rec(quercetin_smi, prior=1.0, in_lib=False)
    r_iso = _rec(isoquercitrin_smi, prior=5.0, in_lib=False)
    mk_q = metric_key(quercetin_smi)
    mk_iso = metric_key(isoquercitrin_smi)

    # Synthetic unit embeddings: z_nuc aligns perfectly with quercetin (mk_q)
    e_q = np.zeros(32, dtype=np.float32)
    e_q[0] = 1.0
    e_iso = np.zeros(32, dtype=np.float32)
    e_iso[1] = 1.0
    bank = DonorEmbeddingBank(
        keys=[mk_q, mk_iso],
        masses=np.asarray([r_q.mass, r_iso.mass], dtype=np.float64),
        embeddings_fp16=np.stack([e_q, e_iso]).astype(np.float16),
    )
    bank.save(tmp_path / "bank")
    bank_loaded = DonorEmbeddingBank.load(tmp_path / "bank")

    # Query has NO neutral loss peak at 303.050 and NO spectral index — only retriever can find quercetin!
    iso_m = float(ExactMolWt(Chem.MolFromSmiles(isoquercitrin_smi)))
    scan_no_nl = QueryScan(
        precursor_mz=iso_m + PROTON,
        polarity=1,
        mz=np.asarray([153.018, 229.050], dtype=np.float64),
        intensity=np.asarray([1.0, 0.5], dtype=np.float32),
    )
    packed = pack_query_scans_for_retriever([scan_no_nl], iso_m, max_peaks=16)
    assert int(packed["p_mask"].sum()) == 2

    idx_no_ret = ModularNPIndex([r_q, r_iso], spectral_index=None, donor_bank=None)
    cands_base = assemble_query([scan_no_nl], [("C21H20O12", 0.95)], idx_no_ret, exclude_ik14s={mk_iso})
    assert mk_iso not in {c.metric_key for c in cands_base}

    idx_ret = ModularNPIndex([r_q, r_iso], spectral_index=None, donor_bank=bank_loaded)
    cands_ret = assemble_query(
        [scan_no_nl],
        [("C21H20O12", 0.95)],
        idx_ret,
        exclude_ik14s={mk_iso},
        query_donor_embs=(e_iso, e_iso, e_q),
    )
    assert mk_iso in {c.metric_key for c in cands_ret}
    assert any(c.metric_key == mk_iso and c.lane == "lane1_retriever" for c in cands_ret)

    # Deferred metric_key resolution + finalize_batch_candidates must match inline exactly
    raw_ret = assemble_query(
        [scan_no_nl],
        [("C21H20O12", 0.95)],
        idx_ret,
        exclude_ik14s={mk_iso},
        cfg=ModularNPConfig(resolve_output_metric_key=False),
        query_donor_embs=(e_iso, e_iso, e_q),
    )
    assert raw_ret and all(c.metric_key == "" for c in raw_ret)
    fin_ret = finalize_batch_candidates([raw_ret], ModularNPConfig(), workers=1)[0]
    assert [c.metric_key for c in fin_ret] == [c.metric_key for c in cands_ret]
    assert [c.score for c in fin_ret] == pytest.approx([c.score for c in cands_ret])


def test_modular_np_excluded_donors_filtered_before_topk_no_crowding() -> None:
    """Excluded donors ranked in top-K (even > top_k + 32) must NEVER crowd out eligible donors."""
    import torch

    from casmi.generate.donor_retriever import DonorEmbeddingBank
    from casmi.v10_native.specgen_serve import _retrieve_modular_np_donors_batched_torch

    top_k = 5
    n_global_excl = 45  # exceeds old `top_k + 32` buffer!
    n_per_q_excl = 20
    n_elig = 12
    n_tot = n_global_excl + n_per_q_excl + n_elig

    # Construct unit query vector [1, 0, ...] and bank embeddings whose cosine similarity strictly decreases with rank:
    # ranks 0..44 = globally excluded, ranks 45..64 = excluded for qid=101 only, ranks 65..76 = eligible for all.
    d = 8
    z = np.zeros(d, dtype=np.float32)
    z[0] = 1.0

    keys: list[str] = []
    masses: list[float] = []
    embs = np.zeros((n_tot, d), dtype=np.float32)
    global_excl: set[str] = set()
    q101_excl: set[str] = set()
    elig_keys: list[str] = []

    for r in range(n_tot):
        sim = 0.99 - 0.005 * r
        embs[r, 0] = sim
        embs[r, 1] = float(np.sqrt(max(0.0, 1.0 - sim * sim)))
        masses.append(100.0 + float(r))
        if r < n_global_excl:
            k = f"GEXCL{r:09d}"
            global_excl.add(k)
        elif r < n_global_excl + n_per_q_excl:
            k = f"QEXCL{r:09d}"
            q101_excl.add(k)
        else:
            k = f"ELIGK{r:09d}"
            elig_keys.append(k)
        keys.append(k)

    bank = DonorEmbeddingBank(keys=keys, masses=np.asarray(masses, dtype=np.float64), embeddings_fp16=embs.astype(np.float16))

    # 1. CPU path (`DonorEmbeddingBank.retrieve_top_k`) with small chunk_rows to exercise multi-chunk merging
    cpu_hits_101 = bank.retrieve_top_k(
        z,
        max_mass=500.0,
        exclude_keys=q101_excl,
        global_exclude_keys=frozenset(global_excl),
        top_k=top_k,
        chunk_rows=17,
    )
    assert [k for k, _ in cpu_hits_101] == elig_keys[:top_k]

    # Query 102 does NOT exclude q101_excl -> gets top_k of q101_excl (still skipping all 45 global_excl!)
    cpu_hits_102 = bank.retrieve_top_k(
        z,
        max_mass=500.0,
        exclude_keys=set(),
        global_exclude_keys=frozenset(global_excl),
        top_k=top_k,
        chunk_rows=17,
    )
    expected_102 = [f"QEXCL{r:09d}" for r in range(n_global_excl, n_global_excl + top_k)]
    assert [k for k, _ in cpu_hits_102] == expected_102

    # 2. Batched PyTorch path (`_retrieve_modular_np_donors_batched_torch`, chunked)
    z_batch = torch.from_numpy(np.stack([z, z], axis=0))
    max_masses = np.asarray([500.0, 500.0], dtype=np.float64)
    dev = torch.device("cpu")
    ret_e, ret_n = _retrieve_modular_np_donors_batched_torch(
        bank,
        z_batch.to(dev),
        z_batch.to(dev),
        [101, 102],
        max_masses,
        g_excl=global_excl,
        per_qid_exclude_keys={101: q101_excl},
        top_k=top_k,
        device=dev,
        chunk_rows=17,
    )
    assert [k for k, _ in ret_e[101]] == elig_keys[:top_k]
    assert [k for k, _ in ret_n[101]] == elig_keys[:top_k]
    assert [k for k, _ in ret_e[102]] == expected_102
    assert [k for k, _ in ret_n[102]] == expected_102
    assert not (set(k for k, _ in ret_e[101]) & (global_excl | q101_excl))
