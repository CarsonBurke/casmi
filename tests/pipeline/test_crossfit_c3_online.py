from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import ELEMENT_MASSES, PROTON, formula_vector, metric_key, parse_formula
from casmi.models.generate import couple as gen_couple
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.pipeline.crossfit import (
    analog_engine,
    c1_gate,
    c3_gate,
    c3_online,
    c3_pseudo_ms3,
    c3_pubchem_guided,
    c3_site_score,
    catalogue,
    scorer,
)
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.inference import InferenceAssets, ReferenceMask, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from casmi.pipeline.crossfit.serve_unified import serve as unified_serve
from scripts.kaggle.stage_release import stage_release


def _pack_m2(smi: str) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)


def _write_synthetic_store_and_cat(
    root: Path,
    smis: list[str],
    *,
    flags: np.ndarray | None = None,
    npl: np.ndarray | None = None,
    include_optional_files: bool = True,
) -> tuple[Path, Path]:
    store = root / "casmi-isomers-index"
    cat_dir = root / "crossfit/catalogue"
    store.mkdir(parents=True, exist_ok=True)
    cat_dir.mkdir(parents=True, exist_ok=True)

    by_f: dict[tuple[int, ...], list[int]] = {}
    vecs: list[np.ndarray] = []
    masses: list[float] = []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        assert m is not None
        fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))).astype(np.int16)
        vecs.append(fv)
        masses.append(float(Descriptors.ExactMolWt(m)))
        by_f.setdefault(tuple(fv.tolist()), []).append(i)

    grouped = sorted(by_f.items(), key=lambda kv: (masses[kv[1][0]], kv[0]))
    ord_rows: list[int] = []
    g_forms: list[np.ndarray] = []
    g_masses: list[float] = []
    g_off = [0]
    for _fk, idxs in grouped:
        ord_rows.extend(idxs)
        g_forms.append(vecs[idxs[0]])
        g_masses.append(masses[idxs[0]])
        g_off.append(len(ord_rows))

    smis_o = [smis[i] for i in ord_rows]
    n = len(smis_o)
    fl_in = np.ones(n, dtype=np.uint8) if flags is None else np.asarray(flags, dtype=np.uint8)[ord_rows]
    npl_in = np.zeros(n, dtype=np.float32) if npl is None else np.asarray(npl, dtype=np.float32)[ord_rows]
    g_form_arr = np.vstack(g_forms).astype(np.int16)
    g_mass_arr = np.asarray(g_masses, dtype=np.float64)
    g_off_arr = np.asarray(g_off, dtype=np.int64)
    fp_arr = np.vstack([_pack_m2(s) for s in smis_o]).astype(np.uint64)
    raw_b = [s.encode("ascii") for s in smis_o]
    s_off = np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(raw_b), dtype=np.uint8)

    np.save(store / "fp.npy", fp_arr)
    np.save(store / "ident.npy", np.arange(n, dtype=np.uint64))
    np.save(store / "group_off.npy", g_off_arr)
    np.save(store / "group_mass.npy", g_mass_arr)
    np.save(store / "group_formula.npy", g_form_arr)
    np.save(store / "smiles_heap.npy", s_heap)
    np.save(store / "smiles_off.npy", s_off)
    (store / "meta.json").write_text(json.dumps({"build": "synthetic-c3-online", "rows": n}), encoding="utf-8")

    if include_optional_files:
        fk, fg = c3_pubchem_guided.derive_formula_index(g_form_arr)
        np.save(store / "formula_key.npy", fk)
        np.save(store / "formula_group.npy", fg)
        iks = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14].encode("ascii") for s in smis_o]
        np.save(store / "ik14.npy", np.asarray(iks, dtype="|S14"))
        np.save(store / "flags.npy", fl_in)
        np.save(store / "np_likeness.npy", npl_in)

    prior = np.zeros((n, len(catalogue.PRIOR)), dtype=np.float16)
    col = {name: i for i, name in enumerate(catalogue.PRIOR)}
    prior[:, col["in_pubchem"]] = (fl_in & 1) > 0
    prior[:, col["in_coconut"]] = (fl_in & 2) > 0
    prior[:, col["in_lotus"]] = (fl_in & 4) > 0
    prior[:, col["log1p_pc_literature"]] = np.where((fl_in & 8) > 0, 1.0, 0.0)
    prior[:, col["log1p_pc_patents"]] = np.where((fl_in & 16) > 0, 1.0, 0.0)
    prior[:, col["np_likeness"]] = npl_in.astype(np.float16)

    np.save(cat_dir / "prior.npy", prior)
    np.save(cat_dir / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat_dir / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat_dir / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat_dir / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={
            "metric_key": pl.String,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "charge": pl.Int64,
            "primary_source": pl.String,
        },
    ).write_parquet(cat_dir / "ext.parquet")
    (cat_dir / "manifest.json").write_text(
        json.dumps(
            {
                "store_build": "synthetic-c3-online",
                "store_rows": n,
                "extension_rows": 0,
                "prior": list(catalogue.PRIOR),
            }
        ),
        encoding="utf-8",
    )
    return store, cat_dir


def _write_tiny_scorer(path: Path) -> None:
    torch.manual_seed(7)
    cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    model = scorer.Scorer(cfg)
    payload = {
        "config": model.describe(),
        "model": model.state_dict(),
        "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
        "prior_names": list(catalogue.PRIOR),
        "prior": scorer.Prior(len(catalogue.PRIOR)).state_dict(),
    }
    torch.save(payload, path)


def test_pseudo_ms3_in_ram_matches_disk_path_and_masks(tmp_path: Path, monkeypatch) -> None:
    baicalein = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    decoy = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    pentose = "OC1COC(O)C(O)C1O"
    truth = "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12"

    b_key = str(metric_key(baicalein))
    d_key = str(metric_key(decoy))
    b_pmz = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(baicalein))) + PROTON
    d_pmz = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(decoy))) + PROTON
    b_mzs = [103.054, 123.008, 169.013, 225.055, 253.050]
    b_ins = [0.25, 0.35, 0.85, 0.45, 1.0]
    d_mzs = [119.049, 153.018, 213.055]
    d_ins = [0.5, 1.0, 0.6]

    train_p = tmp_path / "train.parquet"
    pl.DataFrame(
        [
            {
                "inchikey": f"{b_key}-UHFFFAOYSA-N",
                "inchikey14": b_key,
                "normalized_smiles": baicalein,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": b_pmz,
                "collision_energy_ev": 20.0,
                "ms2_mzs": b_mzs,
                "ms2_normalized_intensities": b_ins,
            },
            {
                "inchikey": f"{d_key}-UHFFFAOYSA-N",
                "inchikey14": d_key,
                "normalized_smiles": decoy,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": d_pmz,
                "collision_energy_ev": 20.0,
                "ms2_mzs": d_mzs,
                "ms2_normalized_intensities": d_ins,
            },
        ]
    ).write_parquet(train_p)

    corpus_dir = tmp_path / "data/corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "key": [b_key, d_key],
            "smiles": [baicalein, decoy],
            "train_ik14s": [[b_key], [d_key]],
        }
    ).write_parquet(corpus_dir / "structures.parquet")
    monkeypatch.setattr(c3_pseudo_ms3, "ROOT", tmp_path)

    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    bank = {("glycosyl", "C5H10O5"): [(pentose, p_site, 300)]}
    specs = c3_pseudo_ms3.clean_partner_specs(bank)
    t_pmz = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(truth))) + PROTON
    q_scans = {
        "Q1": [
            {
                "precursor_mz": t_pmz,
                "adduct": "[M+H]+",
                "mz": np.array(b_mzs + [b_pmz, t_pmz], dtype=np.float64),
                "intensity": np.array(b_ins + [1.0, 0.3], dtype=np.float32),
            }
        ]
    }
    det = {"Q1": c3_pseudo_ms3.detect_neutral_losses(q_scans["Q1"], specs)}
    assert len(det["Q1"]) == 1

    disk_hits = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {}, train_path=train_p, use_extlib=False)
    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)
    mem_hits = c3_pseudo_ms3.search_pseudo_ms3_cores(
        q_scans,
        det,
        {},
        train_path=tmp_path / "nonexistent.parquet",
        use_extlib=False,
        analog_index=an_idx,
    )
    prebuilt = c3_pseudo_ms3.AnalogPseudoMS3Index(an_idx)
    prebuilt_hits = c3_pseudo_ms3.search_pseudo_ms3_cores(
        q_scans,
        det,
        {},
        train_path=tmp_path / "nonexistent.parquet",
        use_extlib=False,
        analog_index=prebuilt,
    )

    assert len(disk_hits["Q1"]) == 1
    assert len(mem_hits["Q1"]) == 1
    assert len(prebuilt_hits["Q1"]) == 1
    assert mem_hits["Q1"][0][:4] == disk_hits["Q1"][0][:4]
    assert prebuilt_hits["Q1"] == mem_hits["Q1"]
    assert mem_hits["Q1"][0][0] == b_key
    assert mem_hits["Q1"][0][4] > 0.90

    masked_key = c3_pseudo_ms3.search_pseudo_ms3_cores(
        q_scans, det, {"Q1": {b_key}}, train_path=tmp_path / "nonexistent.parquet", analog_index=prebuilt
    )
    assert masked_key["Q1"] == []

    masked_row = c3_pseudo_ms3.search_pseudo_ms3_cores(
        q_scans,
        det,
        {},
        train_path=tmp_path / "nonexistent.parquet",
        analog_index=prebuilt,
        removed_rows=np.array([0], dtype=np.int64),
    )
    assert masked_row["Q1"] == []


def test_site_score_load_ref_spectra_in_ram_and_masked(tmp_path: Path) -> None:
    parent = "c1ccccc1C(=O)Nc1ccc(Cl)cc1"
    right_methyl = "c1ccccc1C(=O)Nc1ccc(Cl)c(C)c1"
    left_methyl = "Cc1ccccc1C(=O)Nc1ccc(Cl)cc1"
    pk = str(metric_key(parent))
    p_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(parent)))
    delta = 14.01565
    frag_benzoyl = 105.0335
    frag_chloroaniline = 127.0183 + PROTON
    train_p = tmp_path / "train_site.parquet"
    pl.DataFrame(
        [
            {
                "inchikey14": pk,
                "normalized_smiles": parent,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": p_mass + PROTON,
                "collision_energy_ev": 20.0,
                "ms2_mzs": [77.039, frag_benzoyl, frag_chloroaniline],
                "ms2_normalized_intensities": [0.3, 0.8, 0.9],
            }
        ]
    ).write_parquet(train_p)
    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)
    refs = c3_site_score.load_ref_spectra_by_key(
        {pk}, train_path=tmp_path / "missing.parquet", analog_index=an_idx
    )
    assert (pk, "[M+H]+") in refs
    assert refs[(pk, "[M+H]+")].shape == (3, 2)

    q_scans = [
        {
            "adduct": "[M+H]+",
            "precursor_mz": p_mass + delta + PROTON,
            "mz": np.array([77.039, frag_benzoyl, frag_chloroaniline + delta], dtype=np.float64),
            "intensity": np.array([0.3, 0.8, 0.9], dtype=np.float32),
        }
    ]
    sc = c3_site_score.score_bag_shift_sites(
        q_scans, [right_methyl, left_methyl], [parent, parent], [pk, pk], [delta, delta], refs
    )
    assert sc[0] > sc[1]

    masked = c3_site_score.load_ref_spectra_by_key(
        {pk},
        train_path=tmp_path / "missing.parquet",
        analog_index=an_idx,
        removed_rows=np.array([0], dtype=np.int64),
    )
    assert masked == {}


def test_pubchem_derived_index_prior_flags_fadvise_and_large_group_limit(tmp_path: Path, monkeypatch) -> None:
    smis = ["c1ccccc1", "Cc1ccccc1", "c1ccc(Cl)cc1", "CC(=O)O"]
    flags = np.array([2, 1, 10, 17], dtype=np.uint8)
    npl = np.array([1.25, -0.5, 0.75, 0.0], dtype=np.float32)

    full_root = tmp_path / "full"
    min_root = tmp_path / "minimal"
    full_store, _ = _write_synthetic_store_and_cat(full_root, smis, flags=flags, npl=npl, include_optional_files=True)
    min_store, min_cat_dir = _write_synthetic_store_and_cat(
        min_root, smis, flags=flags, npl=npl, include_optional_files=False
    )

    assert not (min_store / "formula_key.npy").exists()
    assert not (min_store / "formula_group.npy").exists()
    assert not (min_store / "ik14.npy").exists()
    assert not (min_store / "flags.npy").exists()
    assert not (min_store / "np_likeness.npy").exists()

    idx_full = c3_pubchem_guided.PubChemFormulaIndex(full_store)
    cat = catalogue.Catalogue(store=min_store, directory=min_cat_dir, fp_path=min_store / "fp.npy")
    store_smi, _ = _load_smiles_lookup(min_store, cat)
    idx_min = c3_pubchem_guided.PubChemFormulaIndex.from_catalogue(
        cat, store_smi=store_smi, default_large_group_limit=3_000, fadvise_every=4
    )

    np.testing.assert_array_equal(idx_min.formula_key, idx_full.formula_key)
    np.testing.assert_array_equal(idx_min.formula_group, idx_full.formula_group)
    for r in range(len(smis)):
        assert idx_min.ik14_at(r) == idx_full.ik14_at(r)
        assert idx_min.flags_at(r) == idx_full.flags_at(r)
        assert abs(idx_min.np_likeness_at(r) - idx_full.np_likeness_at(r)) < 1e-2

    target_f = formula_vector(parse_formula("C7H7Cl"))[None, :]
    guided = np.vstack([_pack_m2("Cc1ccc(Cl)cc1")])
    hits_full = idx_full.select_parents(
        target_f, np.array([0.0], dtype=np.float32), guided_m2_u64=guided, exclude_ik14s={"YXFVVABEGXRONW"}, top_k=10
    )
    hits_min = idx_min.select_parents(
        target_f, np.array([0.0], dtype=np.float32), guided_m2_u64=guided, exclude_ik14s={"YXFVVABEGXRONW"}, top_k=10
    )
    assert [(h["ik14"], h["edit_name"]) for h in hits_min] == [(h["ik14"], h["edit_name"]) for h in hits_full]
    cb_ik = Chem.MolToInchiKey(Chem.MolFromSmiles("c1ccc(Cl)cc1"))[:14]
    assert (cb_ik, "attach:methyl") in {(h["ik14"], h["edit_name"]) for h in hits_min}

    fadvise_calls: list[int] = []
    orig_fadvise = getattr(os, "posix_fadvise", None)

    def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        fadvise_calls.append(int(advice))
        if orig_fadvise is not None:
            orig_fadvise(fd, offset, length, advice)

    if hasattr(os, "posix_fadvise"):
        monkeypatch.setattr(c3_pubchem_guided.os, "posix_fadvise", _spy_fadvise)
    for _ in range(7):
        idx_min.select_same_formula_scaffolds(target_f, top_k=4)
    assert idx_min._query_count == 8
    assert idx_min._fadvise_count == 2
    if hasattr(os, "posix_fadvise"):
        assert len(fadvise_calls) >= 2
        assert all(a == os.POSIX_FADV_DONTNEED for a in fadvise_calls)

    lg_dir = tmp_path / "large_grp"
    lg_dir.mkdir(parents=True)
    c6h14_isomers = [
        "CCCCCC",
        "CCCCC(C)",
        "CCCC(C)C",
        "CCC(C)CC",
        "CC(C)C(C)C",
        "CCC(C)(C)C",
    ]
    n_lg = 12
    lg_smis = [c6h14_isomers[i % len(c6h14_isomers)] for i in range(n_lg)]
    lg_iks = [f"FAKEIK{i:08d}".encode("ascii") for i in range(n_lg)]
    lg_flags = np.ones(n_lg, dtype=np.uint8)
    lg_flags[9] = 2
    lg_flags[11] = 8
    lg_fp = np.vstack([_pack_m2(s) for s in lg_smis]).astype(np.uint64)
    g_form = formula_vector(parse_formula("C6H14"))[None, :].astype(np.int16)
    raw_b = [s.encode("ascii") for s in lg_smis]
    np.save(lg_dir / "group_formula.npy", g_form)
    np.save(lg_dir / "group_off.npy", np.array([0, n_lg], dtype=np.int64))
    np.save(lg_dir / "fp.npy", lg_fp)
    np.save(lg_dir / "smiles_heap.npy", np.frombuffer(b"".join(raw_b), dtype=np.uint8))
    np.save(lg_dir / "smiles_off.npy", np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64))
    np.save(lg_dir / "ik14.npy", np.asarray(lg_iks, dtype="|S14"))
    np.save(lg_dir / "flags.npy", lg_flags)
    np.save(lg_dir / "np_likeness.npy", np.zeros(n_lg, dtype=np.float32))

    idx_lg = c3_pubchem_guided.PubChemFormulaIndex(lg_dir, default_large_group_limit=4)
    assert idx_lg.default_large_group_limit == 4
    scafs_prio = idx_lg.select_same_formula_scaffolds(g_form, top_k=12)
    assert {h["row"] for h in scafs_prio} == {9, 11}
    scafs_all = idx_lg.select_same_formula_scaffolds(g_form, top_k=12, large_group_limit=50)
    assert len(scafs_all) == n_lg

    np.save(lg_dir / "flags.npy", np.ones(n_lg, dtype=np.uint8))
    idx_nobio = c3_pubchem_guided.PubChemFormulaIndex(lg_dir, default_large_group_limit=4)
    scafs_fb = idx_nobio.select_same_formula_scaffolds(g_form, top_k=12)
    assert len(scafs_fb) == 4
    assert all(h["row"] < 4 for h in scafs_fb)


def test_online_c3_engine_gate_interleave_and_extra_hook(tmp_path: Path, monkeypatch) -> None:
    static = tmp_path / "static"
    smis_cat = ["CCCO", "CC(C)O", "CCOC"]
    _write_synthetic_store_and_cat(static, smis_cat, include_optional_files=False)

    train_p = static / "train.parquet"
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    prop_key = str(metric_key("CCCO"))
    pl.DataFrame(
        [
            {
                "inchikey14": prop_key,
                "normalized_smiles": "CCCO",
                "molecular_formula": "C3H8O",
                "precursor_mz": prop_mass + PROTON,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.3, 0.7, 0.8, 1.0],
            }
        ]
    ).write_parquet(train_p)

    vocab_dir = tmp_path / "vocab_src"
    vocab_dir.mkdir(parents=True)
    pl.DataFrame(
        {"formula": ["CH3"], "sub": ["[*]C"], "n_sub": [1], "count": [100]}
    ).write_parquet(vocab_dir / "rgroup_vocab.parquet")
    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    pl.DataFrame(
        {"role": ["glycosyl"], "formula": ["C5H10O5"], "smiles": [pentose], "site": [p_site], "count": [250]}
    ).write_parquet(vocab_dir / "partner_bank.parquet")

    bundle = tmp_path / "bundle"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _write_tiny_scorer(art / "scorer.pt")
    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.5, 0.1, 0.5, 1.0, 0.5, 0.1, 0.5),
        spread=(0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5),
        weight=(2.5, 1.0, 1.5, 0.5, 0.3, -0.5, -0.3),
        bias=1.0,
        min_s1=0.30,
        neural_temp=0.5,
        absent_floor=0.10,
    )
    gate.save(art / "c1_gate.json")

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_iso=4.0,
        use_c1_gate=True,
        use_analog=True,
        c3_mode="online",
        c3_interleave="bayesian",
        c3_gate_c1_max=0.75,
        c3_gate_iso_max=2.0,
        c3_max_iso_cands=16,
        c3_vocab_dir=str(vocab_dir),
        hidden_electron_shift="false",
    )

    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    novel_smi = "c1ccc2ccccc2c1"
    novel_key = str(metric_key(novel_smi))

    def _fake_load_iso(path: Path, device: torch.device, use_ema: bool = True):
        return SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96))

    def _fake_iso_score(model, raw_bags, smis_list, device, **kw):
        out = []
        for bag, smis in zip(raw_bags, smis_list, strict=True):
            is_high_cat_q = len(bag) > 0 and float(bag[0]["mz"][0]) > 29.5
            vals = []
            for s in smis:
                if s == novel_smi:
                    vals.append(5.5)
                elif is_high_cat_q:
                    vals.append(3.5)
                else:
                    vals.append(-2.0)
            out.append({"score": np.asarray(vals, dtype=np.float32), "valid": np.ones(len(vals), dtype=np.bool_)})
        return out

    (art / "isophys.pt").write_bytes(b"stub")
    monkeypatch.setattr(iso_score_mod, "load_isophys_checkpoint", _fake_load_iso)
    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso_score)

    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_online_engine is not None
    assert isinstance(assets.c3_online_engine, c3_online.OnlineC3Engine)
    assert bool(assets.c3_online_engine.vocab)
    assert bool(assets.c3_online_engine.bank)

    hook_seen: list[tuple[str, set[str], set[str], set[str]]] = []

    def _extra_hook(bag: dict, seeds: dict) -> list[dict]:
        excl = set(seeds.get("exclude_keys") or ())
        hook_seen.append((str(bag["molecule_id"]), set(bag.keys()), set(seeds.keys()), excl))
        if novel_key in excl:
            return []
        return [{"smiles": novel_smi, "route": "analog_v5:beam", "pms3": 0.95}]

    assets.c3_online_engine.extra_candidates_fn = _extra_hook

    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_CONF_C1",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.3, 0.7, 0.8, 1.0],
            },
            {
                "molecule_id": "Q_CONF_ISO",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [30.01, 37.50, 51.05],
                "ms2_normalized_intensities": [0.4, 0.9, 1.0],
            },
            {
                "molecule_id": "Q_UNCERTAIN",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [28.05, 38.50, 52.05],
                "ms2_normalized_intensities": [0.4, 0.9, 1.0],
            },
        ]
    )

    res = predict_dataframe(q_df, assets, cfg, strict=True)
    assert res.report["has_c3"] is True
    assert res.report["c3_mode"] == "online"
    assert res.report["c3_interleave"] == "bayesian"
    stats = res.report["c3_online_stats"]
    assert stats["n_total"] == 3
    assert stats["n_skipped_c1"] == 1
    assert stats["n_skipped_iso"] == 1
    assert stats["n_gated"] == 1

    assert len(hook_seen) == 1
    assert hook_seen[0][0] == "Q_UNCERTAIN"
    assert {"molecule_id", "query_mass", "scans", "top_formulas", "cat_top_smiles"} <= hook_seen[0][1]
    assert {"spec_seeds", "pms3_cores", "pc_seeds", "analog_neighbors", "exclude_keys"} <= hook_seen[0][2]

    assert novel_key not in res.ranked_keys["Q_CONF_C1"]
    assert novel_key not in res.ranked_keys["Q_CONF_ISO"]
    assert res.ranked_keys["Q_UNCERTAIN"][0] == novel_key

    hook_seen.clear()
    res_masked = predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=ReferenceMask(removed_keys={novel_key}),
        strict=True,
    )
    assert len(hook_seen) == 1
    assert novel_key not in hook_seen[0][3]
    assert res_masked.ranked_keys["Q_UNCERTAIN"][0] == novel_key


def test_online_c3_engine_bag_prescore_and_crosshead(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(11)
    adduct_names = ["[M+H]+", "[M-H]-"]
    bag_cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=False,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=16,
        fragment_cuts=0,
        bits=True,
        formula=True,
    )
    bag_model = BagModel(bag_cfg).eval()
    static = tmp_path / "static_bag"
    smis_cat = ["CCCO", "CC(C)O", "CCOC"]
    store_dir, cat_dir = _write_synthetic_store_and_cat(static, smis_cat, include_optional_files=False)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)

    from casmi.models.inverse.bag import smiles_score as bag_smi_score

    seen_need_graphs: list[bool] = []
    orig_from_smiles = bag_smi_score.InMemoryMolecules.from_smiles

    def _spy_from_smiles(cls, smiles_list, workers=4, *, need_graphs=True):
        if len(smiles_list) > 1:
            seen_need_graphs.append(bool(need_graphs))
        return orig_from_smiles(smiles_list, workers=workers, need_graphs=need_graphs)

    monkeypatch.setattr(bag_smi_score.InMemoryMolecules, "from_smiles", classmethod(_spy_from_smiles))

    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_model,
        bag_adduct_names=adduct_names,
    )
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=True,
        gate_c1_max=0.75,
        gate_iso_max=2.0,
        max_iso_cands=4,
        workers=1,
        extra_candidates_fn=lambda bag, seeds: [
            {"smiles": "CCCCO", "route": "analog_v5:1", "pms3": 0.4},
            {"smiles": "CCC(C)O", "route": "analog_v5:2", "pms3": 0.2},
            {"smiles": "CC(C)CO", "route": "analog_v5:3", "pms3": 0.1},
        ],
    )
    but_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_BAG",
                "precursor_mz": but_mass + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    from casmi.pipeline.crossfit.inference import _pack_bag_scans

    spectra_bag, _ = _pack_bag_scans(df, adduct_names, max_peaks=96, above_precursor_da=2.5)
    scans_row = np.array([0, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    cands_map, stats = engine.generate_and_score(
        ["Q_BAG"],
        {
            "Q_BAG": [
                {
                    "mz": np.array([29.01, 41.04, 57.07], dtype=np.float64),
                    "intensity": np.array([0.3, 0.7, 1.0], dtype=np.float32),
                    "precursor_mz": but_mass + PROTON,
                    "adduct": "[M+H]+",
                    "ce": [20.0],
                }
            ]
        },
        {"Q_BAG": but_mass},
        c1_s1_by_mid={"Q_BAG": 0.0},
        cat_top1_iso_by_mid={"Q_BAG": None},
        cat_top_smis_by_mid={"Q_BAG": smis_cat},
        cat_keys_by_mid={"Q_BAG": {str(metric_key(s)) for s in smis_cat}},
        bag_spectra=spectra_bag,
        bag_scans_by_mid={"Q_BAG": scans_row},
        strict=True,
    )
    assert stats["n_gated"] == 1
    assert seen_need_graphs == [False, True]
    assert "Q_BAG" in cands_map
    assert 1 <= len(cands_map["Q_BAG"]) <= 4
    for rec in cands_map["Q_BAG"]:
        assert {"smiles", "key", "s1", "cross", "iso", "an", "pms3", "prior", "route"} <= set(rec.keys())
        assert np.isfinite(rec["s1"])
        assert np.isfinite(rec["cross"])


def test_pipeline_cfg_validation_and_stage_release_online_c3_vocab(tmp_path: Path) -> None:
    default_cfg = PipelineConfig()
    assert default_cfg.c3_mode == "off"
    assert default_cfg.c3_interleave == "auto"
    assert default_cfg.stage_gpu_models == "auto"
    assert default_cfg.effective_c3_mode() == "off"
    assert default_cfg.effective_c3_interleave() == "splice"
    assert PipelineConfig(use_c3=True).effective_c3_mode() == "static"
    assert PipelineConfig(use_c3=True).effective_c3_interleave() == "splice"
    assert PipelineConfig(c3_mode="online").effective_c3_mode() == "online"
    assert PipelineConfig(c3_mode="online").effective_c3_interleave() == "bayesian"
    assert PipelineConfig(c3_mode="online", c3_interleave="splice").effective_c3_interleave() == "splice"
    assert PipelineConfig(use_c3=True, c3_interleave="bayesian").effective_c3_interleave() == "bayesian"

    for bad_kw in (
        {"c3_mode": "invalid"},
        {"c3_interleave": "linear"},
        {"stage_gpu_models": "maybe"},
        {"c3_gate_c1_max": -0.1},
        {"c3_gate_iso_max": float("nan")},
        {"c3_max_iso_cands": -1},
        {"c3_vocab_dir": "   "},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    static = tmp_path / "static_stage"
    _write_synthetic_store_and_cat(static, ["CCCO", "CC(C)O", "CCOC"], include_optional_files=False)
    scorer_p = tmp_path / "scorer.pt"
    _write_tiny_scorer(scorer_p)
    vocab_src = tmp_path / "vocab_stage"
    vocab_src.mkdir()
    pl.DataFrame({"formula": ["CH3"], "sub": ["[*]C"], "n_sub": [1], "count": [50]}).write_parquet(
        vocab_src / "rgroup_vocab_f0clean_v2.parquet"
    )
    pl.DataFrame({"role": ["acid"], "formula": ["C2H4O2"], "smiles": ["CC(=O)O"], "site": [1], "count": [50]}).write_parquet(
        vocab_src / "couple_partner_bank_f0clean_v2.parquet"
    )

    cfg_p = tmp_path / PIPELINE_CONFIG_NAME
    cfg_online = PipelineConfig(stage1_kind="crossfit", c3_mode="online", c3_interleave="bayesian", c3_max_iso_cands=8)
    cfg_online.save(cfg_p)

    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="c3_vocab"):
        stage_release(
            out_dir=tmp_path / "staged_missing_vocab",
            name="online-c3-missing-vocab",
            artifacts={"scorer.pt": scorer_p},
            pipeline_config=cfg_p,
            repo=repo_root,
            live_tree=True,
        )

    manifest_optout = stage_release(
        out_dir=tmp_path / "staged_optout_vocab",
        name="online-c3-optout-vocab",
        artifacts={"scorer.pt": scorer_p},
        pipeline_config=cfg_p,
        allow_missing_c3_vocab=True,
        repo=repo_root,
        live_tree=True,
    )
    assert "artifacts/c3_vocab/rgroup_vocab.parquet" not in manifest_optout["files"]

    out_bundle = tmp_path / "staged_bundle"
    manifest = stage_release(
        out_dir=out_bundle,
        name="online-c3-test",
        artifacts={"scorer.pt": scorer_p},
        pipeline_config=cfg_p,
        c3_vocab_dir=vocab_src,
        repo=repo_root,
        live_tree=True,
    )
    assert "artifacts/c3_vocab/rgroup_vocab.parquet" in manifest["files"]
    assert "artifacts/c3_vocab/partner_bank.parquet" in manifest["files"]

    bad_gate_bundle = tmp_path / "bad_gate_bundle"
    bad_art = bad_gate_bundle / "artifacts"
    bad_art.mkdir(parents=True)
    _write_tiny_scorer(bad_art / "scorer.pt")
    (bad_art / "c3_gate.json").write_text(
        json.dumps({"threshold": 0.5, "weight": [1.0]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="c3_gate.json"):
        InferenceAssets.load(
            bad_gate_bundle,
            static,
            PipelineConfig(stage1_kind="crossfit", c3_mode="online", c3_interleave="bayesian"),
            device_name="cpu",
            strict=True,
        )
    (bad_art / "c3_candidates.json").write_text(json.dumps({}), encoding="utf-8")
    (bad_art / "c3_gate.json").write_text(
        json.dumps({"w_delta_iso": 1.2, "c1_veto": 0.4}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="c3_gate.json"):
        InferenceAssets.load(
            bad_gate_bundle,
            static,
            PipelineConfig(stage1_kind="crossfit", use_c3=True, c3_interleave="splice"),
            device_name="cpu",
            strict=True,
        )

    test_p = tmp_path / "test.parquet"
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    pl.DataFrame(
        [
            {
                "molecule_id": "M_STAGE",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    ).write_parquet(test_p)
    out_csv = tmp_path / "sub.csv"
    out_rep = tmp_path / "report.json"
    report = unified_serve(out_bundle, static, test_p, out_csv, out_rep, strict=True, device_name="cpu")
    assert report["has_c3"] is True
    assert report["c3_mode"] == "online"
    assert report["c3_online_stats"]["has_vocab"] is True
    assert report["c3_online_stats"]["has_partner_bank"] is True
    assert "peak_cuda_allocated_mb" in report
    assert "peak_cuda_reserved_mb" in report
    assert "staged_gpu_models" in report
    assert "effective_iso_pair_budget" in report
    assert out_csv.is_file()
    assert out_rep.is_file()


def test_mask_exclusion_prevents_leaking_truth_in_online_c3(tmp_path: Path) -> None:
    static = tmp_path / "static_mask"
    smis_cat = ["c1ccccc1", "Cc1ccccc1", "c1ccc(Cl)cc1", "CC(=O)O"]
    store_dir, cat_dir = _write_synthetic_store_and_cat(static, smis_cat, include_optional_files=False)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
    )
    engine = c3_online.OnlineC3Engine(assets, use_pubchem=True, use_pubchem_2edit=False, max_iso_cands=16, workers=1)
    target_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("Cc1ccc(Cl)cc1")))
    chlorobenzene_ik = Chem.MolToInchiKey(Chem.MolFromSmiles("c1ccc(Cl)cc1"))[:14]
    toluene_ik = Chem.MolToInchiKey(Chem.MolFromSmiles("Cc1ccccc1"))[:14]

    cands_unmasked, _ = engine.generate_and_score(
        ["Q_M"],
        {"Q_M": []},
        {"Q_M": target_mass},
        cat_top_smis_by_mid={"Q_M": ["Cc1ccc(Cl)cc1"]},
        strict=True,
    )
    cands_masked, _ = engine.generate_and_score(
        ["Q_M"],
        {"Q_M": []},
        {"Q_M": target_mass},
        cat_top_smis_by_mid={"Q_M": ["Cc1ccc(Cl)cc1"]},
        removed_keys={chlorobenzene_ik, toluene_ik},
        strict=True,
    )
    unmasked_routes = {r["route"] for r in cands_unmasked.get("Q_M", [])}
    masked_routes = {r["route"] for r in cands_masked.get("Q_M", [])}
    assert any(rt.startswith("pc1:") for rt in unmasked_routes)
    assert not any(rt.startswith("pc1:") for rt in masked_routes)


def test_bayesian_c3_preserves_c1_in_and_c1_ab_and_max_inject(tmp_path: Path, monkeypatch) -> None:
    static = tmp_path / "static_c1"
    smis_cat = ["CCCO", "CC(C)O", "CCOC"]
    _write_synthetic_store_and_cat(static, smis_cat, include_optional_files=False)
    k_pro = str(metric_key("CCCO"))
    k_iso = str(metric_key("CC(C)O"))
    k_eth = str(metric_key("CCOC"))
    prop_mass_0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    pl.DataFrame(
        [
            {
                "inchikey14": k_pro,
                "normalized_smiles": "CCCO",
                "molecular_formula": "C3H8O",
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": prop_mass_0 + PROTON,
                "collision_energy_ev": 20.0,
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    ).write_parquet(static / "train.parquet")
    c1_ab_smi = "c1ccccc1O"
    c1_ab_key = str(metric_key(c1_ab_smi))
    c3_a_smi = "c1ccc2ccccc2c1"
    c3_b_smi = "c1ccncc1"
    c3_a_key = str(metric_key(c3_a_smi))
    c3_b_key = str(metric_key(c3_b_smi))

    bundle = tmp_path / "bundle_c1"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _write_tiny_scorer(art / "scorer.pt")
    (art / "c3_candidates.json").write_text(json.dumps({}), encoding="utf-8")

    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.5,) * len(c1_gate.FEATURE_NAMES),
        spread=(1.0,) * len(c1_gate.FEATURE_NAMES),
        weight=(0.0,) * len(c1_gate.FEATURE_NAMES),
        bias=-1.1,
        min_s1=0.1,
        neural_temp=1.0,
        absent_floor=0.05,
    )
    gate.save(art / "c1_gate.json")
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_c1_gate=True,
        use_c3=True,
        c3_mode="static",
        c3_interleave="bayesian",
        c3_max_inject=1,
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assets.c3_candidates = {
        "Q_C1_IN": [
            {"smiles": c3_a_smi, "key": c3_a_key, "s1": 0.2, "cross": 0.2, "iso": 0.0, "an": 0.0, "pms3": 0.0},
            {"smiles": c3_b_smi, "key": c3_b_key, "s1": 0.1, "cross": 0.1, "iso": 0.0, "an": 0.0, "pms3": 0.0},
        ],
        "Q_C1_AB": [
            {"smiles": c3_a_smi, "key": c3_a_key, "s1": 0.2, "cross": 0.2, "iso": 0.0, "an": 0.0, "pms3": 0.0},
            {"smiles": c3_b_smi, "key": c3_b_key, "s1": 0.1, "cross": 0.1, "iso": 0.0, "an": 0.0, "pms3": 0.0},
        ],
    }

    def _fake_c1_hits(df, c1_lib, cfg_in, mask_in, resolved_shift, peaks_cache, rank_mode="v1"):
        hit_in = {
            "key": k_eth,
            "smiles": "CCOC",
            "s1": 0.65,
            "margin": 0.2,
            "s_noprec": 0.60,
            "n_matched_frag": 4,
            "same_adduct": 1.0,
            "pmz_err_ppm": 2.0,
            "n_ge70": 1,
        }
        hit_ab = {
            "key": c1_ab_key,
            "smiles": c1_ab_smi,
            "s1": 0.65,
            "margin": 0.2,
            "s_noprec": 0.60,
            "n_matched_frag": 4,
            "same_adduct": 1.0,
            "pmz_err_ppm": 2.0,
            "n_ge70": 1,
        }
        return {"Q_C1_IN": [hit_in], "Q_C1_AB": [hit_ab]}

    def _fake_crossfit_scores(*args, **kwargs):
        ids = np.array([0, 1, 2], dtype=np.int64)
        is_ext = np.zeros(3, dtype=np.bool_)
        base = np.array([1.2, 1.1, 1.0], dtype=np.float64)
        pr = np.zeros(3, dtype=np.float64)
        return base, pr, is_ext, ids

    monkeypatch.setattr(cf_inf, "_search_c1_masked", _fake_c1_hits)
    monkeypatch.setattr(cf_inf, "_score_crossfit_candidates", _fake_crossfit_scores)

    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_C1_IN",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_C1_AB",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )
    res = predict_dataframe(q_df, assets, cfg, strict=True)
    rk_in = res.ranked_keys["Q_C1_IN"]
    rk_ab = res.ranked_keys["Q_C1_AB"]

    assert rk_in[0] == k_eth
    assert k_pro in rk_in and k_iso in rk_in
    assert sum(1 for k in rk_in if k in {c3_a_key, c3_b_key}) == 1

    assert c1_ab_key in rk_ab
    assert rk_ab.index(c1_ab_key) < rk_ab.index(c3_a_key)
    assert sum(1 for k in rk_ab if k in {c3_a_key, c3_b_key}) == 1


def test_bayesian_c3_iso_guard_and_slate_anchor_alignment(tmp_path: Path, monkeypatch) -> None:
    p_hi = c3_gate.interleave_c3_bayesian_probs(
        ["C1", "C2"],
        np.array([2.0, 1.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        ["G1", "G2"],
        np.array([1.0, 0.5], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([10.0, -10.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        has_iso=False,
    )
    p_lo = c3_gate.interleave_c3_bayesian_probs(
        ["C1", "C2"],
        np.array([2.0, 1.0], dtype=np.float64),
        np.array([5.0, 5.0], dtype=np.float64),
        ["G1", "G2"],
        np.array([1.0, 0.5], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([-10.0, 10.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        has_iso=False,
    )
    assert p_hi == p_lo

    static = tmp_path / "static_slate"
    cat_smis = ["CCCO", "CC(C)O", "CCOC"]
    store_dir, cat_dir = _write_synthetic_store_and_cat(static, cat_smis, include_optional_files=False)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    seen_slates: list[list[str]] = []

    def _spy_iso_score(model, raw_bags, smis_list, device, **kw):
        out = []
        for smis in smis_list:
            seen_slates.append(list(smis))
            vals = np.linspace(3.0, 1.0, len(smis), dtype=np.float32)
            valid = np.ones(len(smis), dtype=np.bool_)
            if len(smis) >= 2:
                valid[1] = False
                vals[1] = 0.0
            out.append({"score": vals, "valid": valid})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_score)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        max_iso_cands=8,
        workers=1,
        extra_candidates_fn=lambda bag, seeds: [
            {"smiles": "CCCCO", "route": "ext:1", "pms3": 0.5},
            {"smiles": "CCC(C)O", "route": "ext:2", "pms3": 0.4},
        ],
    )
    but_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCCO")))
    cands, _ = engine.generate_and_score(
        ["Q_SL"],
        {"Q_SL": [{"mz": np.array([41.04]), "intensity": np.array([1.0]), "precursor_mz": but_mass + PROTON, "adduct": "[M+H]+"}]},
        {"Q_SL": but_mass},
        cat_top_smis_by_mid={"Q_SL": cat_smis},
        cat_keys_by_mid={"Q_SL": {str(metric_key(s)) for s in cat_smis}},
        strict=True,
    )
    assert len(seen_slates) == 1
    assert len(seen_slates[0]) == 2 + len(cat_smis)
    assert seen_slates[0][2:] == cat_smis
    assert len(cands["Q_SL"]) == 2
    by_smi = {r["smiles"]: r for r in cands["Q_SL"]}
    assert by_smi[seen_slates[0][0]]["iso_valid"] is True
    assert by_smi[seen_slates[0][1]]["iso_valid"] is False
    assert by_smi[seen_slates[0][1]]["iso"] == 0.0


def test_withhold_own_and_masking_tautomer_and_extlib(tmp_path: Path, monkeypatch) -> None:
    enol = "CC(O)=CC(=O)C"
    keto = "CC(=O)CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = str(metric_key(enol))
    assert enol_ik != canon_mk
    assert str(metric_key(keto)) == canon_mk

    static = tmp_path / "static_taut"
    store_dir, cat_dir = _write_synthetic_store_and_cat(
        static, [enol, "c1ccccc1", "CCCO"], include_optional_files=True
    )
    idx_pc = c3_pubchem_guided.PubChemFormulaIndex(store_dir)
    f_enol = formula_vector(parse_formula("C5H8O2"))[None, :]
    unmasked_scaf = idx_pc.select_same_formula_scaffolds(f_enol, top_k=5)
    masked_scaf = idx_pc.select_same_formula_scaffolds(f_enol, exclude_ik14s={canon_mk}, top_k=5)
    assert len(unmasked_scaf) == 1
    assert masked_scaf == []

    mass_e = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(enol)))
    train_p = tmp_path / "train_taut.parquet"
    pl.DataFrame(
        [
            {
                "inchikey": f"{enol_ik}-UHFFFAOYSA-N",
                "inchikey14": enol_ik,
                "normalized_smiles": enol,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": mass_e + PROTON,
                "collision_energy_ev": 20.0,
                "ms2_mzs": [43.02, 85.03, 101.06],
                "ms2_normalized_intensities": [0.5, 0.8, 1.0],
            }
        ]
    ).write_parquet(train_p)
    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)

    pms3_idx = c3_pseudo_ms3.AnalogPseudoMS3Index(an_idx)
    pentose = "OC1COC(O)C(O)C1O"
    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    specs = c3_pseudo_ms3.clean_partner_specs({("glycosyl", "C5H10O5"): [(pentose, p_site, 300)]})
    nl_da = float(specs[0][3])
    q_scans = {
        "QT": [
            {
                "precursor_mz": mass_e + nl_da + PROTON,
                "adduct": "[M+H]+",
                "mz": np.array([43.02, 85.03, mass_e + PROTON], dtype=np.float64),
                "intensity": np.array([0.5, 0.8, 1.0], dtype=np.float32),
            }
        ]
    }
    det = {"QT": c3_pseudo_ms3.detect_neutral_losses(q_scans["QT"], specs)}
    assert len(det["QT"]) == 1
    h_open = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {}, analog_index=pms3_idx)
    h_excl = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, det, {"QT": {canon_mk}}, analog_index=pms3_idx)
    assert len(h_open["QT"]) == 1
    assert h_excl["QT"] == []

    fake_ext_idx = SimpleNamespace(
        ref_smiles={enol_ik: enol},
        by_pol={
            1: SimpleNamespace(
                keys=[enol_ik],
                ik14s=[enol_ik],
                adducts=["[M+H]+"],
                row_ids=np.array([-1], dtype=np.int64),
                off=np.array([0, 3], dtype=np.int64),
                mz=np.array([43.02, 85.03, 101.06], dtype=np.float64),
                inten=np.array([0.5, 0.8, 1.0], dtype=np.float32),
            )
        },
    )
    refs_open = c3_site_score.load_ref_spectra_by_key({enol_ik}, analog_index=fake_ext_idx)
    refs_masked = c3_site_score.load_ref_spectra_by_key(
        {enol_ik}, analog_index=fake_ext_idx, removed_keys={canon_mk}
    )
    assert (enol_ik, "[M+H]+") in refs_open
    assert refs_masked == {}

    from casmi.pipeline.crossfit import analog_score as cf_an_score

    seen_ckeys: list[tuple[list[str], list[str]]] = []

    def _spy_neighbor_prop(t_m2, t_multi, f_cons, c_keys, r_keys, *args, **kw):
        seen_ckeys.append((list(c_keys), list(r_keys)))
        return {"joint_chem": np.zeros(len(c_keys), dtype=np.float32)}

    monkeypatch.setattr(cf_an_score, "neighbor_propagation_scores", _spy_neighbor_prop)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        analog_index=an_idx,
    )
    engine = c3_online.OnlineC3Engine(assets, use_pubchem=False, workers=1)
    engine._score_analog_chunk(
        ["QT"],
        {"QT": [(enol_ik, enol, "test", 0.0)]},
        {
            "QT": [
                {
                    "ref_key": enol_ik,
                    "ref_smiles": keto,
                    "sim_joint": 0.9,
                    "sim_unshifted": 0.9,
                    "sim_shifted": 0.9,
                    "n_unshifted": 3,
                    "n_shifted": 3,
                    "is_plausible_edit": True,
                    "n_spec_hits": 1,
                    "delta_mass": 0.0,
                }
            ]
        },
        {"QT": mass_e},
    )
    assert seen_ckeys == [([enol_ik], [canon_mk])]

    aliases = cf_inf._get_analog_mk_aliases(assets)
    assert canon_mk in aliases
    assert enol_ik in aliases[canon_mk]

    bundle = tmp_path / "bundle_pm"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _write_tiny_scorer(art / "scorer.pt")
    cfg = PipelineConfig(stage1_kind="crossfit", use_analog=True, hidden_electron_shift="false")
    assets_pm = InferenceAssets.load(bundle, static, PipelineConfig(stage1_kind="crossfit"), device_name="cpu")
    assets_pm.analog_index = an_idx
    seen_nb_calls: list[list[str]] = []

    def _spy_prop_pm(t_m2, t_multi, f_cons, c_keys, r_keys, *args, **kw):
        seen_nb_calls.append(list(r_keys))
        return {"joint_chem": np.zeros(len(c_keys), dtype=np.float32)}

    monkeypatch.setattr(cf_an_score, "neighbor_propagation_scores", _spy_prop_pm)
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "QT",
                "precursor_mz": mass_e + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.02, 85.03, 101.06],
                "ms2_normalized_intensities": [0.5, 0.8, 1.0],
            }
        ]
    )
    predict_dataframe(q_df, assets_pm, cfg, strict=True)
    assert len(seen_nb_calls) == 1
    seen_nb_calls.clear()
    predict_dataframe(
        q_df,
        assets_pm,
        cfg,
        mask=ReferenceMask(per_mol_removed_keys={"QT": {canon_mk}}),
        strict=True,
    )
    assert seen_nb_calls == []


def test_pseudo_ms3_cross_adduct_alias_and_dehydrated_aglycone(tmp_path: Path) -> None:
    baicalein = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    pentose = "OC1COC(O)C(O)C1O"
    b_key = str(metric_key(baicalein))
    b_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(baicalein)))
    b_pmz = b_mass + PROTON
    b_mzs = [103.054, 123.008, 169.013, 225.055, 253.050]
    b_ins = [0.25, 0.35, 0.85, 0.45, 1.0]

    train_p = tmp_path / "train_xadd.parquet"
    pl.DataFrame(
        [
            {
                "inchikey": f"{b_key}-UHFFFAOYSA-N",
                "inchikey14": b_key,
                "normalized_smiles": baicalein,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": b_pmz,
                "collision_energy_ev": 20.0,
                "ms2_mzs": b_mzs,
                "ms2_normalized_intensities": b_ins,
            }
        ]
    ).write_parquet(train_p)
    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)
    pms3_idx = c3_pseudo_ms3.AnalogPseudoMS3Index(an_idx)

    p_site = gen_couple.role_sites(pentose, "glycosyl")[0]
    specs = c3_pseudo_ms3.clean_partner_specs({("glycosyl", "C5H10O5"): [(pentose, p_site, 300)]})
    nl_da = float(specs[0][3])
    nh4_shift = float(c3_pseudo_ms3._CROSS_ADDUCT_SHIFTS["[M+NH4]+"][0][1])
    pmz_nh4 = b_pmz + nl_da + nh4_shift
    q_nh4 = {
        "QX": [
            {
                "precursor_mz": pmz_nh4,
                "adduct": "M+NH4",
                "mz": np.array(b_mzs + [b_pmz, pmz_nh4], dtype=np.float64),
                "intensity": np.array(b_ins + [1.0, 0.3], dtype=np.float32),
            }
        ]
    }
    det_nh4 = {"QX": c3_pseudo_ms3.detect_neutral_losses(q_nh4["QX"], specs)}
    assert len(det_nh4["QX"]) == 1
    hits_nh4 = c3_pseudo_ms3.search_pseudo_ms3_cores(q_nh4, det_nh4, {}, analog_index=pms3_idx)
    assert len(hits_nh4["QX"]) == 1
    assert hits_nh4["QX"][0][0] == b_key

    h2o = 18.010565
    pmz_dehyd = b_pmz + nl_da
    q_dehyd = {
        "QD": [
            {
                "precursor_mz": pmz_dehyd,
                "adduct": "[M+H]+",
                "mz": np.array(b_mzs + [b_pmz - h2o, pmz_dehyd], dtype=np.float64),
                "intensity": np.array(b_ins + [1.0, 0.3], dtype=np.float32),
            }
        ]
    }
    det_dehyd = {"QD": c3_pseudo_ms3.detect_neutral_losses(q_dehyd["QD"], specs)}
    assert len(det_dehyd["QD"]) == 1
    hits_dehyd = c3_pseudo_ms3.search_pseudo_ms3_cores(q_dehyd, det_dehyd, {}, analog_index=pms3_idx)
    assert len(hits_dehyd["QD"]) == 1
    assert hits_dehyd["QD"][0][0] == b_key


def test_smiles_score_invalid_smiles_with_use_ret_and_online_c3_strict_false(tmp_path: Path) -> None:
    torch.manual_seed(17)
    adduct_names = ["[M+H]+", "[M-H]-"]
    bag_cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=True,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=16,
        fragment_cuts=0,
        bits=True,
        formula=True,
    )
    bag_model = BagModel(bag_cfg).eval()
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_RET",
                "precursor_mz": 75.08,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 41.04, 57.07],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0],
                "collision_energy_ev": 20.0,
            }
        ]
    )
    spectra_bag, _ = cf_inf._pack_bag_scans(df, adduct_names, max_peaks=96, above_precursor_da=2.5)
    scans_row = np.array([0, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    scans_2d = scans_row[None, :]
    mass_1d = np.array([74.07], dtype=np.float64)
    from casmi.models.inverse.bag import smiles_score as bag_smi_score

    s1_m, x_m = bag_smi_score.score_smiles_candidates(
        bag_model,
        spectra_bag,
        scans_2d,
        mass_1d,
        [["CCCCO", "NOT_A_SMILES!!!", "CC(C)CO"]],
        torch.device("cpu"),
        score_cross=True,
        workers=1,
    )
    assert np.isfinite(s1_m[0][0]) and s1_m[0][0] > -1e8
    assert s1_m[0][1] == -1e9
    assert np.isfinite(s1_m[0][2]) and s1_m[0][2] > -1e8
    assert np.isfinite(x_m[0][0]) and x_m[0][1] == -1e9 and np.isfinite(x_m[0][2])

    s1_bad, x_bad = bag_smi_score.score_smiles_candidates(
        bag_model,
        spectra_bag,
        scans_2d,
        mass_1d,
        [["NOT_A_SMILES!!!", "ALSO_BAD((("]],
        torch.device("cpu"),
        score_cross=True,
        workers=1,
    )
    assert s1_bad[0].tolist() == [-1e9, -1e9]
    assert x_bad[0].tolist() == [-1e9, -1e9]

    static = tmp_path / "static_err"
    _write_synthetic_store_and_cat(static, ["CCCO", "CC(C)O", "CCOC"], include_optional_files=False)
    bundle = tmp_path / "bundle_err"
    art = bundle / "artifacts"
    art.mkdir(parents=True)
    _write_tiny_scorer(art / "scorer.pt")
    cfg = PipelineConfig(stage1_kind="crossfit", c3_mode="online", hidden_electron_shift="false")
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated_c3_failure")

    assets.c3_online_engine.generate_and_score = _boom
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_ERR",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    res_deg = predict_dataframe(q_df, assets, cfg, strict=False)
    assert len(res_deg.ranked_keys["Q_ERR"]) > 0
    assert any("c3_online:" in e and "simulated_c3_failure" in e for e in res_deg.report["errors"])
    with pytest.raises(RuntimeError, match="simulated_c3_failure"):
        predict_dataframe(q_df, assets, cfg, strict=True)


def test_select_candidate_formulas_centers_on_query_mass_and_pubchem_tiered_cap(tmp_path: Path) -> None:
    masses = np.linspace(500.0, 500.01, 400, dtype=np.float64)
    qm = 500.008
    order = np.arange(len(masses), dtype=np.int64)
    forms = np.zeros((len(masses), 16), dtype=np.int16)
    forms[:, 0] = np.arange(len(masses), dtype=np.int16)
    sel_f, _ = c3_online._select_candidate_formulas(
        qm,
        None,
        None,
        0.0,
        masses,
        order,
        forms,
        [],
        torch.device("cpu"),
        top_k=256,
        allow_decomp=False,
    )
    assert sel_f.shape == (256, 16)
    picked_ids = sel_f[:, 0].astype(np.int64)
    expected_ids = np.argsort(np.abs(masses - qm), kind="stable")[:256]
    assert set(picked_ids.tolist()) == set(expected_ids.tolist())
    assert int(np.argmin(np.abs(masses - qm))) in set(picked_ids.tolist())

    sel_f_decomp, _ = c3_online._select_candidate_formulas(
        200.08373,
        None,
        None,
        0.0,
        np.full(12, 200.08373, dtype=np.float64),
        np.arange(12, dtype=np.int64),
        np.tile(formula_vector(parse_formula("C13H12O2"))[None, :], (12, 1)),
        [],
        torch.device("cpu"),
        top_k=32,
        allow_decomp=True,
    )
    assert sel_f_decomp.shape[0] > 1

    lg_dir = tmp_path / "tiered_cap"
    lg_dir.mkdir(parents=True)
    c6h14_isomers = ["CCCCCC", "CCCCC(C)", "CCCC(C)C", "CCC(C)CC", "CC(C)C(C)C", "CCC(C)(C)C"]
    n_lg = 20
    lg_smis = [c6h14_isomers[i % len(c6h14_isomers)] for i in range(n_lg)]
    lg_iks = [f"TIERIK{i:08d}".encode("ascii") for i in range(n_lg)]
    lg_flags = np.full(n_lg, 17, dtype=np.uint8)
    lg_flags[2] = 2
    lg_flags[5] = 4
    lg_flags[7] = 8
    lg_flags[9] = 8
    lg_flags[11] = 8
    lg_fp = np.vstack([_pack_m2(s) for s in lg_smis]).astype(np.uint64)
    g_form = formula_vector(parse_formula("C6H14"))[None, :].astype(np.int16)
    raw_b = [s.encode("ascii") for s in lg_smis]
    np.save(lg_dir / "group_formula.npy", g_form)
    np.save(lg_dir / "group_off.npy", np.array([0, n_lg], dtype=np.int64))
    np.save(lg_dir / "fp.npy", lg_fp)
    np.save(lg_dir / "smiles_heap.npy", np.frombuffer(b"".join(raw_b), dtype=np.uint8))
    np.save(lg_dir / "smiles_off.npy", np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64))
    np.save(lg_dir / "ik14.npy", np.asarray(lg_iks, dtype="|S14"))
    np.save(lg_dir / "flags.npy", lg_flags)
    np.save(lg_dir / "np_likeness.npy", np.zeros(n_lg, dtype=np.float32))

    idx_tier = c3_pubchem_guided.PubChemFormulaIndex(lg_dir, default_large_group_limit=4)
    hits = idx_tier.select_same_formula_scaffolds(g_form, top_k=20)
    picked_rows = {h["row"] for h in hits}
    assert len(picked_rows) == 4
    assert {2, 5}.issubset(picked_rows)
    assert picked_rows.issubset({2, 5, 7, 9, 11})


def test_both_top_iso_topk_union_gpu_staging_and_fast_row_key_lookup(tmp_path: Path, monkeypatch) -> None:
    base_sc = np.array([1.0, 2.0, 3.0, 10.0, 9.0, 8.0], dtype=np.float64)
    prior_sc = np.array([20.0, 19.0, 18.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sel_single = cf_inf._select_iso_topk(
        base_sc, prior_sc, w_bag=1.0, alpha_prior=1.0, iso_topk=4, both_top=False
    )
    sel_both = cf_inf._select_iso_topk(
        base_sc, prior_sc, w_bag=1.0, alpha_prior=1.0, iso_topk=4, both_top=True
    )
    assert set(sel_single.tolist()) == {0, 1, 2, 3}
    assert set(sel_both.tolist()) == {0, 1, 3, 4}

    monkeypatch.setattr(cf_inf, "_is_low_vram_cuda", lambda dev: True)
    cuda_dev = torch.device("cuda:0")
    assert cf_inf._should_stage_gpu(PipelineConfig(stage_gpu_models="auto"), cuda_dev) is True
    assert cf_inf._should_stage_gpu(PipelineConfig(stage_gpu_models="false"), cuda_dev) is False
    assert cf_inf._should_stage_gpu(PipelineConfig(stage_gpu_models="true"), cuda_dev) is True
    assert cf_inf._should_stage_gpu(PipelineConfig(stage_gpu_models="true"), torch.device("cpu")) is False
    assert cf_inf._effective_iso_pair_budget(PipelineConfig(iso_pair_budget=800_000), cuda_dev) == 250_000
    assert cf_inf._effective_iso_pair_budget(PipelineConfig(iso_pair_budget=120_000), cuda_dev) == 120_000

    moved_log: list[str] = []
    cache_clears: list[str] = []

    class _DummyMod:
        def to(self, dev):
            moved_log.append(str(dev))
            return self

    monkeypatch.setattr(cf_inf, "_clear_cuda_cache", lambda dev: cache_clears.append(str(dev)))
    with cf_inf._staged_on_device([_DummyMod()], cuda_dev, True):
        assert moved_log == ["cuda:0"]
    assert moved_log == ["cuda:0", "cpu"]
    assert cache_clears == ["cuda:0"]

    enol = "CC(O)=CC(=O)C"
    normal = "CCCO"
    ext_s = "c1ccccc1"
    store_d, cat_d = _write_synthetic_store_and_cat(tmp_path / "fast_keys", [enol, normal], include_optional_files=True)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    smis_ord = cf_inf._decode_row_smiles(
        np.array([0, 1], dtype=np.int64), np.array([False, False], dtype=np.bool_), store_smi, ext_smi
    )
    enol_idx = smis_ord.index(enol)
    enol_mk = str(metric_key(enol))
    np.save(store_d / "key_rows.npy", np.array([enol_idx], dtype=np.int64))
    np.save(store_d / "key.npy", np.asarray([enol_mk.encode("ascii")], dtype="|S14"))

    s_ik, s_kr, s_k, ext_k = cf_inf._load_store_key_lookup(store_d, cat)
    assert s_ik is not None and s_kr is not None and s_k is not None and ext_k == []
    assets_fk = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=s_ik,
        store_key_rows=s_kr,
        store_key=s_k,
        ext_keys=[str(metric_key(ext_s))],
    )
    decoded = cf_inf._decode_row_keys(
        np.array([0, 1, 0], dtype=np.int64),
        np.array([False, False, True], dtype=np.bool_),
        [smis_ord[0], smis_ord[1], ext_s],
        assets_fk,
    )
    assert decoded == [str(metric_key(smis_ord[0])), str(metric_key(smis_ord[1])), str(metric_key(ext_s))]

    assets_no_kr = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        store_ik14=s_ik,
        store_key_rows=None,
        store_key=None,
        ext_keys=[],
    )
    decoded_fb = cf_inf._decode_row_keys(
        np.array([enol_idx], dtype=np.int64),
        np.array([False], dtype=np.bool_),
        [enol],
        assets_no_kr,
    )
    assert decoded_fb == [enol_mk]


def test_online_c3_ensembles_all_bag_models_fp_bitquery_and_formula(monkeypatch) -> None:
    bag_serve = __import__("casmi.models.inverse.bag.serve", fromlist=["serve"])
    bag_smi_score = __import__("casmi.models.inverse.bag.smiles_score", fromlist=["smiles_score"])

    f_c3h6o2 = formula_vector(parse_formula("C3H6O2")).astype(np.int16)
    f_c2h6n2o = formula_vector(parse_formula("C2H6N2O")).astype(np.int16)
    g_form = np.stack([f_c3h6o2, f_c2h6n2o], axis=0)
    g_mass = g_form.astype(np.float64) @ ELEMENT_MASSES
    ord_m = np.argsort(g_mass)
    g_form = g_form[ord_m]
    g_mass = g_mass[ord_m]

    class _ToyFormulaMod:
        def __init__(self, pref_n: float):
            self.pref_n = float(pref_n)

        def loglik(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            n_col = f[..., 2].float()
            return self.pref_n * n_col + u[..., 0]

    class _ToyBagModel:
        def __init__(self, name: str, bits_val: float, bq_vec: np.ndarray, bit_scale: float, pref_n: float, fw: float):
            self.name = name
            self.cfg = SimpleNamespace(formula=True)
            self._bits_val = float(bits_val)
            self._bq_vec = bq_vec.astype(np.float32)
            self._bit_scale = float(bit_scale)
            self.log_bit_scale = torch.tensor(math.log(bit_scale))
            self.formula = _ToyFormulaMod(pref_n)
            self._fw = float(fw)
            self.mass_weight = torch.tensor(1.0)

        def bit_scale(self) -> torch.Tensor:
            return torch.tensor(self._bit_scale, dtype=torch.float32)

        def formula_w(self) -> torch.Tensor:
            return torch.tensor(self._fw, dtype=torch.float32)

        def mass_term(self, ppm: torch.Tensor) -> torch.Tensor:
            return -0.01 * ppm.abs()

    d_bits = 2048
    bq0 = np.zeros(d_bits, dtype=np.float32)
    bq0[0] = 3.0
    bq1 = np.zeros(d_bits, dtype=np.float32)
    bq1[1] = 5.0

    bm0 = _ToyBagModel("m0", bits_val=2.0, bq_vec=bq0, bit_scale=10.0, pref_n=1.0, fw=1.0)
    bm1 = _ToyBagModel("m1", bits_val=-2.0, bq_vec=bq1, bit_scale=20.0, pref_n=-4.0, fw=1.0)

    encoded_models: list[str] = []

    class _FakeServeEngine:
        def __init__(self, model, dummy_mem, spectra, device, **kw):
            self.model = model
            self.pool = SimpleNamespace(shutdown=lambda wait=True: None)

        def encode_units(self, scans_arr: np.ndarray, mass_arr: np.ndarray) -> dict[str, torch.Tensor]:
            encoded_models.append(self.model.name)
            n = len(scans_arr)
            return {
                "bits": torch.full((n, d_bits), self.model._bits_val, dtype=torch.float32),
                "bit_query": torch.from_numpy(np.tile(self.model._bq_vec[None, :], (n, 1))),
                "formula": torch.zeros((n, 4), dtype=torch.float32),
            }

    def _fake_score_ens(models, spectra, scans, masses, s_lists, device, **kw):
        s1 = [np.ones(len(sl), dtype=np.float64) for sl in s_lists]
        cr = [np.zeros(len(sl), dtype=np.float64) for sl in s_lists]
        return s1, cr

    def _fake_score_single(model, spectra, scans, masses, s_lists, device, **kw):
        s1 = [np.ones(len(sl), dtype=np.float64) for sl in s_lists]
        cr = [np.zeros(len(sl), dtype=np.float64) for sl in s_lists]
        return s1, cr

    monkeypatch.setattr(bag_serve, "ServeEngine", _FakeServeEngine)
    monkeypatch.setattr(bag_smi_score, "score_smiles_candidates_ensemble", _fake_score_ens)
    monkeypatch.setattr(bag_smi_score, "score_smiles_candidates", _fake_score_single)

    cat_stub = SimpleNamespace(group_mass=g_mass, group_formula=g_form, group_off=np.array([0, 10, 20], dtype=np.int64))
    assets_ens = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=bm0,
        effective_bag_models=lambda: [bm0, bm1],
        isophys_model=None,
        effective_iso_models=lambda: [],
        analog_index=None,
        cat=cat_stub,
        store_smi=None,
    )

    seen_ctx: list[dict] = []

    def _spy_extra(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        seen_ctx.append(bag_ctx)
        return [{"smiles": "CCC(=O)O", "route": "c3_writer", "pms3": 0.0, "writer_logp": -1.0, "writer_count": 2}]

    eng_ens = c3_online.OnlineC3Engine(
        assets_ens,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        workers=1,
        extra_candidates_fn=_spy_extra,
    )
    qm = float(f_c3h6o2.astype(np.float64) @ ELEMENT_MASSES)
    eng_ens.generate_and_score(
        ["Q1"],
        {"Q1": []},
        {"Q1": qm},
        bag_spectra=SimpleNamespace(),
        bag_scans_by_mid={"Q1": np.array([0, -1], dtype=np.int32)},
        strict=True,
        stage_gpu=False,
    )

    assert encoded_models == ["m0", "m1"]
    assert len(seen_ctx) == 1
    ctx = seen_ctx[0]
    exp_fp = 0.5 * (float(torch.sigmoid(torch.tensor(2.0))) + float(torch.sigmoid(torch.tensor(-2.0))))
    assert np.allclose(ctx["query_fp_probs"], exp_fp, atol=1e-5)
    assert float(ctx["bit_query"][0]) == pytest.approx(0.5, abs=1e-5)
    assert float(ctx["bit_query"][1]) == pytest.approx(0.5, abs=1e-5)
    assert ctx["top_formulas"][0] == "C3H6O2"

    seen_single: list[dict] = []
    encoded_models.clear()
    assets_s = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=bm0,
        effective_bag_models=lambda: [bm0],
        isophys_model=None,
        effective_iso_models=lambda: [],
        analog_index=None,
        cat=cat_stub,
        store_smi=None,
    )
    eng_s = c3_online.OnlineC3Engine(
        assets_s,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        workers=1,
        extra_candidates_fn=lambda b, s: (seen_single.append(b) or [{"smiles": "CCC(=O)O", "route": "c3_writer"}]),
    )
    eng_s.generate_and_score(
        ["Q1"],
        {"Q1": []},
        {"Q1": qm},
        bag_spectra=SimpleNamespace(),
        bag_scans_by_mid={"Q1": np.array([0, -1], dtype=np.int32)},
        strict=True,
        stage_gpu=False,
    )
    assert encoded_models == ["m0"]
    assert seen_single[0]["top_formulas"][0] == "C2H6N2O"
    assert float(seen_single[0]["bit_query"][0]) == pytest.approx(3.0, abs=1e-5)
    assert float(seen_single[0]["query_fp_probs"][0]) == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))), abs=1e-5)


def test_get_analog_mk_aliases_zero_rdkit_when_by_pol_populated(monkeypatch) -> None:
    enol = "CC(O)=CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = str(metric_key(enol))
    assert enol_ik != canon_mk

    mk_calls: list[str] = []

    def _spy_mk(smi: str) -> str:
        mk_calls.append(smi)
        return str(metric_key(smi))

    monkeypatch.setattr(cf_inf, "_cached_metric_key", _spy_mk)

    an_idx = SimpleNamespace(
        by_pol={
            1: SimpleNamespace(
                keys=np.asarray([canon_mk, "OTHERCANON0001"], dtype=object),
                ik14s=np.asarray([enol_ik, "OTHERCANON0001"], dtype=object),
            ),
            -1: SimpleNamespace(
                keys=np.asarray(["NEGCANON000001"], dtype=object),
                ik14s=np.asarray(["NEGRAWALIAS001"], dtype=object),
            ),
        },
        own_map={"OWNRAWALIAS001": "OWNCANON000001"},
        ref_smiles={canon_mk: enol, "OTHERCANON0001": "CCO"},
    )
    c1_stub = SimpleNamespace(ik14_to_canon={"C1RAWALIAS0001": "C1CANON0000001"})
    assets = SimpleNamespace(analog_index=an_idx, c1_lib=c1_stub, analog_mk_aliases=None)

    aliases = cf_inf._get_analog_mk_aliases(assets)
    assert mk_calls == []
    assert enol_ik in aliases[canon_mk]
    assert canon_mk in aliases[enol_ik]
    assert "NEGRAWALIAS001" in aliases["NEGCANON000001"]
    assert "OWNRAWALIAS001" in aliases["OWNCANON000001"]
    assert "C1RAWALIAS0001" in aliases["C1CANON0000001"]
    assert "OTHERCANON0001" not in aliases

    an_no_pol = SimpleNamespace(ref_smiles={enol_ik: enol})
    assets_fb = SimpleNamespace(analog_index=an_no_pol, c1_lib=None, analog_mk_aliases=None)
    aliases_fb = cf_inf._get_analog_mk_aliases(assets_fb)
    assert len(mk_calls) == 1
    assert enol_ik in aliases_fb[canon_mk]


def test_score_analog_chunk_skips_canon_metric_key_on_raw_candidates(monkeypatch) -> None:
    enol = "CC(O)=CC(=O)C"
    keto = "CC(=O)CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = str(metric_key(enol))
    mass_e = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(enol)))

    canon_calls: list[str] = []

    def _spy_canon(smi: str) -> str:
        canon_calls.append(smi)
        return str(metric_key(smi))

    monkeypatch.setattr(c3_online, "_canon_metric_key", _spy_canon)
    cat_stub = SimpleNamespace(group_formula=np.zeros((0, 16), dtype=np.int16))
    assets = SimpleNamespace(
        device=torch.device("cpu"),
        cat=cat_stub,
        store_smi=None,
        analog_index=None,
    )
    engine = c3_online.OnlineC3Engine(assets, use_pubchem=False, use_coco=False, workers=1)
    scores = engine._score_analog_chunk(
        ["Q1"],
        {"Q1": [(enol_ik, enol, "test", 0.0, None, 0), ("LFQSCWFLJHTTHZ", "CCO", "test", 0.0, None, 0)]},
        {
            "Q1": [
                {
                    "ref_key": canon_mk,
                    "ref_metric_key": canon_mk,
                    "ref_smiles": keto,
                    "sim_joint": 0.85,
                    "sim_unshifted": 0.85,
                    "sim_shifted": 0.85,
                    "n_unshifted": 4,
                    "n_shifted": 0,
                    "is_plausible_edit": True,
                    "n_spec_hits": 1,
                    "delta_mass": 0.0,
                }
            ]
        },
        {"Q1": mass_e},
    )
    assert canon_calls == []
    assert scores["Q1"].shape == (2,)


def test_probe_electron_shift_and_analog_aliases_skip_disk_and_canon_rdkit(monkeypatch) -> None:
    import casmi.core.chem as core_chem

    def _forbid_disk_mk(*args, **kwargs):
        raise AssertionError("disk MetricKeys must not be instantiated")

    monkeypatch.setattr(core_chem, "MetricKeys", _forbid_disk_mk)
    enol = "CC(O)=CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = str(metric_key(enol))

    ref_smis = {f"SYNTH{i:09d}": "CCO" for i in range(10_005)}
    ref_smis[enol_ik] = enol
    assets_big = SimpleNamespace(analog_index=SimpleNamespace(ref_smiles=ref_smis), c1_lib=None, analog_mk_aliases=None)
    aliases = cf_inf._get_analog_mk_aliases(assets_big)
    assert enol_ik in aliases[canon_mk]

    mk_calls: list[str] = []

    def _spy_mk(smi: str) -> str:
        mk_calls.append(smi)
        return str(metric_key(smi))

    monkeypatch.setattr(cf_inf, "_cached_metric_key", _spy_mk)
    c1_stub = SimpleNamespace(
        n=1,
        n_train=1,
        ik14=np.array(["AAAAAAAAAAAAAA"], dtype=object),
        key=np.array(["AAAAAAAAAAAAAA"], dtype=object),
        has_canon_key=np.array([True], dtype=np.bool_),
        smiles=np.array(["CCO"], dtype=object),
        precursor=np.array([201.1], dtype=np.float64),
        mass=np.array([200.1], dtype=np.float64),
        neutral_mass=np.array([200.1], dtype=np.float64),
        pol=np.array([1], dtype=np.int8),
        indices_for_keys=lambda ks: np.zeros(0, dtype=np.int64),
        row_matches_keys=lambda r, ks: False,
        candidates=lambda qn, pol, dimer, window_da, ok, precursor_mz: np.array([0], dtype=np.int64),
        load_peaks=lambda need, cache: cache.update(
            {0: (np.array([100.0], dtype=np.float64), np.array([1.0], dtype=np.float64))}
        ),
    )
    q_df = pl.DataFrame({
        "molecule_id": ["Q1"],
        "precursor_mz": [201.1],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "instrument_type": ["orbitrap"],
        "ms2_mzs": [[100.0]],
        "ms2_normalized_intensities": [[1.0]],
    })
    cf_inf._probe_electron_shift_errors(
        q_df, c1_stub, ["orbitrap"], removed_keys={"OTHERKEY000001"}, per_mol_removed_keys=None
    )
    assert mk_calls == []
    c1_stub.has_canon_key = np.array([False], dtype=np.bool_)
    cf_inf._probe_electron_shift_errors(
        q_df, c1_stub, ["orbitrap"], removed_keys={"OTHERKEY000001"}, per_mol_removed_keys=None
    )
    assert mk_calls == ["CCO"]


def test_rank_regioisomers_prefers_query_fp_match_and_early_exit_default() -> None:
    import inspect

    from casmi.models.writer.decode import decode_portfolio

    sig = inspect.signature(decode_portfolio)
    assert sig.parameters["early_exit_frac"].default == 1.0

    target = "Cc1ccc(O)cc1"
    decoy = "Cc1ccccc1O"
    q_m2 = c3_online._unit_q_m2(c3_online._m2_bag_bits(Chem.MolFromSmiles(target)))
    assert q_m2 is not None
    ranked = c3_online._rank_regioisomers([decoy, target], q_m2, 1)
    assert ranked == [target]


def test_decompose_mass_chnops_covers_triphosphate_and_sulfated_sugar() -> None:
    from casmi.core.chem import ELEMENT_MASSES, formula_vector, parse_formula

    for fstr in ("C10H16N5O13P3", "C6H12O9S"):
        fv = formula_vector(parse_formula(fstr))
        qm = float(fv.astype(np.float64) @ ELEMENT_MASSES)
        out = c3_online.decompose_mass_chnops(qm, 0.015, max_out=512, allow_halogens=False)
        assert any(np.array_equal(row, fv) for row in out), f"missing {fstr}"
