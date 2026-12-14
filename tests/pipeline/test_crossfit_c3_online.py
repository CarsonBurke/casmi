from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.models.generate import couple as gen_couple
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.pipeline.crossfit import (
    analog_engine,
    c1_gate,
    c3_online,
    c3_pseudo_ms3,
    c3_pubchem_guided,
    c3_site_score,
    catalogue,
    scorer,
)
from casmi.pipeline.crossfit.inference import InferenceAssets, predict_dataframe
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

    hook_seen: list[tuple[str, set[str], set[str]]] = []

    def _extra_hook(bag: dict, seeds: dict) -> list[dict]:
        hook_seen.append((str(bag["molecule_id"]), set(bag.keys()), set(seeds.keys())))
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
    assert default_cfg.c3_interleave == "bayesian"
    assert default_cfg.effective_c3_mode() == "off"
    assert PipelineConfig(use_c3=True).effective_c3_mode() == "static"
    assert PipelineConfig(c3_mode="online").effective_c3_mode() == "online"

    for bad_kw in (
        {"c3_mode": "invalid"},
        {"c3_interleave": "linear"},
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
