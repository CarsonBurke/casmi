from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.writer.decode import WriterCandidateProvider
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import analog_engine, bench_f0


def _load_script(name: str, rel_path: str):
    if name in sys.modules:
        return sys.modules[name]
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, repo / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk(smi: str) -> str:
    val = metric_key(smi)
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def test_seed_mask_policy_enforces_excl_tan_cap_and_generic_skeleton() -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    truth = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    truth_k = _mk(truth)
    near_tan = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12"
    same_skel_low_tan = "O=c1cc(-c2ccc(Cl)c(N)c2)[nH]c2c(F)c(OC)cc(Br)c12"
    excl_mol = "CC(=O)Oc1ccccc1C(=O)O"
    excl_k = _mk(excl_mol)
    clean_mol = "CCCC(=O)O"
    clean_k = _mk(clean_mol)

    cache: dict[str, tuple[object | None, str]] = {}
    tfp, tsk = mod.seed_fp_and_skel(truth, cache)
    nfp, _ = mod.seed_fp_and_skel(near_tan, cache)
    sfp, ssk = mod.seed_fp_and_skel(same_skel_low_tan, cache)
    assert tfp is not None and nfp is not None and sfp is not None
    assert tsk != ""
    assert ssk == tsk
    assert DataStructs.TanimotoSimilarity(tfp, nfp) >= 0.65
    assert DataStructs.TanimotoSimilarity(tfp, sfp) < 0.65

    policy = mod.SeedMaskPolicy(
        tan_cap=0.65,
        removed_keys={excl_k},
        per_mol_removed_keys={"Q1": {truth_k}},
        truth_fp_skel={"Q1": (tfp, tsk)},
        seed_cache=cache,
    )

    assert policy.check_seed("Q1", truth, key=truth_k) == "excl"
    assert policy.check_seed("Q1", excl_mol, key=excl_k) == "excl"
    assert policy.check_seed("Q1", near_tan) == "tan_cap"
    assert policy.check_seed("Q1", same_skel_low_tan) == "skel"
    assert policy.check_seed("Q1", clean_mol, key=clean_k) == ""

    raw_nbs = [
        {"ref_key": excl_k, "ref_ik14": excl_k, "ref_smiles": excl_mol, "sim_joint": 0.9},
        {"ref_key": _mk(near_tan), "ref_ik14": _mk(near_tan), "ref_smiles": near_tan, "sim_joint": 0.8},
        {"ref_key": _mk(same_skel_low_tan), "ref_ik14": _mk(same_skel_low_tan), "ref_smiles": same_skel_low_tan, "sim_joint": 0.7},
        {"ref_key": clean_k, "ref_ik14": clean_k, "ref_smiles": clean_mol, "sim_joint": 0.5},
    ]
    kept_nbs, nb_drops = policy.filter_analog_neighbors("Q1", raw_nbs)
    assert [r["ref_key"] for r in kept_nbs] == [clean_k]
    assert kept_nbs[0]["sim"] == pytest.approx(0.5)
    assert nb_drops["excl"] == 1
    assert nb_drops["tan_cap"] == 1
    assert nb_drops["skel"] == 1

    kept_smis, smi_drops = policy.filter_smiles_pairs(
        "Q1",
        [(excl_k, excl_mol), ("", near_tan), ("", same_skel_low_tan), (clean_k, clean_mol)],
    )
    assert kept_smis == [clean_mol]
    assert smi_drops["excl"] == 1 and smi_drops["tan_cap"] == 1 and smi_drops["skel"] == 1

    kept_cores, core_drops = policy.filter_pms3_cores(
        "Q1",
        [
            (near_tan, "glycosyl", "C6H12O6", 0.9),
            (same_skel_low_tan, "glycosyl", "C6H12O6", 0.8),
            (clean_mol, "acid", "C2H4O2", 0.6),
        ],
    )
    assert [c[0] for c in kept_cores] == [clean_mol]
    assert core_drops["tan_cap"] == 1 and core_drops["skel"] == 1


def test_masked_pubchem_index_and_audited_engine_zero_leaks() -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    truth = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    truth_k = _mk(truth)
    near_tan = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12"
    same_skel = "O=c1cc(-c2ccc(Cl)c(N)c2)[nH]c2c(F)c(OC)cc(Br)c12"
    clean_parent = "CC(=O)O"
    clean_k = _mk(clean_parent)

    cache: dict[str, tuple[object | None, str]] = {}
    tfp, tsk = mod.seed_fp_and_skel(truth, cache)
    policy = mod.SeedMaskPolicy(
        tan_cap=0.65,
        removed_keys=set(),
        per_mol_removed_keys={"Q1": {truth_k}},
        truth_fp_skel={"Q1": (tfp, tsk)},
        seed_cache=cache,
    )

    class _StubPC:
        _fadvise_count = 0

        def release_page_cache(self) -> int:
            self._fadvise_count += 1
            return 1

        def select_parents(self, *args, exclude_ik14s=None, top_k=48, **kwargs):
            return [
                {"smiles": truth, "ik14": truth_k, "edit_name": "add_methyl"},
                {"smiles": near_tan, "ik14": _mk(near_tan), "edit_name": "add_methyl"},
                {"smiles": same_skel, "ik14": _mk(same_skel), "edit_name": "add_methyl"},
                {"smiles": clean_parent, "ik14": clean_k, "edit_name": "add_methyl"},
            ][:top_k]

        def select_parents_2edit(self, *args, exclude_ik14s=None, top_k=16, **kwargs):
            return [
                {"smiles": near_tan, "ik14": _mk(near_tan), "edit1": "add_methyl", "edit2": "add_OH"},
                {"smiles": clean_parent, "ik14": clean_k, "edit1": "add_methyl", "edit2": "add_OH"},
            ][:top_k]

        def select_same_formula_scaffolds(self, *args, exclude_ik14s=None, top_k=12, **kwargs):
            return [
                {"smiles": same_skel, "ik14": _mk(same_skel)},
                {"smiles": clean_parent, "ik14": clean_k},
            ][:top_k]

        def select_retrosynthetic_cores(self, *args, exclude_ik14s=None, top_k=24, **kwargs):
            return [
                {"smiles": near_tan, "ik14": _mk(near_tan), "partner_role": "glycosyl", "partner_formula": "C6H12O6"},
                {"smiles": clean_parent, "ik14": clean_k, "partner_role": "acid", "partner_formula": "C2H4O2"},
            ][:top_k]

    masked_pc = mod.MaskedPubChemFormulaIndex(_StubPC(), policy)
    tagged_excl = {truth_k, f"{mod.BENCH_MID_PREFIX}Q1"}

    assert [h["smiles"] for h in masked_pc.select_parents(exclude_ik14s=tagged_excl, top_k=4)] == [clean_parent]
    assert [h["smiles"] for h in masked_pc.select_parents_2edit(exclude_ik14s=tagged_excl, top_k=4)] == [clean_parent]
    assert [h["smiles"] for h in masked_pc.select_same_formula_scaffolds(exclude_ik14s=tagged_excl, top_k=4)] == [clean_parent]
    assert [h["smiles"] for h in masked_pc.select_retrosynthetic_cores(exclude_ik14s=tagged_excl, top_k=4)] == [clean_parent]
    assert masked_pc.filtered_counts["excl"] == 1
    assert masked_pc.filtered_counts["tan_cap"] == 3
    assert masked_pc.filtered_counts["skel"] == 2

    assets = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=None,
        isophys_model=None,
        analog_index=None,
        cat=None,
        store_smi=None,
    )
    engine = mod.AuditedOnlineC3Engine(
        assets,
        policy=policy,
        pubchem_index=masked_pc,
        use_pubchem=True,
        use_pubchem_2edit=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        workers=1,
    )
    q_scans = {
        "Q1": [
            {
                "precursor_mz": 75.044,
                "adduct": "[M+H]+",
                "mz": np.array([45.033, 57.033], dtype=np.float64),
                "intensity": np.array([1.0, 0.5], dtype=np.float32),
            }
        ]
    }
    clean_nbs = [
        {
            "ref_key": clean_k,
            "ref_ik14": clean_k,
            "ref_metric_key": clean_k,
            "ref_smiles": clean_parent,
            "ref_nm": float(Descriptors.ExactMolWt(Chem.MolFromSmiles(clean_parent))),
            "delta_mass": 14.01565,
            "sim_joint": 0.5,
            "sim_unshifted": 0.4,
            "sim_shifted": 0.3,
            "n_unshifted": 3,
            "n_shifted": 2,
            "is_plausible_edit": True,
            "n_spec_hits": 1,
        }
    ]
    out, _stats = engine.generate_and_score(
        ["Q1"],
        q_scans,
        {"Q1": 74.0368},
        cat_top_smis_by_mid={"Q1": [clean_parent]},
        analog_neighbors_by_mid={"Q1": clean_nbs},
        per_mol_removed_keys={"Q1": tagged_excl},
        strict=True,
    )
    assert sum(engine.leak_counts.values()) == 0
    assert "Q1" in engine.expand_times and engine.expand_times["Q1"] >= 0.0
    assert "Q1" in out and len(out["Q1"]) > 0

    leaky_engine = mod.AuditedOnlineC3Engine(
        assets,
        policy=policy,
        use_pubchem=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        workers=1,
    )
    leaky_engine.generate_and_score(
        ["Q1"],
        q_scans,
        {"Q1": 74.0368},
        cat_top_smis_by_mid={"Q1": [near_tan]},
        per_mol_removed_keys={"Q1": tagged_excl},
        strict=True,
    )
    assert leaky_engine.leak_counts["tan_cap"] >= 1


def test_writer_adapter_hookup_tiny_config_masks_seeds_and_preserves_truth(tmp_path: Path) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    vocab = Vocab.default()
    adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+"])
    cfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        d=64,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=36,
        spectra=2,
        peaks=16,
        alts=2,
        d_alt=16,
        mass_bands=8,
        sources=2,
        energies=3,
        adducts=len(adduct_vocab),
        context=2,
        context_v2=True,
        annotated=False,
    )
    torch.manual_seed(11)
    model = AnalogWriter(cfg, vocab).eval()

    with pytest.raises(ValueError):
        WriterCandidateProvider(model, vocab, adduct_vocab, temp_scale=0.0)

    provider = WriterCandidateProvider(
        model,
        vocab,
        adduct_vocab,
        preset="v2",
        draws_per_slice=4,
        width=4,
        max_candidates=16,
        seed=3,
        temp_scale=0.9,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
    )
    assert provider.temp_scale == pytest.approx(0.9)

    blocked_smi = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)cc12"
    blocked_k = _mk(blocked_smi)
    allowed_smi = "CC(=O)O"
    allowed_k = _mk(allowed_smi)
    truth_smi = "CCC(=O)O"
    truth_k = _mk(truth_smi)

    train_p = tmp_path / "train.parquet"
    pl.DataFrame(
        [
            {
                "inchikey": f"{blocked_k}-UHFFFAOYSA-N",
                "inchikey14": blocked_k,
                "normalized_smiles": blocked_smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": float(Descriptors.ExactMolWt(Chem.MolFromSmiles(blocked_smi))) + PROTON,
                "collision_energy_ev": 20.0,
                "ms2_mzs": [105.033, 153.018, 225.055],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0],
            },
            {
                "inchikey": f"{allowed_k}-UHFFFAOYSA-N",
                "inchikey14": allowed_k,
                "normalized_smiles": allowed_smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": float(Descriptors.ExactMolWt(Chem.MolFromSmiles(allowed_smi))) + PROTON,
                "collision_energy_ev": 20.0,
                "ms2_mzs": [43.018, 45.033],
                "ms2_normalized_intensities": [0.7, 1.0],
            },
        ]
    ).write_parquet(train_p)

    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)
    lookup = mod.build_analog_lookup(
        an_idx,
        adduct_vocab,
        removed_rows=np.array([0], dtype=np.int64),
        removed_keys={blocked_k},
    )
    assert lookup is not None
    assert lookup(blocked_k) is None
    got_ok = lookup(allowed_k)
    assert got_ok is not None
    assert got_ok["smiles"] == allowed_smi
    assert len(got_ok["mz"]) == 2
    assert got_ok["carrier"] >= 0

    cache: dict[str, tuple[object | None, str]] = {}
    tfp, tsk = mod.seed_fp_and_skel("O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", cache)
    policy = mod.SeedMaskPolicy(
        tan_cap=0.65,
        removed_keys={blocked_k},
        per_mol_removed_keys={"Q1": {truth_k}},
        truth_fp_skel={"Q1": (tfp, tsk)},
        seed_cache=cache,
    )

    seen_calls: list[dict] = []

    class _SpyProvider:
        adduct_carrier = provider.adduct_carrier
        adduct_vocab = provider.adduct_vocab
        model = provider.model

        def __call__(self, **kwargs):
            seen_calls.append(kwargs)
            return [
                {
                    "smiles": truth_smi,
                    "key": truth_k,
                    "formula": "C3H6O2",
                    "route": "c3_writer",
                    "source": "c3_writer",
                    "pms3": 0.0,
                    "writer_logp": -1.2,
                    "writer_count": 3,
                }
            ]

    spy_audit: Counter[str] = Counter()
    spy_extra = mod.make_masked_writer_extra_fn(
        _SpyProvider(),
        policy,
        analog_lookup=lookup,
        max_formulas=2,
        max_candidates=16,
        audit=spy_audit,
        ref_smiles=an_idx.ref_smiles,
    )
    bag_ctx = {
        "molecule_id": "Q1",
        "query_mass": 74.0368,
        "scans": [
            {
                "adduct": "[M+H]+",
                "precursor_mz": 75.044,
                "ce": [20.0],
                "mz": np.array([45.033, 57.033], dtype=np.float64),
                "intensity": np.array([1.0, 0.4], dtype=np.float32),
            }
        ],
        "top_formulas": ["C3H6O2"],
        "top_formula_vecs": [formula_vector(parse_formula("C3H6O2"))],
        "cat_top_smiles": [blocked_smi, allowed_smi],
    }
    seeds_ctx = {
        "analog_neighbors": [
            {"ref_key": blocked_k, "ref_ik14": blocked_k, "ref_smiles": blocked_smi, "sim_joint": 0.95},
            {
                "ref_key": allowed_k,
                "ref_ik14": allowed_k,
                "ref_smiles": allowed_smi,
                "sim_joint": 0.60,
                "carrier": None,
                "adduct": None,
            },
        ],
        "spec_seeds": [(blocked_k, blocked_smi, 254.05, 0.95), (allowed_k, allowed_smi, 60.02, 0.60)],
        "exclude_keys": {truth_k, blocked_k},
    }
    spy_rows = spy_extra(bag_ctx, seeds_ctx)
    assert len(spy_rows) == 1 and spy_rows[0]["key"] == truth_k
    assert spy_audit["writer_seed_leaks"] == 0
    assert spy_audit["writer_filtered_nb_excl"] == 1
    assert spy_audit["writer_filtered_spec_excl"] == 1
    assert spy_audit["writer_filtered_cat_excl"] == 1
    assert len(seen_calls) == 1
    assert seen_calls[0]["exclude_keys"] is None
    assert [s.smiles for s in seen_calls[0]["spectral_analogs"]] == [allowed_smi]
    assert seen_calls[0]["spectral_analogs"][0].carrier == got_ok["carrier"]
    assert [s.smiles for s in seen_calls[0]["db_seeds"]] == [allowed_smi]

    real_audit: Counter[str] = Counter()
    real_extra = mod.make_masked_writer_extra_fn(
        provider,
        policy,
        analog_lookup=lookup,
        max_formulas=2,
        max_candidates=16,
        audit=real_audit,
        ref_smiles=an_idx.ref_smiles,
    )
    assets = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=None,
        isophys_model=None,
        analog_index=an_idx,
        cat=None,
        store_smi=None,
    )
    engine = mod.AuditedOnlineC3Engine(
        assets,
        policy=policy,
        use_pubchem=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        workers=1,
        extra_candidates_fn=real_extra,
    )
    out, _ = engine.generate_and_score(
        ["Q1"],
        {"Q1": bag_ctx["scans"]},
        {"Q1": 74.0368},
        cat_top_smis_by_mid={"Q1": [allowed_smi]},
        analog_neighbors_by_mid={
            "Q1": [
                {
                    "ref_key": allowed_k,
                    "ref_ik14": allowed_k,
                    "ref_metric_key": allowed_k,
                    "ref_smiles": allowed_smi,
                    "ref_nm": 60.0211,
                    "delta_mass": 14.01565,
                    "sim_joint": 0.60,
                    "sim_unshifted": 0.5,
                    "sim_shifted": 0.4,
                    "n_unshifted": 2,
                    "n_shifted": 1,
                    "is_plausible_edit": True,
                    "n_spec_hits": 1,
                }
            ]
        },
        removed_rows=np.array([0], dtype=np.int64),
        removed_keys={blocked_k},
        per_mol_removed_keys={"Q1": {truth_k, f"{mod.BENCH_MID_PREFIX}Q1"}},
        strict=True,
    )
    assert sum(engine.leak_counts.values()) == 0
    assert real_audit["writer_seed_leaks"] == 0
    assert real_audit["writer_queries"] == 1
    assert "Q1" in out

    ranked = {"Q1": mod.rank_c3_candidates([{"smiles": truth_smi, "key": truth_k, "s1": 2.0, "cross": 0.5, "iso": 1.0, "iso_valid": True, "an": 0.3, "pms3": 0.0, "prior": 0.1, "route": "c3_writer"}])}
    summary = mod.summarize_subset_results(
        ["Q1"],
        {"Q1": truth_k},
        ranked,
        ranked,
        [0.12],
        0.12,
        {"total_leaks": 0},
    )
    assert summary["rr"] == 1.0
    assert summary["route_breakdown"]["writer_hits"]["top1"] == 1
    assert summary["route_breakdown"]["edit_hits"]["top1"] == 0


def test_scoreboard_c3_bench_auto_discovery_and_parquet_schema_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    sb = _load_script("scoreboard", "scripts/crossfit/scoreboard.py")

    c3b_df = pl.DataFrame(
        {
            "bag": [1, 2],
            "mol_id": [10, 11],
            "molecule_id": ["B1", "B2"],
            "key": ["TRUTH_B1", "TRUTH_B2"],
            "cluster": [100, 101],
            "fold": [0, 0],
            "remove_ik14s_tan85": [["TRUTH_B1", "LIB_DECOY_B1"], ["TRUTH_B2"]],
            "remove_ik14s_tan65": [["TRUTH_B1", "LIB_DECOY_B1"], ["TRUTH_B2", "LIB_DECOY_B2"]],
            "remove_db_ik14s_tan85": [["TRUTH_B1", "LIB_DECOY_B1", "DB_DECOY_B1"], ["TRUTH_B2"]],
            "remove_db_ik14s_tan65": [["TRUTH_B1", "LIB_DECOY_B1", "DB_DECOY_B1"], ["TRUTH_B2", "LIB_DECOY_B2"]],
        }
    )
    c3a_df = pl.DataFrame(
        {
            "bag": [3, 4],
            "mol_id": [12, 13],
            "molecule_id": ["A1", "A2"],
            "key": ["TRUTH_A1", "TRUTH_A2"],
            "cluster": [102, 103],
            "fold": [0, 0],
            "remove_ik14s_tan85": [["TRUTH_A1", "LIB_DECOY_A1"], ["TRUTH_A2"]],
            "remove_ik14s_fold_disjoint": [["TRUTH_A1", "LIB_DECOY_A1"], ["TRUTH_A2", "LIB_DECOY_A2"]],
            "remove_db_ik14s_tan85": [["TRUTH_A1", "LIB_DECOY_A1", "DB_DECOY_A1"], ["TRUTH_A2"]],
            "remove_db_ik14s_fold_disjoint": [["TRUTH_A1", "LIB_DECOY_A1", "DB_DECOY_A1"], ["TRUTH_A2", "LIB_DECOY_A2"]],
        }
    )
    c3b_df.write_parquet(tmp_path / "c3b_timstof_f0_masks.parquet")
    c3a_df.write_parquet(tmp_path / "c3a_absent_np_f0_masks.parquet")

    tag = "online_c3_writer_v1"
    iss_dir = tmp_path / "issued"
    iss_dir.mkdir(parents=True, exist_ok=True)
    (iss_dir / tag).mkdir(parents=True, exist_ok=True)
    (iss_dir / tag / "summary.json").write_text("{}\n", encoding="utf-8")

    ranked_b = {
        "B1": mod.rank_c3_candidates(
            [
                {"key": "TRUTH_B1", "smiles": "CCO", "s1": 1.0, "cross": 0.0, "iso": 3.0, "iso_valid": True, "an": 0.5, "pms3": 0.0, "prior": 0.0, "route": "c3_writer"},
                {"key": "OTHER_B1", "smiles": "CCC", "s1": 0.5, "cross": 0.0, "iso": 1.0, "iso_valid": True, "an": 0.1, "pms3": 0.0, "prior": 0.0, "route": "pc1:add_methyl"},
            ]
        ),
        "B2": mod.rank_c3_candidates(
            [
                {"key": "OTHER_B2", "smiles": "CCCC", "s1": 2.0, "cross": 0.0, "iso": 3.0, "iso_valid": True, "an": 0.4, "pms3": 0.0, "prior": 0.0, "route": "pc1:add_methyl"},
                {"key": "TRUTH_B2", "smiles": "CCCO", "s1": 1.0, "cross": 0.0, "iso": 2.0, "iso_valid": True, "an": 0.2, "pms3": 0.0, "prior": 0.0, "route": "pms3:ester"},
            ]
        ),
    }
    ranked_a = {
        "A1": mod.rank_c3_candidates(
            [
                {"key": "TRUTH_A1", "smiles": "CCO", "s1": 1.5, "cross": 0.0, "iso": 2.5, "iso_valid": True, "an": 0.2, "pms3": 0.0, "prior": 0.0, "route": "c3_writer"},
            ]
        ),
        "A2": mod.rank_c3_candidates(
            [
                {"key": "OTHER_A2", "smiles": "CCC", "s1": 1.5, "cross": 0.0, "iso": 2.0, "iso_valid": True, "an": 0.1, "pms3": 0.0, "prior": 0.0, "route": "pc2:a+b"},
            ]
        ),
    }

    for sub, rmap, mids in (
        ("c3b_tan85", ranked_b, ["B1", "B2"]),
        ("c3b_tan65", ranked_b, ["B1", "B2"]),
        ("c3a_tan85", ranked_a, ["A1", "A2"]),
        ("c3a_fold_disjoint", ranked_a, ["A1", "A2"]),
    ):
        df_iss = mod.build_issued_dataframe(rmap, mids)
        assert df_iss.schema == {"molecule_id": pl.String, "rank": pl.Int64, "key": pl.String}
        mod.write_issued_if_clean(
            df_iss,
            iss_dir / f"{tag}__{sub}.parquet",
            {"total_leaks": 0},
            sub,
            meta={"subset": sub, "exclude_gnps_sub": sub.startswith("c3a_")},
        )

    monkeypatch.setattr(bench_f0, "C3_BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench_f0, "DB_STRUCTURES_PATH", tmp_path / "no_db.parquet")

    _, _, auto_c3 = sb._discover_bench_files([], [], [], auto_discover=True)
    assert sorted((n, s) for n, s, _ in auto_c3) == sorted((tag, s) for s in sb.C3_SUBSETS)

    cli_args = [[tag, sub, str(iss_dir / f"{tag}__{sub}.parquet")] for sub in sb.C3_SUBSETS]
    _, _, cli_c3 = sb._discover_bench_files([], [], cli_args, auto_discover=False)
    assert len(cli_c3) == 4

    benches = sb.evaluate_supplementary_benches({}, {}, auto_c3, c3_bench_dir=tmp_path, draws=0)
    by_sub = {r["subset"]: r for r in benches["c3_bench_f0"]}
    assert set(by_sub.keys()) == set(sb.C3_SUBSETS)

    assert by_sub["c3b_tan85"]["overall"]["rr"] == pytest.approx(0.75)
    assert by_sub["c3b_tan85"]["top1"] == pytest.approx(0.5)
    assert by_sub["c3b_tan85"]["top5"] == pytest.approx(1.0)
    assert by_sub["c3b_tan85"]["hit25"] == pytest.approx(1.0)
    assert by_sub["c3b_tan85"]["lib_mask_hits"] == 0
    assert by_sub["c3b_tan85"]["db_mask_hits"] == 0
    assert by_sub["c3b_tan85"]["flags"] == []

    assert by_sub["c3a_tan85"]["overall"]["rr"] == pytest.approx(0.5)
    assert by_sub["c3a_tan85"]["top1"] == pytest.approx(0.5)
    assert by_sub["c3a_tan85"]["hit25"] == pytest.approx(0.5)
    assert by_sub["c3a_tan85"]["flags"] == []

    summary_b = mod.summarize_subset_results(
        ["B1", "B2"],
        {"B1": "TRUTH_B1", "B2": "TRUTH_B2"},
        ranked_b,
        ranked_b,
        [0.2, 0.4],
        0.6,
        {"total_leaks": 0},
    )
    assert summary_b["rr"] == pytest.approx(by_sub["c3b_tan85"]["overall"]["rr"])
    assert summary_b["median_query_s"] == pytest.approx(0.3)
    assert summary_b["route_breakdown"]["writer_hits"]["top1"] == 1
    assert summary_b["route_breakdown"]["edit_hits"]["hit25"] == 1


def test_parse_args_defaults_and_overrides() -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    args = mod.parse_args(["--tag", "online_c3_v1"])
    assert args.tag == "online_c3_v1"
    assert args.writer_ckpt is None
    assert args.writer_draws == 256
    assert args.writer_temp == pytest.approx(0.9)
    assert args.writer_top_k == 64
    assert args.writer_cuda_graph is True
    assert args.gnps_sub_mode == "strict"
    assert args.stage_gpu is True
    assert args.limit is None
    assert args.subsets == "c3a_fold_disjoint,c3a_tan85,c3b_tan65,c3b_tan85"
    assert args.vocab_dir.name == "crossfit_20261212"
    assert args.cat_dir.name == "catalogue"
    assert args.out_dir is None

    args2 = mod.parse_args(
        [
            "--tag",
            "online_c3_writer_v1",
            "--writer-ckpt",
            "runs/crossfit/c3_writer_f0_s2_v1/best.pt",
            "--writer-draws",
            "128",
            "--writer-temp",
            "0.85",
            "--writer-top-k",
            "32",
            "--no-writer-cuda-graph",
            "--gnps-sub-mode",
            "none",
            "--no-stage-gpu",
            "--limit",
            "5",
            "--cat-dir",
            "data/tmp/crossfit_20261212/catalogue_v2",
            "--out-dir",
            "tmp/out",
            "--subsets",
            "c3b_tan85,c3a_tan85",
        ]
    )
    assert args2.tag == "online_c3_writer_v1"
    assert args2.writer_ckpt == Path("runs/crossfit/c3_writer_f0_s2_v1/best.pt")
    assert args2.writer_draws == 128
    assert args2.writer_temp == pytest.approx(0.85)
    assert args2.writer_top_k == 32
    assert args2.writer_cuda_graph is False
    assert args2.gnps_sub_mode == "none"
    assert args2.stage_gpu is False
    assert args2.limit == 5
    assert args2.cat_dir == Path("data/tmp/crossfit_20261212/catalogue_v2")
    assert args2.out_dir == Path("tmp/out")
    assert args2.subsets == "c3b_tan85,c3a_tan85"


def test_raw_top_ext_mass_alignment_and_bounds(tmp_path: Path) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    raw_p = tmp_path / "raw_top.parquet"
    pl.DataFrame(
        {
            "molecule_id": ["M1", "M2"],
            "row": [100, 101],
            "s1": [1.0, 1.2],
            "cross": [0.2, 0.1],
            "prior": [0.0, 0.0],
            "isophys_score": [1.5, 1.8],
        }
    ).write_parquet(raw_p)

    ext_df = pl.DataFrame({"ik14": ["EXTKEY00000001", "EXTKEY00000002"]})
    ext_smi = ["CCO", "CCCO"]
    good_cat = SimpleNamespace(n=100, x=2, ext=ext_df, ext_mass=np.array([250.0005, 300.0006], dtype=np.float64))
    qm_map = {"M1": 250.0, "M2": 300.0}
    pairs = mod._load_raw_top_candidates(raw_p, ["M1", "M2"], good_cat, None, ext_smi, tmp_path, qm_map=qm_map)
    assert pairs["M1"] == [("EXTKEY00000001", "CCO")]
    assert pairs["M2"] == [("EXTKEY00000002", "CCCO")]

    bad_cat = SimpleNamespace(n=100, x=2, ext=ext_df, ext_mass=np.array([410.0, 180.0], dtype=np.float64))
    with pytest.raises(ValueError, match="mismatch catalogue"):
        mod._load_raw_top_candidates(raw_p, ["M1", "M2"], bad_cat, None, ext_smi, tmp_path, qm_map=qm_map)

    oob_cat = SimpleNamespace(n=100, x=1, ext=ext_df.head(1), ext_mass=np.array([250.0], dtype=np.float64))
    with pytest.raises(ValueError, match="out of bounds"):
        mod._load_raw_top_candidates(raw_p, ["M1", "M2"], oob_cat, None, ["CCO"], tmp_path, qm_map=qm_map)


def test_expand_analog_keys_transitive_equivalence_classes() -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    own_map = {
        "IK_SIBLING_2": "CK_SHARED",
        "IK_SEED_1": "CK_SHARED",
        "IK_EXT_SIB": "EXT_CANON",
    }
    an_stub = SimpleNamespace(own_map=own_map)
    mk_aliases = {
        "CK_SHARED": {"EXT_CANON"},
        "EXT_CANON": {"CK_SHARED"},
    }
    own_groups = mod._build_own_groups(an_stub)
    expanded = mod._expand_analog_keys({"IK_SEED_1"}, mk_aliases, own_groups)
    assert expanded == {"IK_SEED_1", "CK_SHARED", "IK_SIBLING_2", "EXT_CANON", "IK_EXT_SIB"}


def test_fail_closed_pubchem_tag_write_ordering_and_limit_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    sb = _load_script("scoreboard", "scripts/crossfit/scoreboard.py")

    policy = mod.SeedMaskPolicy(
        tan_cap=0.65,
        removed_keys=set(),
        per_mol_removed_keys={"Q1": set()},
        truth_fp_skel={"Q1": (None, "")},
    )

    class _StubPC:
        def select_parents(self, *args, **kwargs):
            return [{"smiles": "CCO", "ik14": "LFQSCWFLJHTTHZ", "edit_name": "add_methyl"}]

    masked_pc = mod.MaskedPubChemFormulaIndex(_StubPC(), policy)
    with pytest.raises(ValueError, match="molecule tag"):
        masked_pc.select_parents(exclude_ik14s={"LFQSCWFLJHTTHZ"}, top_k=4)

    iss_df = mod.build_issued_dataframe({"Q1": [{"key": "LFQSCWFLJHTTHZ"}]}, ["Q1"])
    leaky_path = tmp_path / "issued" / "leaky__c3b_tan85.parquet"
    with pytest.raises(AssertionError, match="mask leak"):
        mod.write_issued_if_clean(iss_df, leaky_path, {"total_leaks": 1}, "c3b_tan85")
    assert not leaky_path.exists()

    smoke_iss_dir, smoke_tag_dir = mod.resolve_output_dirs(tmp_path, "smoke_tag", limit=5, out_dir=None)
    assert smoke_iss_dir == tmp_path / "issued" / "_smoke" / "smoke_tag"
    assert smoke_tag_dir == smoke_iss_dir
    smoke_path = smoke_iss_dir / "smoke_tag__c3b_tan85.parquet"
    mod.write_issued_if_clean(iss_df, smoke_path, {"total_leaks": 0}, "c3b_tan85")
    assert smoke_path.is_file()

    monkeypatch.setattr(bench_f0, "C3_BENCH_DIR", tmp_path)
    _, _, discovered = sb._discover_bench_files([], [], [], auto_discover=True)
    assert discovered == []

    full_iss_dir, full_tag_dir = mod.resolve_output_dirs(tmp_path, "full_tag", limit=None, out_dir=None)
    assert full_iss_dir == tmp_path / "issued"
    assert full_tag_dir == tmp_path / "issued" / "full_tag"

    custom_iss_dir, custom_tag_dir = mod.resolve_output_dirs(tmp_path, "custom_tag", limit=5, out_dir=tmp_path / "custom")
    assert custom_iss_dir == tmp_path / "custom"
    assert custom_tag_dir == tmp_path / "custom" / "custom_tag"


def test_gnps_sub_mode_none_writes_false_meta_and_flags_unmasked(tmp_path: Path) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")

    truth_k = "KEYTRUTH000001"
    decoy_k = "KEYDECOY000001"
    masks_df = pl.DataFrame(
        {
            "bag": [1],
            "molecule_id": ["Q1"],
            "key": [truth_k],
            "cluster": [1],
            "formula": ["C10H10O2"],
            "mass": [162.068],
            "remove_ik14s_tan85": [[decoy_k]],
            "remove_db_ik14s_tan85": [[]],
        }
    )
    masks_df.write_parquet(tmp_path / "c3a_absent_np_f0_masks.parquet")
    db_path = tmp_path / "db_structures.parquet"
    pl.DataFrame(
        {"ik14": [truth_k, decoy_k], "formula": ["C10H10O2", "C10H10O2"], "smiles": ["CCO", "CCCO"]}
    ).write_parquet(db_path)

    iss_df = mod.build_issued_dataframe({"Q1": [{"key": truth_k}]}, ["Q1"])
    spec = mod.SUBSET_SPECS["c3a_tan85"]

    meta_none = mod.build_issued_meta(spec, "none", {"total_leaks": 0})
    assert meta_none["exclude_gnps_sub"] is False
    assert meta_none["gnps_sub_mode"] == "none"
    p_none = tmp_path / "run_none__c3a_tan85.parquet"
    mod.write_issued_if_clean(iss_df, p_none, {"total_leaks": 0}, "c3a_tan85", meta=meta_none)
    judged_none = bench_f0.judge_c3_bench(p_none, "c3a_tan85", bench_dir=tmp_path, db_structures_path=db_path, draws=0)
    assert "C3_GNPS_SUB_UNMASKED" in judged_none["flags"]

    meta_strict = mod.build_issued_meta(spec, "strict", {"total_leaks": 0})
    assert meta_strict["exclude_gnps_sub"] is True
    assert meta_strict["gnps_sub_mode"] == "strict"
    p_strict = tmp_path / "run_strict__c3a_tan85.parquet"
    mod.write_issued_if_clean(iss_df, p_strict, {"total_leaks": 0}, "c3a_tan85", meta=meta_strict)
    judged_strict = bench_f0.judge_c3_bench(
        p_strict, "c3a_tan85", bench_dir=tmp_path, db_structures_path=db_path, draws=0
    )
    assert "C3_GNPS_SUB_UNMASKED" not in judged_strict["flags"]
    assert "C3_MASK_UNVERIFIED" not in judged_strict["flags"]


def test_build_analog_mk_aliases_reuses_inference_and_resolve_ik14_caches(tmp_path: Path, monkeypatch) -> None:
    mod = _load_script("eval_c3_online_bench_f0", "scripts/crossfit/eval_c3_online_bench_f0.py")
    enol = "CC(O)=CC(=O)C"
    enol_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    canon_mk = _mk(enol)
    an_idx = SimpleNamespace(
        by_pol={
            1: SimpleNamespace(
                keys=np.asarray([canon_mk], dtype=object),
                ik14s=np.asarray([enol_ik], dtype=object),
            )
        },
        own_map={},
        use_own_map=True,
        ref_smiles={canon_mk: enol},
    )
    aliases = mod._build_analog_mk_aliases(an_idx, workers=2)
    assert enol_ik in aliases[canon_mk]
    assert canon_mk in aliases[enol_ik]

    db_path = tmp_path / "db_struct_cache.parquet"
    pl.DataFrame({"ik14": [enol_ik, "BADIK000000001"], "smiles": [enol, "NOT_VALID_SMI"]}).write_parquet(db_path)
    bench_f0._IK14_MK_CACHE.clear()
    scan_calls = 0
    real_scan = bench_f0.pl.scan_parquet

    def _spy_scan(source, *args, **kwargs):
        nonlocal scan_calls
        if Path(source) == db_path:
            scan_calls += 1
        return real_scan(source, *args, **kwargs)

    monkeypatch.setattr(bench_f0.pl, "scan_parquet", _spy_scan)
    m1 = bench_f0._resolve_ik14_metric_keys({enol_ik, "BADIK000000001"}, db_path=db_path)
    m2 = bench_f0._resolve_ik14_metric_keys({enol_ik, "BADIK000000001"}, db_path=db_path)
    assert scan_calls == 1
    assert m1 == {enol_ik: {canon_mk}}
    assert m2 == m1
