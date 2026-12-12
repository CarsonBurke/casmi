"""Unit tests for the v33 JointForwardPairformerV33 Kaggle serving pipeline & staging closure."""

from __future__ import annotations

import inspect
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi.chem import metric_key
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.forward.serve_scorer import ServeScanRecord
from casmi.v32.input import CleanQueryBag, CleanScan
from casmi.v32.retrieval import CuratedCatalogue, pack_fp2048
from casmi.v33 import inference, serve_pipeline
from casmi.v33.bilateral_packer import TemplateSpectrum
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.joint_forward_pairformer import (
    JointBagSpec,
    JointForwardPairformerConfig,
    JointForwardPairformerV33,
)
from casmi.v33.serve_pipeline import (
    CANONICAL_ADDUCT_VOCAB,
    ServeMolCache,
    ServeSpectraPacker,
    build_cand_phys_extra_12_from_cands,
    build_ctx_feat_24_from_cands,
    rank_joint_predictions_top_k,
    resolve_serve_amp_dtype,
    run_v33_serving,
    score_joint_bags_v33,
)
from scripts.kaggle.run_v33_gate2_replay import (
    _REPLAY_GROUPS,
    _parity_by_group,
    _reference_exclusions,
    validate_submission_csv,
)
from scripts.kaggle.stage_v33_joint import FORBIDDEN_LEGACY_PACKAGES, bundle_name, collect_v33_import_closure
from scripts.v33.build_joint_bags_from_slates import (
    CompactSpectraAccumulator,
    build_cand_phys_extra_12,
    build_ctx_feat_24,
)
from scripts.v33.eval_joint_v33_panel import run_joint_inference


def _make_tiny_joint_model(seed: int = 123) -> JointForwardPairformerV33:
    torch.manual_seed(seed)
    fwd_cfg = PhysicsV5Config(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        dropout=0.0,
        n_adducts=len(CANONICAL_ADDUCT_VOCAB),
        d_pair=24,
        frag_layers=1,
        frag_heads=4,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        n_energies=2,
        no_ce_quadrature=True,
        items_mode="v10_64",
        use_local_fg=True,
        use_latent_ce=True,
        learned_stepped_weights=True,
        stepped_weight_mlp=True,
        checkpoint_energies=False,
        checkpoint_cascade=False,
    )
    pf_cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        max_obs_peaks=16,
        max_absent_peaks=8,
        frag_post_dim=16,
        cand_phys_dim=16,
        ctx_dim=24,
        sketch_dim=16,
        context_mode="dual_stream",
        use_absent_peaks=True,
        use_template_track=True,
        use_candidate_axis=True,
    )
    j_cfg = JointForwardPairformerConfig(
        k_total=64,
        k_grad=0,
        frag_post_dim=16,
        max_obs_peaks=16,
        max_absent_peaks=8,
        max_templates=2,
        max_tmpl_peaks=8,
        identical_numerics=True,
    )
    return JointForwardPairformerV33(ForwardPhysicsV5(fwd_cfg), pf_cfg, j_cfg).eval()


def test_ctx_feat_24_parity_and_rule5_hard_lock() -> None:
    rows = [
        {
            "is_c3": 0.0,
            "np_likeness": 1.25,
            "in_coconut": 1.0,
            "in_lotus": 0.0,
            "in_coconut_or_lotus": 1.0,
            "n_curated_dbs": 3.0,
            "in_pubchem": 1.0,
            "pc_lit": 12.0,
            "synonyms": 5.0,
            "n_cids": 2.0,
            "organism_count": 4.0,
            "patents": 7.0,
            "c1_sim_max": 0.82,
            "c1_frag_max": 0.77,
            "c1_n_matched": 9.0,
            "c1_log_lr": 4.5,
            "c1_lib_n": 3.0,
            "c1_isomer_density": 11.0,
            "in_isorefine": 0.0,
            "in_analog_delta_m": 0.0,
            "in_brics": 0.0,
            "in_move_regio": 0.0,
            "in_beam2step": 0.0,
            "in_guided": 0.0,
            "c3_seed_sim": 0.0,
            "is_alt_precursor_hyp": 0.0,
            "hyp_log_prior": 0.0,
        },
        {
            "is_c3": 1.0,
            "np_likeness": 4.2,  # MUST be hard-locked to 0.0 by Rule 5!
            "in_coconut": 1.0,  # MUST be masked to 0.0 on C3!
            "in_lotus": 1.0,
            "in_coconut_or_lotus": 1.0,
            "n_curated_dbs": 2.0,
            "in_pubchem": 1.0,
            "pc_lit": 10.0,
            "synonyms": 3.0,
            "n_cids": 1.0,
            "organism_count": 2.0,
            "patents": 1.0,
            "c1_sim_max": 0.0,
            "c1_frag_max": 0.0,
            "c1_n_matched": 0.0,
            "c1_log_lr": 0.0,
            "c1_lib_n": 0.0,
            "c1_isomer_density": 0.0,
            "in_isorefine": 1.0,
            "in_analog_delta_m": 1.0,
            "in_brics": 0.0,
            "in_move_regio": 1.0,
            "in_beam2step": 0.0,
            "in_guided": 1.0,
            "c3_seed_sim": 0.65,
            "is_alt_precursor_hyp": 1.0,
            "hyp_log_prior": -6.0,
        },
    ]
    ctx_serve = build_ctx_feat_24_from_cands(rows)
    ctx_eval = build_ctx_feat_24(pl.DataFrame(rows))
    assert ctx_serve.shape == (2, 24)
    np.testing.assert_allclose(ctx_serve, ctx_eval, atol=1e-6, rtol=1e-6)
    assert float(ctx_serve[1, 1]) == 0.0, "Rule-5 violation: C3 np_likeness must be strictly 0.0"
    assert np.all(ctx_serve[1, 2:12] == 0.0), "DB priors must be zeroed on C3 rows"
    assert float(ctx_serve[0, 16]) > 0.0 and float(ctx_serve[0, 17]) > 0.0
    assert float(ctx_serve[1, 23]) == pytest.approx(-6.0)


def test_cand_phys_extra_12_parity() -> None:
    smis = ["O=C(O)c1ccccc1O", "O=C(O)c1cc(O)c(O)c(O)c1"]
    fp_u64, _ = pack_fp2048(smis)
    fp_u8 = np.ascontiguousarray(fp_u64, dtype=np.uint64).view(np.uint8).reshape(2, 256)
    rng = np.random.default_rng(7)
    s2fp_prob = rng.uniform(0.05, 0.95, size=(2048,)).astype(np.float32)

    rows = [
        {"log_p_ppm": -1.2, "log_p_iso": -0.4, "s_ret": 4.2, "c1_log_lr": 2.1, "c1_sim_max": 0.71, "c1_frag_max": 0.65},
        {"log_p_ppm": -3.5, "log_p_iso": -0.9, "s_ret": 1.8, "c1_log_lr": 0.0, "c1_sim_max": 0.0, "c1_frag_max": 0.0},
    ]
    cpe_serve = build_cand_phys_extra_12_from_cands(rows, s2fp_prob=s2fp_prob, cand_fp_u8=fp_u8)
    cpe_eval = build_cand_phys_extra_12(pl.DataFrame(rows), s2fp_prob=s2fp_prob, cand_fp_u8=fp_u8)
    assert cpe_serve.shape == (2, 12)
    np.testing.assert_allclose(cpe_serve, cpe_eval, atol=1e-6, rtol=1e-6)
    assert np.any(np.abs(cpe_serve[:, 2:8]) > 1e-4)


def test_serve_spectra_packer_parity() -> None:
    recs = [
        ServeScanRecord(
            mz=np.array([65.039, 93.034, 121.028, 139.039], dtype=np.float64),
            intensity=np.array([0.2, 0.5, 1.0, 0.3], dtype=np.float32),
            precursor_mz=139.039,
            adduct="[M+H]+",
            ce=(20.0, 40.0),
            domain="timstof",
            base_peak_intensity=1000.0,
        ),
        ServeScanRecord(
            mz=np.array([79.018, 107.013, 137.024], dtype=np.float64),
            intensity=np.array([0.4, 0.9, 0.6], dtype=np.float32),
            precursor_mz=137.024,
            adduct="[M-H]-",
            ce=(30.0,),
            domain="orbitrap",
            base_peak_intensity=500.0,
        ),
    ]
    packer = ServeSpectraPacker(CANONICAL_ADDUCT_VOCAB, max_peaks=128, power=0.5)
    ps_serve, bag_sids, _, bag_inst = packer.pack_chunk([recs], max_scans_per_bag=4)

    acc = CompactSpectraAccumulator(CANONICAL_ADDUCT_VOCAB, max_peaks=128, power=0.5)
    acc_sids = [acc.add_scan(r) for r in recs]
    ps_eval = acc.build()

    assert bag_sids[0].tolist() == acc_sids
    assert bag_inst[0].tolist() == ps_eval.domain_id.tolist()
    np.testing.assert_allclose(ps_serve.mz, ps_eval.mz, atol=1e-12)
    np.testing.assert_allclose(ps_serve.w, ps_eval.w, atol=1e-7)
    np.testing.assert_array_equal(ps_serve.off, ps_eval.off)
    np.testing.assert_array_equal(ps_serve.adduct_id, ps_eval.adduct_id)
    np.testing.assert_array_equal(ps_serve.domain_id, ps_eval.domain_id)
    np.testing.assert_allclose(ps_serve.precursor_mz, ps_eval.precursor_mz, atol=1e-12)


def test_amp_policy_and_s9_guard() -> None:
    assert resolve_serve_amp_dtype("auto", torch.device("cpu")) is None
    assert resolve_serve_amp_dtype("fp16", torch.device("cpu")) is None
    with pytest.raises(ValueError):
        resolve_serve_amp_dtype("fp8", torch.device("cuda"))
    assert "including_emulation=False" in inspect.getsource(serve_pipeline)


def test_joint_serve_scorer_parity_vs_eval_panel(tmp_path: Path) -> None:
    model = _make_tiny_joint_model(seed=42)
    smis = [
        "O=C(O)c1ccccc1O",
        "O=C(O)c1ccc(O)cc1",
        "O=C(O)c1cccc(O)c1",
        "COc1ccccc1C(=O)O",
    ]
    mc_mgr = ServeMolCache(tmp_path / "molstore", workers=1)
    try:
        mc_mgr.ensure_smiles(smis)
        ms = mc_mgr.view()
        mc_rows = np.array([mc_mgr.smi_to_row[s] for s in smis], dtype=np.int64)

        recs = [
            ServeScanRecord(
                mz=np.array([65.039, 93.034, 121.028, 139.039], dtype=np.float64),
                intensity=np.array([0.2, 0.6, 1.0, 0.25], dtype=np.float32),
                precursor_mz=139.039,
                adduct="[M+H]+",
                ce=(20.0,),
                domain="timstof",
            )
        ]
        packer = ServeSpectraPacker(CANONICAL_ADDUCT_VOCAB, max_peaks=64)
        spectra, bag_sids, bag_rmz, bag_inst = packer.pack_chunk([recs], max_scans_per_bag=4)

        tmpls = [
            TemplateSpectrum(
                mz=np.array([65.039, 93.034, 121.028], dtype=np.float64),
                intensity=np.array([0.3, 0.7, 1.0], dtype=np.float32),
                precursor_mz=139.039,
                sim=0.88,
                dpmz=0.0,
                sketch=np.ones((3, 16), dtype=np.float32) * 0.1,
            )
        ]
        cpe = np.zeros((4, 12), dtype=np.float32)
        cpe[:, 8] = np.array([3.0, 2.5, 2.0, 1.0], dtype=np.float32)
        ctx = np.zeros((4, 24), dtype=np.float32)
        ctx[:, 4] = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        mks = [(metric_key(s) or f"MK{i:012d}")[:14] for i, s in enumerate(smis)]

        bag = JointBagSpec(
            cand_mc_rows=mc_rows,
            formula_ids=np.array([0, 0, 0, 1], dtype=np.int64),
            scan_ids=bag_sids[0],
            target=0,
            cand_ik14=tuple(mks),
            bag_formula="C7H6O3",
            owner_id="q_syn_0",
            cand_phys_extra=cpe,
            ctx_feat=ctx,
            is_gen=np.array([False, False, False, True], dtype=np.bool_),
            templates=tmpls,
            scan_raw_mz=bag_rmz[0],
            scan_instrument_ids=bag_inst[0],
        )
        meta = {
            "query_id": "q_syn_0",
            "metric_keys": mks,
            "smiles": smis,
            "formulas": ["C7H6O3", "C7H6O3", "C7H6O3", "C8H8O3"],
            "is_true": np.array([1, 0, 0, 0], dtype=np.int8),
            "is_c3": np.array([0, 0, 0, 1], dtype=np.int8),
            "c3_routes": {},
            "c1_sim_max": np.zeros(4, dtype=np.float32),
        }

        serve_outs, stats = score_joint_bags_v33(
            model, [bag], ms, spectra, batch_size=1, amp_dtype=None, strict_no_failsafe=True
        )
        eval_df = run_joint_inference(model, [bag], [meta], ms, spectra, batch_size=1, use_bf16=False)

        assert stats["n_failed"] == 0
        s_out = serve_outs[0]
        assert s_out is not None
        np.testing.assert_allclose(s_out["ll_total"], eval_df["ll_total"].to_numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(s_out["ll_phys"], eval_df["ll_phys"].to_numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(s_out["delta_ctx"], eval_df["delta_ctx"].to_numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(s_out["ll_fwd"], eval_df["ll_fwd"].to_numpy(), atol=1e-5, rtol=1e-5)

        cands = [{"smiles": s, "metric_key": m} for s, m in zip(smis, mks, strict=True)]
        top_serve = rank_joint_predictions_top_k(cands, s_out["ll_total"], s_out["ll_phys"], top_k=4)
        eval_ord = np.argsort(-eval_df["ll_total"].to_numpy())
        assert [(metric_key(s) or "")[:14] for s in top_serve[:4]] == [mks[i] for i in eval_ord.tolist()]

        # Also verify fragment-budgeted Mode-1 chunking (T4 16 GiB heavy-bag path) matches unchunked!
        orig_cfg = model.joint_cfg
        try:
            with pytest.raises(ValueError, match="Full-slate"):
                oversized = replace(bag, cand_mc_rows=np.zeros(orig_cfg.k_total + 1, dtype=np.int64))
                score_joint_bags_v33(model, [oversized], ms, spectra)
            model.joint_cfg = replace(orig_cfg, eval_max_frag_slots=20, eval_max_pairs=20)
            chunked_outs, ch_stats = score_joint_bags_v33(
                model, [bag], ms, spectra, batch_size=1, amp_dtype=None, strict_no_failsafe=True
            )
            assert ch_stats["n_failed"] == 0 and chunked_outs[0] is not None
            for k_f in ("ll_total", "ll_phys", "delta_ctx", "ll_fwd"):
                np.testing.assert_allclose(chunked_outs[0][k_f], s_out[k_f], atol=1e-5, rtol=1e-5)
        finally:
            model.joint_cfg = orig_cfg

        # Split inside a candidate's scans and across bags. A per-chunk
        # missing-peak selection would change both the axis and posteriors.
        spectra2, sids2, rmz2, inst2 = packer.pack_chunk(
            [recs + [replace(recs[0], ce=(35.0,))], recs], max_scans_per_bag=4,
        )
        pair = [
            replace(bag, scan_ids=sids2[i], scan_raw_mz=rmz2[i], scan_instrument_ids=inst2[i], target=-1)
            for i in range(2)
        ]
        with torch.no_grad():
            model.joint_cfg = replace(orig_cfg, absent_min_p_pred=0.0)
            ref = model(pair, ms, spectra2, return_debug=True)
            assert ref["peak_is_absent"].any()
            model.joint_cfg = replace(model.joint_cfg, eval_max_pairs=1)
            actual = model(pair, ms, spectra2, return_debug=True)
            for key in ("peak_is_absent", "p_pred", "frag_post", "attrib", "ll_total", "ll_fwd"):
                torch.testing.assert_close(actual[key], ref[key], atol=1e-5, rtol=1e-5)
    finally:
        mc_mgr.close()


def test_run_v33_serving_e2e_synthetic_submission_schema(tmp_path: Path) -> None:
    model = _make_tiny_joint_model(seed=99)
    # Build a tiny CuratedCatalogue with 3 candidates at mass ~138.0317 Da (C7H6O3)
    miss_rows = [
        {
            "smiles": "O=C(O)c1ccccc1O",
            "metric_key": (metric_key("O=C(O)c1ccccc1O") or "")[:14],
            "ik14": (metric_key("O=C(O)c1ccccc1O") or "")[:14],
            "formula": "C7H6O3",
            "exact_mass": 138.031694,
            "in_coconut_or_lotus": 1.0,
            "in_coconut": 1.0,
            "in_lotus": 0.0,
            "n_curated_dbs": 2.0,
            "pc_lit": 5.0,
            "synonyms": 3.0,
            "n_cids": 1.0,
            "is_c3": 0.0,
        },
        {
            "smiles": "O=C(O)c1ccc(O)cc1",
            "metric_key": (metric_key("O=C(O)c1ccc(O)cc1") or "")[:14],
            "ik14": (metric_key("O=C(O)c1ccc(O)cc1") or "")[:14],
            "formula": "C7H6O3",
            "exact_mass": 138.031694,
            "in_coconut_or_lotus": 1.0,
            "in_coconut": 0.0,
            "in_lotus": 1.0,
            "n_curated_dbs": 1.0,
            "pc_lit": 2.0,
            "synonyms": 1.0,
            "n_cids": 1.0,
            "is_c3": 0.0,
        },
        {
            "smiles": "O=C(O)c1cccc(O)c1",
            "metric_key": (metric_key("O=C(O)c1cccc(O)c1") or "")[:14],
            "ik14": (metric_key("O=C(O)c1cccc(O)c1") or "")[:14],
            "formula": "C7H6O3",
            "exact_mass": 138.031694,
            "in_coconut_or_lotus": 0.0,
            "in_coconut": 0.0,
            "in_lotus": 0.0,
            "n_curated_dbs": 0.0,
            "pc_lit": 0.0,
            "synonyms": 0.0,
            "n_cids": 0.0,
            "is_c3": 0.0,
        },
    ]
    curated = CuratedCatalogue(
        prior_by_mk={},
        prior_by_ik14={},
        missing_masses=np.array([138.031694, 138.031694, 138.031694], dtype=np.float64),
        missing_rows=miss_rows,
    )
    scan = CleanScan(
        raw_mzs=np.array([65.039, 93.034, 121.028, 139.039], dtype=np.float64),
        raw_ints=np.array([0.2, 0.5, 1.0, 0.3], dtype=np.float64),
        clean_mzs=np.array([65.039, 93.034, 121.028], dtype=np.float64),
        clean_ints=np.array([0.2, 0.5, 1.0], dtype=np.float64),
        precursor_mz=139.039,
        adduct="[M+H]+",
        ce_ev=(20.0,),
        instrument="timstof",
    )
    bags = [
        CleanQueryBag(
            molecule_id="m_test_001",
            scans=(scan,),
            precursor_mz=139.039,
            neutral_mass=138.0317,
            adduct="[M+H]+",
            instrument="timstof",
            neutral_mass_clusters=(138.0317,),
        )
    ]
    out_csv = tmp_path / "submission.csv"
    rep = run_v33_serving(
        bags=bags,
        joint_model=model,
        curated=curated,
        output_csv=out_csv,
        mol_store_dir=tmp_path / "molstore",
        pin_ppm_cal=True,
        use_c3_analog_delta_m=False,
        enable_move_regioisomers=False,
        enable_beam2step=False,
        enable_guided=False,
        workers=1,
        device="cpu",
        amp_dtype=None,
        strict_no_failsafe=True,
    )
    assert rep["n_queries"] == 1
    assert rep["n_fallbacks"] == 0
    assert rep["n_cands_total"] == 3
    assert "joint_score_wall_s" in rep["timings_s"]
    val = validate_submission_csv(out_csv, expected_n_bags=1)
    assert val["passed"] is True, f"Submission validation failed: {val}"


@pytest.mark.slow(reason="Full AST parse across ~100 casmi modules (~2.0s CPU)")
def test_stage_v33_ast_closure_clean() -> None:
    files = collect_v33_import_closure(_WT_ROOT)
    rels = {bundle_name(f, _WT_ROOT / "src") for f in files}  # as the release zip names them
    assert "casmi/v33/serve_pipeline.py" in rels
    assert "casmi/v33/pass1.py" in rels
    assert "casmi/v33/pass1_io.py" in rels
    assert "casmi/v33/instance_packing.py" in rels
    assert "casmi/v33/joint_forward_pairformer.py" in rels
    assert "casmi/v33/bilateral_pairformer.py" in rels
    assert "casmi/v33/forward_scoring.py" in rels
    assert "casmi/retrieval/reflib_v2.py" in rels
    assert "casmi/structure/featurise.py" in rels
    for bad in FORBIDDEN_LEGACY_PACKAGES:
        assert not any(bad in r for r in rels), f"Forbidden legacy package {bad!r} leaked into v33 closure"


def test_parity_requires_complete_strata_and_each_must_pass():
    chosen = [(f"{name}-{i}", name) for name in _REPLAY_GROUPS for i in range(10)]
    good = [1.0] * 30
    assert _parity_by_group(chosen, good, good)[1]
    overlap = good.copy()
    overlap[0] = 0.80
    assert np.mean(overlap) > 0.99
    summary, passed = _parity_by_group(chosen, overlap, good)
    assert summary[_REPLAY_GROUPS[0]]["mean_top25_overlap"] == 0.98
    assert not passed
    with pytest.raises(ValueError, match="distinct"):
        _parity_by_group(chosen[:-1], good[:-1], good[:-1])
    with pytest.raises(ValueError, match="distinct"):
        _parity_by_group([*chosen[:-1], chosen[0]], good, good)


def test_replay_precomputes_reference_rows_without_forwarding_truth(tmp_path, monkeypatch):
    from types import SimpleNamespace

    queries = tmp_path / "data/splits/queries.parquet"
    queries.parent.mkdir(parents=True)
    pl.DataFrame({"mol_id": [1, 2], "spectra": [[100], [200]]}).write_parquet(queries)
    chosen = [("w1:1", "a"), ("w1:2", "a")]
    meta = {
        "uid_is_c3_query": {"w1:1": False, "w1:2": False},
        "uid_is_c1": {"w1:1": True, "w1:2": False},
        "truth_key_by_uid": {"w1:1": "A", "w1:2": "B"},
        "truth_ik14_by_uid": {"w1:1": "A", "w1:2": "C"},
    }
    seen = []

    def eval_exclusions(scans, key, *, own_rows, withhold_structure):
        seen.append((key, own_rows, withhold_structure))
        return np.array([len(seen)])

    monkeypatch.setattr("casmi.retrieval.reflib_v2.Reflib", lambda p: SimpleNamespace(eval_exclusions=eval_exclusions))
    bags = [SimpleNamespace(molecule_id=u, scans=[]) for u, _ in chosen]
    monkeypatch.setattr("casmi.v32.input.load_test_bags", lambda p: bags)
    args = (tmp_path, tmp_path, tmp_path, meta, chosen)
    assert _reference_exclusions(*args) == {"w1:1": [1], "w1:2": [2]}
    assert seen == [(["A"], [100], False), (["B", "C"], [200], True)]
    bags.pop()
    with pytest.raises(ValueError, match="dropped"):
        _reference_exclusions(*args)
    meta["uid_is_c3_query"]["w1:2"] = True
    with pytest.raises(ValueError, match="insufficient"):
        _reference_exclusions(*args)


def test_rank_requires_scores_for_every_candidate():
    with pytest.raises(ValueError, match="counts differ"):
        rank_joint_predictions_top_k([{}], np.zeros(0), np.zeros(1))


def test_scoring_only_retries_oom_and_fails_closed_on_nonfinite(monkeypatch):
    from types import SimpleNamespace

    model = _make_tiny_joint_model(seed=2)
    bags = [SimpleNamespace(cand_mc_rows=np.array([i])) for i in (1, 2)]
    calls = []

    def forward(batch, *_args, **_kwargs):
        calls.append(len(batch))
        if len(batch) > 1:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        score = torch.tensor([[float(batch[0].cand_mc_rows[0])]])
        return dict.fromkeys(("ll_total", "ll_phys", "delta_ctx", "ll_fwd"), score)

    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(inference, "_clear_cuda_cache_safe", lambda: None)
    res, stats = score_joint_bags_v33(model, bags, None, None, batch_size=2, strict_no_failsafe=True)
    assert calls == [2, 1, 1]
    assert stats["n_oom_bisections"] == 1 and stats["n_fp32_fallbacks"] == 0
    assert [row["ll_total"][0] for row in res] == [1, 2]
    bags[0].cand_mc_rows = np.array([np.nan])
    with pytest.raises(FloatingPointError):
        score_joint_bags_v33(model, bags, None, None, amp_dtype=torch.float16)
    assert calls == [2, 1, 1, 1]


def test_masked_replay_refuses_unmasked_calibration_and_analog_source(tmp_path):
    model = _make_tiny_joint_model(seed=12)
    kwargs = dict(
        joint_model=model, output_csv=tmp_path / "submission.csv", curated=None, retriever=None,
        reflib=object(), reflib_exclude_fn=lambda *_args: [], device="cpu",
    )
    with pytest.raises(ValueError, match="pinned ppm"):
        run_v33_serving(bags=[], **kwargs, pin_ppm_cal=False)
    with pytest.raises(ValueError, match="analog store"):
        run_v33_serving(bags=[], **kwargs, pin_ppm_cal=True, analog_store=object())
