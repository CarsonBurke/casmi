"""CPU parity & zero-redundancy tests for batched/shared-backbone IsoFormer evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from test_e2s_kpack import packed, setup  # noqa: F401

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.model import ForwardConfig
from casmi.isoformer import eval as iso_eval
from casmi.isoformer.checkpoints import ROW_CONTEXT_FORMAT
from casmi.isoformer.eval import _transfer_scores, score_bags, score_suite, score_table
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryEvidence
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.model import OmniConfig, OmniModel
from casmi.omni.train import _omni_record
from casmi.receipt import file_digest


def _build_tiny_eval_fixture(tmp_path: Path, packed):  # noqa: F811
    store, ss = packed
    spectra = PackedSpectra.build(ss, max_peaks=32)
    table_dir = tmp_path / "table"
    table_dir.mkdir()
    (table_dir / "build.json").write_text(json.dumps({"fixture": True}) + "\n")
    raw_peaks = np.diff(spectra.off).astype(np.int32)

    adducts = tuple(ss.adducts.names)
    fwd = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(adducts), noise_gate="peak")
    omni_cfg = OmniConfig(
        fwd, emission="kinetics", adducts=adducts, query=True, readout=True, matching="donor", prior="none",
        query_dim=32, query_layers=1, query_heads=2, d_row=16, d_q=16, readout_dim=32, readout_heads=4,
    )
    omni = OmniModel(omni_cfg).eval()
    base = tmp_path / "base.pt"
    torch.save({
        "config": {"ladder": ""},
        "model_config": asdict(omni_cfg.model),
        "omni": _omni_record(omni_cfg),
        "model": omni.state_dict(),
        "weights": "ema",
        "step": 0,
    }, base)

    mcfg = IsoFormerConfig(
        d_model=32, n_heads=4, cross_heads=4, d_mol=32, d_row=16, n_adducts=len(adducts),
        q_layers=1, ax_layers=1, ctx_k=2, comparative=True, p_max=12, s_max=2,
        anchor_bb_log_rho=True, use_subformula_ann=True, frag_atom_bind=False, row_context=True,
        use_absent_head=True, use_cand_ev=False, cand_struct_bias=True,
        library_analog=True, library_separate_alignments=True, library_donor_readout=True,
        intensity_physics=True, conserved_peak_mass=True, use_omni_readout=True,
    )
    iso = IsoFormer(mcfg).eval()
    with torch.no_grad():
        iso.readout_head[-1].weight.fill_(0.02)
        iso.library_donor.analog_out.weight[0].fill_(0.4)
        iso.library_donor.exact_out.weight[1].fill_(0.4)

    ckpt = tmp_path / "iso.pt"
    torch.save({
        "model_config": asdict(mcfg),
        "model": iso.state_dict(),
        "backbone_ckpt": str(base),
        "backbone_sha256": file_digest(base)["sha256"],
        "row_context_format": ROW_CONTEXT_FORMAT,
    }, ckpt)

    # Two distinct bags with 2 candidates each, matching packed rows 0 and 1 and spectra 0 and 1.
    bags_dir = tmp_path / "bags"
    bags_dir.mkdir()
    pl.DataFrame({
        "bag_id": [10, 20],
        "qid": [100, 200],
        "spectra": [[0, 1], [1]],
    }).write_parquet(bags_dir / "bags.parquet")
    pl.DataFrame({
        "bag_id": [10, 10, 20, 20],
        "qid": [100, 100, 200, 200],
        "ik14": ["AAA", "BBB", "BBB", "AAA"],
        "formula": ["C8H10", "C8H10", "C8H10", "C8H10"],
        "row": [0, 1, 1, 0],
        "ok": [True, True, True, True],
        "rank": [1, 2, 1, 2],
    }).write_parquet(bags_dir / "lists_s3.parquet")

    table_df = pl.DataFrame({
        "qid": [100, 100, 200, 200],
        "ik14": ["AAA", "BBB", "BBB", "AAA"],
        "formula": ["C8H10", "C8H10", "C8H10", "C8H10"],
        "row": [0, 1, 1, 0],
        "ok": [True, True, True, True],
    })
    queries_df = pl.DataFrame({"qid": [100, 200], "spectra": [[0, 1], [1]]})

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "manifest.json").write_text(json.dumps({"fixture_lib": True}) + "\n")

    return ckpt, bags_dir, table_dir, lib_dir, (table_df, None, queries_df, store, spectra, raw_peaks, None)


def test_transfer_scores_matches_separate_transfers():
    res_no_abs = SimpleNamespace(
        score=torch.randn(2, 4),
        ll_weighted=torch.randn(2, 4),
        r_iso=torch.randn(2, 4),
        w_ll=torch.randn(2),
        z_absent=None,
    )
    s, ll, r, w, za = _transfer_scores(res_no_abs, 4)
    np.testing.assert_array_equal(s, res_no_abs.score.reshape(-1).numpy())
    np.testing.assert_array_equal(ll, res_no_abs.ll_weighted.reshape(-1).numpy())
    np.testing.assert_array_equal(r, res_no_abs.r_iso.reshape(-1).numpy())
    np.testing.assert_array_equal(w, res_no_abs.w_ll.repeat_interleave(4).numpy())
    assert za is None

    res_abs = SimpleNamespace(**{**res_no_abs.__dict__, "z_absent": torch.randn(2)})
    s2, ll2, r2, w2, za2 = _transfer_scores(res_abs, 4)
    np.testing.assert_array_equal(s2, s)
    np.testing.assert_array_equal(ll2, ll)
    np.testing.assert_array_equal(r2, r)
    np.testing.assert_array_equal(w2, w)
    np.testing.assert_array_equal(za2, res_abs.z_absent.numpy())


def test_score_bags_also_norag_max_units_and_suite_parity(tmp_path, monkeypatch, packed):  # noqa: F811
    ckpt, bags_dir, table_dir, lib_dir, loaded_table = _build_tiny_eval_fixture(tmp_path, packed)
    monkeypatch.setattr(iso_eval.oeval, "load_table", lambda *_a, **_kw: loaded_table)
    from casmi.isoformer import library_data

    monkeypatch.setattr(library_data.LibrarySidecar, "open", classmethod(lambda cls, *_a, **_kw: SimpleNamespace()))

    def fake_project(_sidecar, _rs, _bi, _uq_bag_id, _slot_spec, pre):
        bsz, peaks = pre.bag_valid.shape
        cands = _rs.cands
        pair = torch.ones((bsz, cands, 1, PAIR_FEATURES))
        same_key = torch.zeros((bsz, cands, 1), dtype=torch.bool)
        same_key[:, 0, 0] = True
        return LibraryEvidence(
            torch.ones((bsz, peaks, 1, PEAK_FEATURES)),
            pre.bag_valid[..., None],
            pre.bag_valid[..., None],
            torch.ones((bsz, 1, DONOR_FEATURES)),
            pair,
            same_key,
            torch.ones((bsz, 1), dtype=torch.bool),
        )

    monkeypatch.setattr(library_data, "project_library", fake_project)

    # 1. Standalone RAG + standalone no-RAG (max_units=1)
    out_rag_1 = tmp_path / "rag_u1.parquet"
    out_nr_1 = tmp_path / "nr_u1.parquet"
    score_bags(ckpt, bags_dir, {"default": table_dir}, out_rag_1, cands=4, ctx_k=2, max_units=1, hits=4,
               library_map={"default": lib_dir})
    score_bags(ckpt, bags_dir, {"default": table_dir}, out_nr_1, cands=4, ctx_k=2, max_units=1, hits=4)

    # 2. Shared-backbone --also-norag-out with max_units=2: must call extract_backbone ONCE per batch & match standalone
    bb_calls = 0
    real_extract = iso_eval.extract_backbone

    def counted_extract(*args, **kwargs):
        nonlocal bb_calls
        bb_calls += 1
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(iso_eval, "extract_backbone", counted_extract)
    out_rag_2 = tmp_path / "rag_u2.parquet"
    out_nr_2 = tmp_path / "nr_u2.parquet"
    score_bags(ckpt, bags_dir, {"default": table_dir}, out_rag_2, cands=4, ctx_k=2, max_units=2, hits=4,
               library_map={"default": lib_dir}, also_norag_out=out_nr_2)
    assert bb_calls == 1, f"expected 1 batched extract_backbone call for 2 bags at max_units=2, got {bb_calls}"

    df_r1, df_r2 = pl.read_parquet(out_rag_1), pl.read_parquet(out_rag_2)
    df_n1, df_n2 = pl.read_parquet(out_nr_1), pl.read_parquet(out_nr_2)
    # Confirm RAG actually changed scores vs no-RAG so the parity check is non-vacuous.
    assert not np.allclose(df_r1["score"].to_numpy(), df_n1["score"].to_numpy())
    for col in ("score", "ll_weighted", "r_iso", "w_ll", "z_absent", "p_absent"):
        np.testing.assert_allclose(df_r2[col].to_numpy(), df_r1[col].to_numpy(), rtol=0, atol=1e-5)
        np.testing.assert_allclose(df_n2[col].to_numpy(), df_n1[col].to_numpy(), rtol=0, atol=1e-5)

    rec_n1 = json.loads(out_nr_1.with_suffix(".receipt.json").read_text())
    rec_n2 = json.loads(out_nr_2.with_suffix(".receipt.json").read_text())
    assert rec_n2["config"] == rec_n1["config"]
    assert rec_n2["inputs"].keys() == rec_n1["inputs"].keys()
    assert rec_n2["config"]["library_ablated"] is True

    # 3. score_suite loads bundle once across bags (+norag) and table jobs and matches standalone score_table
    out_tab_ref = tmp_path / "tab_ref.parquet"
    score_table(ckpt, table_dir, out_tab_ref, mode="full", max_units=1, hits=4)

    load_calls = 0
    real_load = iso_eval._load_compiled_scoring_bundle

    def counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(iso_eval, "_load_compiled_scoring_bundle", counted_load)
    suite_rag = tmp_path / "suite_rag.parquet"
    suite_nr = tmp_path / "suite_nr.parquet"
    suite_tab = tmp_path / "suite_tab.parquet"
    score_suite(ckpt, [
        {"kind": "bags", "bags_dir": str(bags_dir), "table": str(table_dir), "out": str(suite_rag),
         "also_norag_out": str(suite_nr), "library_map": {"default": str(lib_dir)},
         "cands": 4, "ctx_k": 2, "max_units": 2, "hits": 4},
        {"kind": "table", "table": str(table_dir), "out": str(suite_tab),
         "mode": "full", "max_units": 2, "hits": 4},
    ])
    assert load_calls == 1
    np.testing.assert_allclose(pl.read_parquet(suite_rag)["score"].to_numpy(), df_r1["score"].to_numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(pl.read_parquet(suite_nr)["score"].to_numpy(), df_n1["score"].to_numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        pl.read_parquet(suite_tab)["score"].to_numpy(),
        pl.read_parquet(out_tab_ref)["score"].to_numpy(),
        rtol=0, atol=1e-5,
    )
