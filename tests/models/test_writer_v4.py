from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.core.chem import formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.writer.data import (
    EMPTY_STRUCT_NBR,
    STRUCT_NBR_SLOTS,
    BatchShape,
    Bucket,
    FoldGuard,
    _compute_struct_nbrs_blocked,
    assert_struct_nbrs_fold_disjoint,
    make_buckets,
    murcko_scaffold_hash,
    pack_fp16384_smiles,
)
from casmi.models.writer.decode import (
    PORTFOLIO_PRESETS,
    WriterCandidateProvider,
    build_context_rows,
    build_evidence_rows,
    make_analog_seed,
    resolve_portfolio_preset,
)
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.train import _fill_db_seed_fp_feats
from casmi.models.writer.vocab import Vocab


def _tiny_cfg(**kw) -> WriterConfig:
    base = dict(
        vocab=len(Vocab.default()),
        pad=Vocab.default().pad,
        adducts=4,
        d=64,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        max_len=48,
        spectra=2,
        peaks=16,
        alts=2,
        d_alt=16,
        mass_bands=8,
        context=4,
        context_layers=1,
        context_v2=True,
        fp_cond=True,
        fp_bits=2048,
        fp_tokens=4,
        fp_mask_invalid=True,
    )
    base.update(kw)
    return WriterConfig(**base)


def test_alone_context_parity_and_gradients() -> None:
    torch.manual_seed(0)
    vocab = Vocab.default()
    cfg = _tiny_cfg()
    model = AnalogWriter(cfg, vocab)
    model.eval()

    b = Bucket(32, queries=2, alone=2, synth=0, alone_ctx=True)
    sh = BatchShape(b, cfg)
    buf, v = sh.empty(vocab.pad)
    smis = ["CCO", "CCCO", "c1ccccc1O", "Cc1ccccc1O"]
    for i, smi in enumerate(smis):
        ids = vocab.encode(smi)
        assert ids is not None
        v["tokens"][i, : len(ids)] = ids
        v["formula"][i] = formula_vector(parse_formula("C6H6O" if i >= 2 else "C3H8O"))
    for i in range(2):
        v["s_adduct"][i, 0] = 0
        v["s_pmz"][i, 0] = 61.06
        v["p_slot"][i, 0] = 0
        v["p_mz"][i, 0] = 43.05
        v["p_w"][i, 0] = 1.0
    for j, seed_smi in enumerate(["c1ccccc1", "Cc1ccccc1"]):
        ids = vocab.encode(seed_smi)
        assert ids is not None
        v["alone_c_tok"][j, 0, : len(ids)] = ids
        v["alone_c_formula"][j, 0] = formula_vector(parse_formula("C6H6"))
        v["alone_c_feat"][j, 0] = np.array([0.6, 0.7, 0.5, 0.9, 0.0, 1.0], dtype=np.float32)

    tv = sh.views(torch.from_numpy(buf))
    fq = tv["formula"][2:]
    z_peaks = torch.zeros((2, cfg.peaks, cfg.d), dtype=torch.float32)
    z_pa = torch.zeros((2, cfg.peaks, cfg.context, 4), dtype=torch.float32)
    z_pw = torch.zeros((2, cfg.peaks), dtype=torch.float32)
    m_none, mk_none = model.encode_context(
        fq, None, tv["alone_c_tok"], tv["alone_c_formula"], tv["alone_c_feat"], None, p_w=None
    )
    m_zero, mk_zero = model.encode_context(
        fq, z_peaks, tv["alone_c_tok"], tv["alone_c_formula"], tv["alone_c_feat"], z_pa, p_w=z_pw
    )
    assert torch.equal(mk_none, mk_zero)
    assert torch.allclose(m_none, m_zero, atol=1e-5, rtol=1e-5)

    model.train()
    assert model.ctx_attn is not None
    with torch.no_grad():
        for attn in model.ctx_attn:
            attn.out.weight.fill_(0.05)
    ev = {k: tv[k] for k in tv if k not in ("tokens", "formula", "fp_bits", "c_fp256", "alone_c_fp256")}
    ev["fp_probs"] = torch.rand((4, cfg.fp_bits))
    ev["fp_valid"] = torch.ones((4,), dtype=torch.bool)
    logits = model(tv["tokens"][:, :-1], tv["formula"], ev)
    assert logits.shape == (4, 31, cfg.vocab)
    loss = logits[2:].pow(2).mean()
    loss.backward()
    assert model.ctx_kind is not None and model.ctx_kind.weight.grad is not None
    assert float(model.ctx_kind.weight.grad[1].abs().sum().item()) > 0.0


def test_db_seed_fp_feats_parity_train_vs_decode() -> None:
    vocab = Vocab.default()
    cfg = _tiny_cfg()
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    s_smi = "Cc1ccccc1O"
    fp_u8 = pack_fp16384_smiles(s_smi)[:256]
    rng = np.random.default_rng(7)
    q_fp = rng.uniform(0.0, 1.0, size=(1, 2048)).astype(np.float32)

    c_feat_in = torch.zeros((1, 4, 6), dtype=torch.float32)
    c_feat_in[0, 0, 3] = 1.0
    c_feat_in[0, 0, 5] = 1.0
    c_fp256 = torch.zeros((1, 4, 256), dtype=torch.uint8)
    c_fp256[0, 0] = torch.from_numpy(fp_u8)
    out_t = _fill_db_seed_fp_feats(c_feat_in, c_fp256, torch.from_numpy(q_fp), torch.tensor([True]))

    fv = formula_vector(parse_formula("C7H8O"))[None, :]
    ev = build_evidence_rows([[{"adduct": "[M+H]+", "precursor_mz": 109.06, "mz": [65.0], "intensity": [1.0]}]], fv, adducts, cfg)
    seed = make_analog_seed(s_smi, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), sim=0.0, kind=1.0)
    assert seed is not None
    ctx_np = build_context_rows(
        ev,
        fv,
        cfg,
        vocab,
        np.zeros(len(adducts), dtype=np.int64),
        db_seeds=[[seed]],
        slice_kind="db_all4",
        query_fp_m2=q_fp,
    )
    np.testing.assert_allclose(out_t[0, 0].numpy(), ctx_np["c_feat"][0, 0], atol=1e-5, rtol=1e-5)

    out_off = _fill_db_seed_fp_feats(c_feat_in, c_fp256, torch.from_numpy(q_fp), torch.tensor([False]))
    np.testing.assert_allclose(out_off[0, 0, :3].numpy(), 0.0, atol=1e-6)


def test_struct_nbrs_blocked_and_fold_disjoint_guard() -> None:
    smis = [
        "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12",
        "COc1ccc(-c2cc(=O)c3c(O)c(O)cc(O)c3o2)cc1",
        "O=C1CC(c2ccccc2)Oc2cc(O)cc(O)c21",
        "O=c1ccc2ccc(O)cc2o1",
        "COc1ccc2ccc(=O)oc2c1",
    ]
    m2 = np.stack([pack_fp16384_smiles(s)[:256] for s in smis], axis=0)
    masses = np.array([270.05, 286.05, 300.06, 256.07, 162.03, 176.05], dtype=np.float64)
    refs = np.arange(len(smis), dtype=np.int32)
    k64 = np.arange(1, len(smis) + 1, dtype=np.int64)
    scafs = np.array([murcko_scaffold_hash(s, min_rings=2) for s in smis], dtype=np.uint64).view(np.int64)

    out_ref, out_tan = _compute_struct_nbrs_blocked(
        m2, masses, refs, k64, scafs, m2, masses, refs, k64, scafs, device="cpu"
    )
    assert out_ref.shape == (len(smis), STRUCT_NBR_SLOTS)
    for i in range(len(smis)):
        assert i not in out_ref[i].tolist()
    assert out_ref[0, 0] in (1, 2)
    assert float(out_tan[0, 0]) >= 0.40

    guard = FoldGuard(
        held=(0,),
        fit_mask=np.array([True, True, True, True, True, False]),
        held_mask=np.array([False, False, False, False, False, True]),
        buf_mask=np.zeros(6, dtype=bool),
        held_clusters=frozenset(),
    )
    clean_ref = np.full((6, STRUCT_NBR_SLOTS), EMPTY_STRUCT_NBR, dtype=np.int32)
    clean_ref[0, 0] = 1
    assert_struct_nbrs_fold_disjoint(clean_ref, np.zeros((0, STRUCT_NBR_SLOTS), dtype=np.int32), guard)
    leaky_ref = clean_ref.copy()
    leaky_ref[0, 1] = 5
    try:
        assert_struct_nbrs_fold_disjoint(leaky_ref, np.zeros((0, STRUCT_NBR_SLOTS), dtype=np.int32), guard)
        raise AssertionError("expected fold leakage assertion")
    except AssertionError:
        pass


def test_v4_presets_and_mix_slice() -> None:
    assert "v4_full" in PORTFOLIO_PRESETS
    assert "db_fp" in PORTFOLIO_PRESETS
    assert "refine_db" in PORTFOLIO_PRESETS
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=True, has_fp=True) == "v4_full"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=False, has_db=True, trained_db=True, has_fp=True) == "db_fp"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=True, has_fp=False) == "v2"
    assert resolve_portfolio_preset("auto", context_slots=4, has_lib=True, has_db=True, trained_db=False, has_fp=True) == "fp_balanced"

    vocab = Vocab.default()
    cfg = _tiny_cfg()
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    fv = formula_vector(parse_formula("C7H8O"))[None, :]
    ev = build_evidence_rows([[{"adduct": "[M+H]+", "precursor_mz": 109.06, "mz": [65.0], "intensity": [1.0]}]], fv, adducts, cfg)
    s_lib = make_analog_seed("c1ccccc1O", np.array([65.0], dtype=np.float32), np.array([1.0], dtype=np.float32), sim=0.8, kind=0.0)
    s_db = make_analog_seed("Cc1ccccc1O", np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), sim=0.0, kind=1.0)
    assert s_lib is not None and s_db is not None
    ctx = build_context_rows(
        ev,
        fv,
        cfg,
        vocab,
        np.zeros(len(adducts), dtype=np.int64),
        spectral_analogs=[[s_lib]],
        db_seeds=[[s_db]],
        slice_kind="mix",
    )
    assert float(ctx["c_feat"][0, 0, 5]) == 0.0
    assert float(ctx["c_feat"][0, 1, 5]) == 1.0
    bks = make_buckets((Bucket(56, 16, 4),), alone_weight=0.25, alone_ctx=True)
    assert bks[0].alone_ctx is True
    assert "alone_c_tok" in bks[0].fields(cfg)
    assert "c_fp256" in bks[0].fields(cfg)


def test_pick_diverse_round1_seeds_respects_isophys_and_diversity() -> None:
    from casmi.pipeline.crossfit.c3_online import _pick_diverse_round1_seeds

    rec = {
        "smiles": [
            "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
            "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
            "O=c1ccc2ccc(O)cc2o1",
            "Cc1ccc(O)cc1",
        ],
        "s1": [1.0, 0.9, 1.2, 2.0],
        "cross": [0.0, 0.0, 0.0, 0.0],
        "iso": [4.0, 3.8, 2.0, -1.0],
        "iso_valid": [True, True, True, True],
        "prior": [0.0, 0.0, 0.0, 0.0],
    }
    seeds = _pick_diverse_round1_seeds(rec, max_seeds=3, max_tan=0.85)
    assert len(seeds) == 3
    assert seeds[0] == "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
    assert seeds[1] == "O=c1ccc2ccc(O)cc2o1"
    assert seeds[2] == "Cc1ccc(O)cc1"


def test_c3_online_never_suppresses_truth_in_removed_keys_r1_or_r2() -> None:
    from types import SimpleNamespace

    from casmi.pipeline.crossfit import c3_online

    truth_smi = "O=c1ccc2ccccc2o1"
    truth_key = c3_online._canon_metric_key(truth_smi)
    r1_seed_smi = "Cc1ccccc1O"
    r1_seed_key = c3_online._canon_metric_key(r1_seed_smi)
    cat_smi = "c1ccccc1O"
    cat_key = c3_online._canon_metric_key(cat_smi)
    assert truth_key and r1_seed_key and cat_key
    assert len({truth_key, r1_seed_key, cat_key}) == 3

    seen_excl: list[tuple[bool, set[str]]] = []

    def _batch_runner(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
        out: list[list[dict]] = []
        for b, s in zip(bag_ctxs, seeds_ctxs, strict=True):
            is_r2 = bool(b.get("is_round2_self_seed"))
            excl = set(s.get("exclude_keys") or ())
            seen_excl.append((is_r2, excl))
            if not is_r2:
                rows = [
                    {"smiles": r1_seed_smi, "key": r1_seed_key, "route": "c3_writer", "writer_logp": -1.0, "writer_count": 3},
                    {"smiles": cat_smi, "key": cat_key, "route": "c3_writer", "writer_logp": -0.5, "writer_count": 5},
                ]
            else:
                rows = [
                    {"smiles": truth_smi, "key": truth_key, "route": "c3_writer", "writer_logp": -0.2, "writer_count": 4},
                ]
            out.append([r for r in rows if r["key"] not in excl])
        return out

    assets = SimpleNamespace(device=torch.device("cpu"))
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=16,
        batch_size=8,
        workers=1,
        extra_batch_fn=_batch_runner,
        round2_refine=True,
        round2_draws=16,
        round2_max_cands=16,
    )
    out, stats = engine.generate_and_score(
        ["m1"],
        {"m1": [{"adduct": "[M+H]+", "precursor_mz": 109.0648, "mz": np.array([65.0]), "intensity": np.array([1.0])}]},
        {"m1": 108.0575},
        cat_keys_by_mid={"m1": {cat_key}},
        removed_keys={truth_key},
        per_mol_removed_keys={"m1": {truth_key}},
        strict=True,
    )
    assert len(seen_excl) == 2
    assert seen_excl[0] == (False, {cat_key})
    assert seen_excl[1][0] is True
    assert cat_key in seen_excl[1][1]
    assert r1_seed_key in seen_excl[1][1]
    assert truth_key not in seen_excl[0][1]
    assert truth_key not in seen_excl[1][1]
    out_keys = [c["key"] for c in out["m1"]]
    assert truth_key in out_keys
    assert r1_seed_key in out_keys
    assert cat_key not in out_keys
    assert stats["n_round2_generated"] >= 1


def test_c3_online_round2_resets_retained_writer_state_across_chunks(monkeypatch) -> None:
    from types import SimpleNamespace

    from casmi.pipeline.crossfit import c3_online

    class _TrackedModel:
        def __init__(self) -> None:
            self.dev = torch.device("cpu")
            self.moves: list[str] = []

        def to(self, dev: torch.device) -> _TrackedModel:
            self.dev = torch.device(dev)
            self.moves.append(str(self.dev))
            return self

    model = _TrackedModel()
    runner_devs: list[tuple[bool, str]] = []

    def _batch_runner(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
        del seeds_ctxs
        is_r2 = bool(bag_ctxs[0].get("is_round2_self_seed"))
        runner_devs.append((is_r2, str(model.dev)))
        assert model.dev.type == "cuda"
        smi = "Cc1ccc(O)cc1" if is_r2 else "Cc1ccccc1O"
        return [[{"smiles": smi, "route": "c3_writer", "writer_logp": -1.0, "writer_count": 2}] for _ in bag_ctxs]

    monkeypatch.setattr(c3_online, "_cuda_can_retain_writer_ws", lambda _dev: True)
    monkeypatch.setattr(c3_online, "_clear_cuda_cache", lambda _dev: None)

    assets = SimpleNamespace(device=torch.device("cuda"))
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=8,
        batch_size=1,
        workers=1,
        extra_batch_fn=_batch_runner,
        extra_candidates_model=model,
        round2_refine=True,
        round2_draws=16,
        round2_max_cands=8,
    )
    scans = [{"adduct": "[M+H]+", "precursor_mz": 109.0648, "mz": np.array([65.0]), "intensity": np.array([1.0])}]
    out, _ = engine.generate_and_score(
        ["m1", "m2"],
        {"m1": scans, "m2": scans},
        {"m1": 108.0575, "m2": 108.0575},
        stage_gpu=True,
        strict=True,
    )
    assert len(runner_devs) == 4
    assert all(d == "cuda" for _, d in runner_devs)
    assert model.dev == torch.device("cpu")
    assert "m1" in out and "m2" in out


def test_np_prior_tanimoto_guard_excludes_high_tan_decoys_without_shared_scaf() -> None:
    from casmi.models.writer.data import assert_np_prior_tan_disjoint, compute_m2_tan_blocked_mask

    held_smi = "CCCCCCCCCCCCCCCCCC(=O)O"
    decoy_smi = "CCCCCCCCCCCCCCCCC(=O)O"
    distant_smi = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"

    held_fp = pack_fp16384_smiles(held_smi)[None, :]
    cand_fp = np.stack([pack_fp16384_smiles(decoy_smi), pack_fp16384_smiles(distant_smi)], axis=0)
    hit = compute_m2_tan_blocked_mask(cand_fp, held_fp, max_tan=0.85, device="cpu")
    assert hit.tolist() == [True, False]

    clean = ~hit
    assert_np_prior_tan_disjoint(cand_fp, clean, held_fp, max_tan=0.85, device="cpu")
    try:
        assert_np_prior_tan_disjoint(cand_fp, np.ones(2, dtype=bool), held_fp, max_tan=0.85, device="cpu")
        raise AssertionError("expected tan leakage assertion")
    except AssertionError:
        pass


def test_t4_low_vram_guards_workspace_cap_batch_cap_and_retention(monkeypatch) -> None:
    from casmi.models.writer import decode as writer_decode
    from casmi.pipeline.crossfit import c3_online

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (12 * (1024**3), 15 * (1024**3)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 2 * (1024**3))
    assert c3_online._cuda_can_retain_writer_ws(torch.device("cuda")) is False

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (20 * (1024**3), 32 * (1024**3)))
    assert c3_online._cuda_can_retain_writer_ws(torch.device("cuda")) is True

    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False)
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    model = AnalogWriter(cfg, vocab).eval()
    prov = WriterCandidateProvider(
        model,
        vocab,
        adducts,
        preset="blind",
        draws_per_slice=96,
        width=96,
        max_candidates=8,
        use_compile=False,
        use_cuda_graph=False,
        fp32=True,
    )
    seen_chunks: list[tuple[int, int]] = []

    def _spy_chunk(chunk):
        n_f = len(chunk[0].formulas)
        eff_w = min(prov.width, chunk[0].draws_per_slice)
        seen_chunks.append((len(chunk), len(chunk) * n_f * eff_w))
        return [[] for _ in chunk]

    monkeypatch.setattr(prov, "_decode_prepared_chunk", _spy_chunk)
    monkeypatch.setattr(writer_decode, "_is_low_vram_cuda", lambda _dev: True)
    q = {
        "scans": [{"adduct": "[M+H]+", "precursor_mz": 109.06, "mz": [65.0], "intensity": [1.0]}],
        "target_formulas": ["C7H8O", "C6H6O2", "C5H4O3", "C8H10"],
    }
    prov.generate_for_queries([q] * 5, batch_q=16)
    assert [c[0] for c in seen_chunks] == [2, 2, 1]
    assert all(nw <= writer_decode.LOW_VRAM_MAX_N_WIDTH for _, nw in seen_chunks)

    monkeypatch.setattr(writer_decode, "_is_low_vram_cuda", lambda _dev: True)
    closed: list[str] = []

    class _DummyWs:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.model = None

        def close(self) -> None:
            closed.append(self.tag)

    ws_cache: dict = {("old", 1, 1, 1, -1, "cpu", "torch.float32", True, 0, False, 1): _DummyWs("old")}
    fv = formula_vector(parse_formula("C7H8O"))[None, :]
    ev = build_evidence_rows([q["scans"]], fv, adducts, cfg)
    writer_decode.decode_portfolio(
        model,
        vocab,
        ev,
        fv,
        np.zeros(len(adducts), dtype=np.int64),
        preset="blind",
        draws_per_slice=2,
        width=2,
        max_candidates=4,
        fp32=True,
        use_compile=False,
        use_cuda_graph=False,
        workspace_cache=ws_cache,
    )
    assert "old" in closed
    assert len(ws_cache) == 1
    for w in ws_cache.values():
        w.close()


def test_real_oof_fp_attachment_and_bucket_layout() -> None:
    from casmi.models.writer.train import _attach_fp_evidence

    cfg = _tiny_cfg(fp_bits=2048)
    bks = make_buckets((Bucket(32, queries=2, alone=2, synth=0),), alone_ctx=True, use_oof_fp=True)
    fields = bks[0].fields(cfg)
    assert "q_oof_fp" in fields
    assert fields["q_oof_fp"] == (np.uint8, (2, 2048))

    ev = {
        "p_slot": torch.zeros((2, cfg.peaks), dtype=torch.uint8),
        "fp_bits": torch.ones((4, 256), dtype=torch.uint8),
        "q_oof_fp": torch.full((2, 2048), 230, dtype=torch.uint8),
    }
    out = _attach_fp_evidence(
        ev,
        cfg,
        use_fp=True,
        fp_drop_p=0.0,
        alone_fp_drop_p=0.0,
        generator=torch.Generator().manual_seed(0),
    )
    assert "q_oof_fp" not in out
    assert out["fp_probs"].shape == (4, 2048)
    assert float(out["fp_probs"][:2].mean().item()) > 0.80
    assert bool(out["fp_valid"].all().item())


def test_pms3_cores_seed_wiring_and_eval_leak_filter(monkeypatch) -> None:
    import importlib.util
    import sys
    from collections import Counter
    from pathlib import Path

    from casmi.models.writer.decode import make_extra_candidates_fn

    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False)
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    model = AnalogWriter(cfg, vocab).eval()
    prov = WriterCandidateProvider(
        model,
        vocab,
        adducts,
        preset="blind",
        draws_per_slice=2,
        width=2,
        max_candidates=4,
        use_compile=False,
        use_cuda_graph=False,
        fp32=True,
    )
    seen_db: list[list[str]] = []

    def _spy_gen(scans, target_formulas, *, db_seeds=None, **kwargs):
        del scans, target_formulas, kwargs
        seen_db.append([s.smiles for s in (db_seeds or ())])
        return []

    monkeypatch.setattr(prov, "generate_for_query", _spy_gen)
    extra_fn = make_extra_candidates_fn(prov, max_formulas=1)
    extra_fn(
        {
            "scans": [{"adduct": "[M+H]+", "precursor_mz": 180.06, "mz": [65.0], "intensity": [1.0]}],
            "top_formulas": ["C9H8O4"],
            "cat_top_smiles": ["CC(=O)Oc1ccccc1C(=O)O", "COc1ccccc1O"],
        },
        {
            "pms3_cores": [
                ("O=c1ccc2ccccc2o1", 146.036, 1, 0.82),
                ("Cc1ccccc1", 92.062, 1, 0.12),
                ("Oc1ccccc1C(=O)O", 138.031, 1, 0.55),
                ("c1ccc2ccccc2c1", 128.062, 1, 0.30),
            ],
        },
    )
    assert len(seen_db) == 1
    assert seen_db[0][:2] == ["O=c1ccc2ccccc2o1", "O=C(O)c1ccccc1O"]
    assert "Cc1ccccc1" not in seen_db[0]
    assert len(seen_db[0]) == 4

    mod_path = Path(__file__).resolve().parents[2] / "scripts/crossfit/eval_c3_online_bench_f0.py"
    spec = importlib.util.spec_from_file_location("_eval_c3_bench_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    class _DummyPolicy:
        def check_seed(self, mid: str, smi: str, key: str = "") -> str | None:
            del mid, key
            return "exact_truth" if smi == "O=c1ccc2ccccc2o1" else None

        def filter_analog_neighbors(self, mid: str, nbs: list, *, ref_smiles=None):
            del mid, ref_smiles
            return list(nbs), Counter()

    seen_db.clear()
    audit: Counter[str] = Counter()
    wrapped = mod.make_masked_writer_extra_fn(prov, _DummyPolicy(), max_formulas=1, audit=audit)
    wrapped(
        {
            "molecule_id": "m1",
            "scans": [{"adduct": "[M+H]+", "precursor_mz": 180.06, "mz": [65.0], "intensity": [1.0]}],
            "top_formulas": ["C9H8O4"],
            "cat_top_smiles": ["COc1ccccc1O"],
        },
        {
            "pms3_cores": [
                ("O=c1ccc2ccccc2o1", 146.036, 1, 0.90),
                ("Oc1ccccc1C(=O)O", 138.031, 1, 0.60),
            ]
        },
    )
    assert seen_db == [["O=C(O)c1ccccc1O", "COc1ccccc1O"]]
    assert audit["writer_filtered_pms3_exact_truth"] == 1
    assert audit["writer_seed_leaks"] == 0


def test_t4_sim_env_chunk_isolation_coco_dir_and_blind_frag_pms3(monkeypatch, tmp_path) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from casmi.models.writer import decode as writer_decode
    from casmi.pipeline.crossfit import c3_online, c3_pseudo_ms3

    monkeypatch.setenv("CASMI_SIMULATE_T4", "1")
    assert writer_decode._is_low_vram_cuda(torch.device("cpu")) is True
    assert c3_online._is_low_vram_device(torch.device("cpu")) is True
    assert c3_online._cuda_can_retain_writer_ws(torch.device("cpu")) is False
    monkeypatch.delenv("CASMI_SIMULATE_T4", raising=False)
    monkeypatch.setenv("CASMI_FORCE_STAGE_GPU", "1")
    assert writer_decode._is_low_vram_cuda(torch.device("cpu")) is True
    assert c3_online._is_low_vram_device(torch.device("cpu")) is True
    monkeypatch.delenv("CASMI_FORCE_STAGE_GPU", raising=False)

    def _chunk_runner(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
        del seeds_ctxs
        mid = str(bag_ctxs[0].get("molecule_id") or "")
        if mid == "m2":
            raise RuntimeError("boom_chunk_2")
        return [[{"smiles": "Cc1ccccc1O", "route": "c3_writer", "writer_logp": -1.0, "writer_count": 2}] for _ in bag_ctxs]

    assets = SimpleNamespace(device=torch.device("cpu"))
    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=1e9,
        gate_iso_max=1e9,
        max_iso_cands=8,
        batch_size=1,
        workers=1,
        extra_batch_fn=_chunk_runner,
    )
    scans = [{"adduct": "[M+H]+", "precursor_mz": 109.0648, "mz": np.array([65.0]), "intensity": np.array([1.0])}]
    out, stats = engine.generate_and_score(
        ["m1", "m2", "m3"],
        {"m1": scans, "m2": scans, "m3": scans},
        {"m1": 108.0575, "m2": 108.0575, "m3": 108.0575},
        strict=False,
    )
    assert "m1" in out and "m3" in out and "m2" not in out
    assert stats["failed_chunks"] == 1
    assert len(stats["chunk_errors"]) == 1

    coco_d = tmp_path / "art" / "coco9216"
    coco_d.mkdir(parents=True)
    monkeypatch.setattr(c3_online, "_coco_index_ready", lambda p: Path(p) == coco_d)
    assert c3_online.resolve_c3_coco_dir([tmp_path / "art", tmp_path / "static"]) == coco_d

    fake_pidx = SimpleNamespace(
        pmz=np.array([147.044], dtype=np.float64),
        adducts=["[M+H]+"],
        keys=["COREKEY1"],
        ik14s=["COREKEY1"],
        row_ids=np.array([0], dtype=np.int64),
        off=np.array([0, 3], dtype=np.int64),
        mz=np.array([65.0, 91.0, 119.0], dtype=np.float64),
        inten=np.array([0.4, 0.8, 1.0], dtype=np.float64),
    )
    fake_an = SimpleNamespace(by_pol={1: fake_pidx}, ref_smiles={"COREKEY1": "O=c1ccc2ccccc2o1"})
    pms3_idx = c3_pseudo_ms3.AnalogPseudoMS3Index(fake_an)
    q_scans = {
        "q1": [
            {
                "adduct": "[M+H]+",
                "precursor_mz": 309.097,
                "mz": np.array([65.0, 91.0, 119.0, 147.044], dtype=np.float64),
                "intensity": np.array([0.4, 0.8, 1.0, 0.6], dtype=np.float64),
            }
        ]
    }
    bhits = c3_pseudo_ms3.search_blind_fragment_cores(q_scans, {"q1": set()}, analog_index=pms3_idx)
    assert len(bhits["q1"]) == 1
    assert bhits["q1"][0][1] == "O=c1ccc2ccccc2o1"
    assert bhits["q1"][0][2] == "blind_frag"
    assert bhits["q1"][0][4] > 0.99
    bhits_excl = c3_pseudo_ms3.search_blind_fragment_cores(q_scans, {"q1": {"COREKEY1"}}, analog_index=pms3_idx)
    assert bhits_excl["q1"] == []
    assert c3_pseudo_ms3.couple_targeted_cores([("O=c1ccc2ccccc2o1", "blind_frag", "", 0.95)], {}) == []


def test_db_seed_lookup_skips_r2_self_seed_and_respects_reference_mask(monkeypatch) -> None:
    from types import SimpleNamespace

    from casmi.models.writer.decode import make_extra_candidates_fn
    from casmi.pipeline.crossfit.inference import _build_writer_analog_lookup

    truth_smi = "O=c1ccc2ccccc2o1"
    clean_smi = "COc1ccccc1O"
    fake_pidx = SimpleNamespace(
        keys=["TRUTHKEY", "CLEANKEY"],
        ik14s=["TRUTHIK14", "CLEANIK14"],
        row_ids=np.array([10, 20], dtype=np.int64),
        off=np.array([0, 2, 4], dtype=np.int64),
        mz=np.array([91.0, 119.0, 65.0, 109.0], dtype=np.float32),
        inten=np.array([0.8, 1.0, 0.5, 1.0], dtype=np.float32),
        adducts=["[M+H]+", "[M+H]+"],
    )
    fake_an = SimpleNamespace(by_pol={1: fake_pidx}, ref_smiles={"TRUTHKEY": truth_smi, "CLEANKEY": clean_smi})
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    lookup = _build_writer_analog_lookup(fake_an, adducts)
    assert lookup is not None
    assert lookup(truth_smi) is not None
    assert lookup(truth_smi, exclude_keys={"TRUTHKEY"}) is None
    assert lookup(truth_smi, exclude_keys={"TRUTHIK14"}) is None
    assert lookup(truth_smi, removed_rows={10}) is None
    assert lookup(clean_smi, exclude_keys={"TRUTHKEY"}, removed_rows={10}) is not None

    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False)
    model = AnalogWriter(cfg, vocab).eval()
    prov = WriterCandidateProvider(
        model,
        vocab,
        adducts,
        preset="blind",
        draws_per_slice=2,
        width=2,
        max_candidates=4,
        use_compile=False,
        use_cuda_graph=False,
        fp32=True,
    )
    seen_db_peaks: list[list[tuple[str, int]]] = []

    def _spy_gen(scans, target_formulas, *, db_seeds=None, **kwargs):
        del scans, target_formulas, kwargs
        seen_db_peaks.append([(s.smiles, int(len(s.mz))) for s in (db_seeds or ())])
        return []

    monkeypatch.setattr(prov, "generate_for_query", _spy_gen)
    extra_fn = make_extra_candidates_fn(prov, analog_lookup=lookup, db_seed_lookup=lookup, max_formulas=1)
    scans = [{"adduct": "[M+H]+", "precursor_mz": 180.06, "mz": [65.0], "intensity": [1.0]}]
    extra_fn(
        {"scans": scans, "top_formulas": ["C9H8O4"], "cat_top_smiles": [truth_smi, clean_smi]},
        {"ref_exclude_keys": {"TRUTHIK14"}, "removed_rows": {10}},
    )
    assert seen_db_peaks[-1] == [(truth_smi, 0), (clean_smi, 2)]

    extra_fn(
        {
            "scans": scans,
            "top_formulas": ["C9H8O4"],
            "cat_top_smiles": [truth_smi, clean_smi],
            "is_round2_self_seed": True,
        },
        {},
    )
    assert seen_db_peaks[-1] == [(truth_smi, 0), (clean_smi, 0)]


def test_v4_p0_preset_96_empty_spec_masking_pms3_polarity_and_logit_avg(monkeypatch) -> None:
    from types import SimpleNamespace

    from casmi.models.writer.decode import make_extra_candidates_fn
    from casmi.pipeline.crossfit import c3_online, pipeline_cfg
    from casmi.pipeline.crossfit.inference import _build_writer_analog_lookup

    assert "v4_full_96" in pipeline_cfg.C3_WRITER_PRESETS
    assert "db_fp_96" in pipeline_cfg.C3_WRITER_PRESETS
    assert (
        resolve_portfolio_preset(
            "auto", context_slots=4, has_lib=True, has_db=True, trained_db=True, has_fp=True, total_draws=96
        )
        == "v4_full_96"
    )
    assert (
        resolve_portfolio_preset(
            "auto", context_slots=4, has_lib=False, has_db=True, trained_db=True, has_fp=True, total_draws=96
        )
        == "db_fp_96"
    )
    assert all(PORTFOLIO_PRESETS["v4_full_96"][3])
    assert all(PORTFOLIO_PRESETS["db_fp_96"][3])
    assert (
        resolve_portfolio_preset(
            "auto", context_slots=4, has_lib=True, has_db=True, trained_db=True, has_fp=True, total_draws=192
        )
        == "v4_full"
    )

    avg_p = c3_online._average_logit_probs([np.array([4.0, -2.0], dtype=np.float32), np.array([0.0, -2.0], dtype=np.float32)])
    assert avg_p[0] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), abs=1e-4)
    assert avg_p[1] == pytest.approx(1.0 / (1.0 + np.exp(2.0)), abs=1e-4)

    masked_smi = "O=c1ccc2ccccc2o1"
    clean_empty_smi = "Cc1ccccc1O"
    pms3_pos_smi = "COc1ccccc1O"
    pms3_neg_smi = "O=C(O)c1ccccc1O"
    fake_pos = SimpleNamespace(
        keys=["MASKKEY", "PMS3POS"],
        ik14s=["MASKIK14", "PMS3POSIK14"],
        row_ids=np.array([10, 20], dtype=np.int64),
        off=np.array([0, 2, 4], dtype=np.int64),
        mz=np.array([91.0, 119.0, 65.0, 109.0], dtype=np.float32),
        inten=np.array([0.8, 1.0, 0.5, 1.0], dtype=np.float32),
        adducts=["[M+H]+", "[M+H]+"],
    )
    fake_neg = SimpleNamespace(
        keys=["PMS3NEG"],
        ik14s=["PMS3NEGIK14"],
        row_ids=np.array([30], dtype=np.int64),
        off=np.array([0, 2], dtype=np.int64),
        mz=np.array([93.0, 137.0], dtype=np.float32),
        inten=np.array([0.6, 1.0], dtype=np.float32),
        adducts=["[M-H]-"],
    )
    fake_an = SimpleNamespace(
        by_pol={1: fake_pos, -1: fake_neg},
        ref_smiles={"MASKKEY": masked_smi, "PMS3POS": pms3_pos_smi, "PMS3NEG": pms3_neg_smi},
    )
    adducts = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    lookup = _build_writer_analog_lookup(fake_an, adducts)
    assert lookup is not None

    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False)
    model = AnalogWriter(cfg, vocab).eval()
    prov = WriterCandidateProvider(
        model,
        vocab,
        adducts,
        preset="blind",
        draws_per_slice=2,
        width=2,
        max_candidates=4,
        use_compile=False,
        use_cuda_graph=False,
        fp32=True,
    )
    captured: list[tuple[list[str], list[str]]] = []

    def _spy(scans, target_formulas, *, spectral_analogs=None, db_seeds=None, **kwargs):
        del scans, target_formulas, kwargs
        captured.append(([s.smiles for s in (spectral_analogs or ())], [s.smiles for s in (db_seeds or ())]))
        return []

    monkeypatch.setattr(prov, "generate_for_query", _spy)
    extra_fn = make_extra_candidates_fn(prov, analog_lookup=lookup, db_seed_lookup=None, max_formulas=1)
    scans_pos = [{"adduct": "[M+H]+", "precursor_mz": 200.06, "mz": [65.0], "intensity": [1.0]}]
    extra_fn(
        {"scans": scans_pos, "top_formulas": ["C9H8O4"], "cat_top_smiles": []},
        {
            "ref_exclude_keys": {"MASKIK14"},
            "removed_rows": {10},
            "analog_neighbors": [
                {"ref_key": "MASKKEY", "ref_ik14": "MASKIK14", "ref_smiles": masked_smi, "row_id": 10},
                {"ref_key": "NO_SPEC", "ref_smiles": clean_empty_smi, "ref_mz": [], "ref_w": []},
            ],
            "pms3_cores": [
                (pms3_pos_smi, 124.052, 1, 0.85),
                (pms3_neg_smi, 138.031, -1, 0.80),
            ],
        },
    )
    spec_smis, db_smis = captured[-1]
    assert masked_smi not in spec_smis
    assert masked_smi not in db_smis
    assert pms3_pos_smi in spec_smis
    assert pms3_neg_smi in spec_smis
    assert clean_empty_smi in db_smis

    extra_fn(
        {"scans": scans_pos, "top_formulas": ["C9H8O4"], "cat_top_smiles": []},
        {
            "pms3_cores": [(pms3_neg_smi, 138.031, 1, 0.80)],
        },
    )
    spec_pol_mismatch, db_pol_mismatch = captured[-1]
    assert pms3_neg_smi not in spec_pol_mismatch
    assert any(s in db_pol_mismatch for s in (pms3_neg_smi, "O=C(O)c1ccccc1O"))


def test_formula_scoring_caps_size_prior_respects_ppm_and_bag_iso_fallback() -> None:
    from casmi.pipeline.crossfit import c3_online

    f_true = formula_vector(parse_formula("C10H12O2"))
    f_huge = formula_vector(parse_formula("C9H8O3"))
    f_arr = np.stack([f_true, f_huge], axis=0)
    f_masses = np.array([164.08373, 164.04734], dtype=np.float64)
    sc_base = c3_online._score_formula_candidates(
        164.08373,
        f_arr,
        f_masses,
        f_sizes=np.array([1.0, 100000.0], dtype=np.float64),
    )
    assert sc_base[1] - sc_base[0] == pytest.approx(0.10 * (np.log1p(500.0) - np.log1p(1.0)), abs=1e-6)

    class _FakeBagIso:
        def iso_w(self) -> torch.Tensor:
            return torch.tensor(2.0)

        def iso_loglik(self, obs_iso: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
            del obs_iso
            return torch.tensor([[1.5, -2.0]], dtype=torch.float32, device=f_t.device)

    sc_iso = c3_online._score_formula_candidates(
        164.08373,
        f_arr,
        f_masses,
        bag_iso_scorers=[(torch.zeros(4, dtype=torch.float32), _FakeBagIso())],
    )
    assert sc_iso[0] == pytest.approx(3.0, abs=1e-5)
    assert sc_iso[1] == pytest.approx(-4.0, abs=1e-5)

    obs_vec = np.array([1.0, 0.2, 0.05, 0.0], dtype=np.float64)
    sc_fb = c3_online._score_formula_candidates(
        164.08373,
        f_arr,
        f_masses,
        obs_iso=obs_vec,
        bag_iso_scorers=[(None, object())],
    )
    sc_direct = c3_online._score_formula_candidates(
        164.08373,
        f_arr,
        f_masses,
        obs_iso=obs_vec,
    )
    assert np.allclose(sc_fb, sc_direct)

    qm_base = 800.4000
    qm_drift = qm_base * (1.0 + 20e-6)
    sel_narrow, _ = c3_online._select_candidate_formulas(
        qm_drift,
        None,
        None,
        0.0,
        np.array([qm_base], dtype=np.float64),
        np.array([0], dtype=np.int64),
        f_true[None, :],
        [],
        torch.device("cpu"),
        allow_decomp=False,
        ppm=15.0,
    )
    sel_wide, _ = c3_online._select_candidate_formulas(
        qm_drift,
        None,
        None,
        0.0,
        np.array([qm_base], dtype=np.float64),
        np.array([0], dtype=np.int64),
        f_true[None, :],
        [],
        torch.device("cpu"),
        allow_decomp=False,
        ppm=25.0,
    )
    assert sel_narrow.shape[0] == 0
    assert sel_wide.shape[0] == 1
