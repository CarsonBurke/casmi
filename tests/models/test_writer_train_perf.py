from __future__ import annotations

import ast
import gc
import math
import tokenize as py_tokenize
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

import casmi.models.writer.train as writer_train
from casmi.core.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.writer.data import BatchShape, Bucket, pack_fp16384_smiles
from casmi.models.writer.model import FP_BITS, AnalogWriter, WriterConfig, config_of
from casmi.models.writer.train import (
    FP_BANK_SPECS,
    TrainRecipe,
    _attach_fp_evidence,
    _batch_nll,
    _load_optimizer_states,
    _split_views,
    _StackedGraphedUpdate,
    evaluate_nll,
    sample_correlated_fp_probs,
    train_writer,
    unpack_fp_bits,
)
from casmi.models.writer.vocab import Vocab, canonical_smiles
from casmi.nn.optim import _normuon_update
from casmi.nn.training import EMA, lr_at, make_optimizers, set_lr_scale

I_H = ELEMENT_INDEX["H"]

SAMPLE_SMILES: tuple[str, ...] = (
    "CCO",
    "c1ccccc1O",
    "CC(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "COc1cc(C=O)ccc1O",
    "CC(=O)Nc1ccc(O)cc1",
)


def _tiny_cfg(**overrides) -> WriterConfig:
    base = dict(
        vocab=len(Vocab.default()),
        pad=0,
        adducts=4,
        d=32,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=36,
        spectra=2,
        peaks=8,
        alts=4,
        d_alt=8,
        mass_bands=4,
        sources=2,
        annotated=True,
        energies=3,
        lossless=True,
        context=2,
        context_layers=1,
        context_v2=True,
        fp_cond=True,
        fp_bits=FP_BITS,
        fp_tokens=4,
        fp_bit_dropout=0.0,
        fp_gate_init=0.0,
        fp_mask_invalid=True,
    )
    base.update(overrides)
    return WriterConfig(**base)


def _make_batch_buf(cfg: WriterConfig, vocab: Vocab, smis: list[str], *, alone: int = 0) -> tuple[Bucket, torch.Tensor]:
    q = len(smis) - alone
    bkt = Bucket(length=min(cfg.max_len, 32), queries=q, alone=alone, synth=0)
    sh = BatchShape(bkt, cfg)
    buf, v = sh.empty(vocab.pad)
    for i, smi in enumerate(smis):
        canon = canonical_smiles(smi)
        assert canon is not None
        ids = vocab.encode(canon)
        assert ids is not None
        v["tokens"][i, : len(ids)] = ids.astype(np.uint8)
        mol = Chem.MolFromSmiles(canon)
        assert mol is not None
        fv = formula_vector(parse_formula(CalcMolFormula(mol)))
        v["formula"][i] = fv
        if cfg.fp_cond:
            v["fp_bits"][i] = pack_fp16384_smiles(canon)
        if i < q:
            v["s_adduct"][i, 0] = 0
            v["s_ce"][i, 0, 0] = 20.0
            v["s_pmz"][i, 0] = 100.0 + 10.0 * i
            for p in range(3):
                v["p_slot"][i, p] = 0
                v["p_mz"][i, p] = 40.0 + 12.0 * p
                v["p_w"][i, p] = 0.8 - 0.15 * p
                v["p_sw"][i, p, 0] = 0.8 - 0.15 * p
                v["p_n"][i, p] = 1
                v["p_alt"][i, p, 0, 0] = min(int(fv[0]), 2)
                v["p_alt"][i, p, 0, I_H] = min(int(fv[I_H]), 3)
    return bkt, torch.from_numpy(buf)


def _make_eager_cpu_opts(model: AnalogWriter, recipe: TrainRecipe, *, stacked: bool):
    opts = make_optimizers(model, model.hidden_matrices(), recipe, stacked=stacked)
    opts[0]._normuon_step = _normuon_update
    for g in opts[1].param_groups:
        g["capturable"] = False
    return opts


def test_stacked_updater_matches_nonstacked_and_rocm_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False, fp_gate_init=None)
    recipe = TrainRecipe(steps=12, warmup=2, decay=4, schedule="wsd", optimizer="normuon", lr=1e-3, muon_lr=0.01, grad_clip=1.0)
    bkt, buf = _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[:4]))
    sh = BatchShape(bkt, cfg)

    torch.manual_seed(17)
    m_ref = AnalogWriter(cfg, vocab).train()
    m_fast = AnalogWriter(cfg, vocab).train()
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)

    p_ref = [p for p in m_ref.parameters() if p.requires_grad]
    p_fast = [p for p in m_fast.parameters() if p.requires_grad]
    opts_ref = _make_eager_cpu_opts(m_ref, recipe, stacked=False)
    opts_fast = _make_eager_cpu_opts(m_fast, recipe, stacked=True)
    ema_ref = EMA(p_ref, 0.9, fused=False)
    ema_fast = EMA(p_fast, 0.9, fused=False)
    updater = _StackedGraphedUpdate(p_fast, opts_fast, ema_fast, recipe.grad_clip, enabled=True)
    assert updater.enabled is False

    for opt in opts_fast:
        opt.zero_grad(set_to_none=True)

    for step in range(4):
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        tokens, formula, ev = _split_views(sh.views(buf.clone()), cfg)

        set_lr_scale(opts_ref, scale)
        for opt in opts_ref:
            opt.zero_grad(set_to_none=True)
        loss_ref, _ = _batch_nll(m_ref, tokens, formula, ev, cfg.pad)
        loss_ref.backward()
        torch.nn.utils.clip_grad_norm_(p_ref, recipe.grad_clip)
        for opt in opts_ref:
            opt.step()
        ema_ref.update()

        loss_fast, _ = _batch_nll(m_fast, tokens, formula, ev, cfg.pad)
        loss_fast.backward()
        updater(scale)

        torch.testing.assert_close(loss_fast.detach(), loss_ref.detach(), atol=1e-6, rtol=1e-6)

    for a, b in zip(p_ref, p_fast, strict=True):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-6)
    for a, b in zip(ema_ref.avg, ema_fast.avg, strict=True):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-6)
    assert torch.equal(ema_ref.n, ema_fast.n)

    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    assert writer_train._is_rocm() is True
    rocm_updater = _StackedGraphedUpdate(p_fast, opts_fast, ema_fast, recipe.grad_clip, enabled=True)
    assert rocm_updater.enabled is False


def test_checkpoint_resume_nonstacked_into_stacked_and_mismatch_fallback(tmp_path: Path) -> None:
    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False, fp_gate_init=None)
    recipe = TrainRecipe(steps=12, warmup=2, decay=4, schedule="wsd", optimizer="normuon", lr=1e-3, muon_lr=0.01, grad_clip=1.0)
    bkt, buf = _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[:4]))
    sh = BatchShape(bkt, cfg)

    torch.manual_seed(23)
    m_orig = AnalogWriter(cfg, vocab).train()
    p_orig = [p for p in m_orig.parameters() if p.requires_grad]
    opts_orig = _make_eager_cpu_opts(m_orig, recipe, stacked=False)
    ema_orig = EMA(p_orig, 0.9, fused=False)

    for step in range(3):
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        tokens, formula, ev = _split_views(sh.views(buf.clone()), cfg)
        set_lr_scale(opts_orig, scale)
        for opt in opts_orig:
            opt.zero_grad(set_to_none=True)
        loss, _ = _batch_nll(m_orig, tokens, formula, ev, cfg.pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p_orig, recipe.grad_clip)
        for opt in opts_orig:
            opt.step()
        ema_orig.update()

    ckpt_path = tmp_path / "last.pt"
    torch.save(
        {
            "model": m_orig.state_dict(),
            "ema": ema_orig.state_dict(),
            "opts": [o.state_dict() for o in opts_orig],
            "step": 3,
            "best_eval": 1.25,
        },
        ckpt_path,
    )

    dev = torch.device("cpu")
    saved = torch.load(ckpt_path, map_location=dev, weights_only=False)
    m_resumed = AnalogWriter(cfg, vocab).to(dev).train()
    m_resumed.load_state_dict(saved["model"], strict=True)
    p_resumed = [p for p in m_resumed.parameters() if p.requires_grad]
    opts_resumed = _make_eager_cpu_opts(m_resumed, recipe, stacked=True)
    ema_resumed = EMA(p_resumed, 0.9, fused=False)
    ema_resumed.load_state_dict(saved["ema"])
    assert _load_optimizer_states(opts_resumed, saved["opts"], dev) is True
    for g in opts_resumed[1].param_groups:
        g["capturable"] = False

    for step in range(3, 6):
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        tokens, formula, ev = _split_views(sh.views(buf.clone()), cfg)

        set_lr_scale(opts_orig, scale)
        for opt in opts_orig:
            opt.zero_grad(set_to_none=True)
        l_orig, _ = _batch_nll(m_orig, tokens, formula, ev, cfg.pad)
        l_orig.backward()
        torch.nn.utils.clip_grad_norm_(p_orig, recipe.grad_clip)
        for opt in opts_orig:
            opt.step()
        ema_orig.update()

        set_lr_scale(opts_resumed, scale)
        for opt in opts_resumed:
            opt.zero_grad(set_to_none=True)
        l_res, _ = _batch_nll(m_resumed, tokens, formula, ev, cfg.pad)
        l_res.backward()
        torch.nn.utils.clip_grad_norm_(p_resumed, recipe.grad_clip)
        for opt in opts_resumed:
            opt.step()
        ema_resumed.update()

        torch.testing.assert_close(l_res.detach(), l_orig.detach(), atol=1e-6, rtol=1e-6)

    for a, b in zip(p_orig, p_resumed, strict=True):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-6)

    bad_opts = [saved["opts"][0]]
    assert _load_optimizer_states(opts_resumed, bad_opts, dev) is False

    corrupt = [
        {
            "state": {0: {"momentum_buffer": torch.zeros(1, 1, 1)}},
            "param_groups": saved["opts"][0]["param_groups"],
        },
        saved["opts"][1],
    ]
    assert _load_optimizer_states(opts_resumed, corrupt, dev) is False
    assert len(opts_resumed[0].state) == 0
    for g in opts_resumed[0].param_groups:
        assert isinstance(g["lr"], torch.Tensor)
        assert g["base_lr"] == pytest.approx(recipe.muon_lr)
    set_lr_scale(opts_resumed, 0.5)
    for opt in opts_resumed:
        opt.zero_grad(set_to_none=True)
    tokens, formula, ev = _split_views(sh.views(buf.clone()), cfg)
    l_after, _ = _batch_nll(m_resumed, tokens, formula, ev, cfg.pad)
    l_after.backward()
    for opt in opts_resumed:
        opt.step()


def test_real_c3_writer_v3_checkpoint_resumes_into_stacked_muon() -> None:
    ckpt_path = Path(__file__).resolve().parents[2] / "runs/crossfit/c3_writer_v3_f0/last.pt"
    if not ckpt_path.is_file():
        pytest.skip("runs/crossfit/c3_writer_v3_f0/last.pt not present")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = Vocab(tuple(saved["vocab"]))
    cfg = config_of(saved["config"])
    rec_d = dict(saved["recipe"])
    rec_d["held"] = tuple(int(x) for x in rec_d["held"])
    recipe = TrainRecipe(**rec_d)

    model = AnalogWriter(cfg, vocab)
    model.load_state_dict(saved["model"], strict=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opts = make_optimizers(model, model.hidden_matrices(), recipe, stacked=True)
    ema = EMA(params, 1.0 - 1.0 / max(1, recipe.ema_steps), fused=False)
    ema.load_state_dict(saved["ema"])
    assert _load_optimizer_states(opts, saved["opts"], torch.device("cpu")) is True
    assert len(opts[0]._standing) == 1
    assert len(opts[0]._standing[0]) == 9


def test_evaluate_nll_single_item_sync_and_compiled_forward_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=True)
    torch.manual_seed(41)
    model = AnalogWriter(cfg, vocab).eval()
    eval_batches = [
        _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[:4])),
        _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[4:8])),
        _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[2:5])),
    ]

    ref_nll = 0.0
    ref_tok = 0.0
    with torch.inference_mode():
        for bi, (b, buf) in enumerate(eval_batches):
            sh = BatchShape(b, cfg)
            tokens, formula, ev = _split_views(sh.views(buf), cfg)
            gen = torch.Generator(device="cpu").manual_seed(20261214 + bi)
            _attach_fp_evidence(
                ev,
                cfg,
                use_fp=True,
                fp_drop_p=0.0,
                alone_fp_drop_p=0.0,
                fp_noise_mode="correlated",
                formula=formula,
                generator=gen,
            )
            _, sums = _batch_nll(model, tokens, formula, ev, cfg.pad)
            ref_nll += float(sums[:, 0].sum().item())
            ref_tok += float(sums[:, 1].sum().item())
    expected = ref_nll / max(ref_tok, 1.0)

    item_calls = 0
    orig_item = torch.Tensor.item

    def _counting_item(self: torch.Tensor):
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    actual = evaluate_nll(model, eval_batches, cfg, torch.device("cpu"), None, use_fp=True)
    assert item_calls == 1
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6)

    fwd_calls = 0

    def _wrapped_fwd(tok: torch.Tensor, fm: torch.Tensor, ev: dict[str, torch.Tensor]):
        nonlocal fwd_calls
        fwd_calls += 1
        return _batch_nll(model, tok, fm, ev, cfg.pad)

    item_calls = 0
    actual_fwd = evaluate_nll(
        model,
        eval_batches,
        cfg,
        torch.device("cpu"),
        None,
        use_fp=True,
        forward_fn=_wrapped_fwd,
    )
    assert fwd_calls == len(eval_batches)
    assert item_calls == 1
    assert actual_fwd == pytest.approx(actual, rel=1e-12, abs=1e-12)


def test_sample_correlated_fp_probs_determinism_and_edge_cases() -> None:
    packed = np.tile(np.stack([pack_fp16384_smiles(s) for s in SAMPLE_SMILES], axis=0), (16, 1))
    fvecs = np.tile(
        np.stack([formula_vector(parse_formula(CalcMolFormula(Chem.MolFromSmiles(s)))) for s in SAMPLE_SMILES], axis=0),
        (16, 1),
    )
    fp_u8 = torch.from_numpy(packed)
    fm = torch.from_numpy(fvecs)
    y = unpack_fp_bits(fp_u8)

    g1 = torch.Generator(device="cpu").manual_seed(999)
    g2 = torch.Generator(device="cpu").manual_seed(999)
    p1, v1 = sample_correlated_fp_probs(fp_u8, formula=fm, queries=64, fp_drop_p=0.5, alone_fp_drop_p=0.25, generator=g1)
    p2, v2 = sample_correlated_fp_probs(fp_u8, formula=fm, queries=64, fp_drop_p=0.5, alone_fp_drop_p=0.25, generator=g2)
    assert torch.equal(p1, p2)
    assert torch.equal(v1, v2)

    g3 = torch.Generator(device="cpu").manual_seed(42)
    p_full, v_full = sample_correlated_fp_probs(fp_u8, formula=fm, queries=len(fp_u8), fp_drop_p=0.0, alone_fp_drop_p=0.0, generator=g3)
    assert bool(v_full.all())
    pred = (p_full >= 0.5).float()
    for name, lo, hi, rlo, rhi, _ in FP_BANK_SPECS:
        yb = y[:, lo:hi]
        pb = pred[:, lo:hi]
        has_pos = yb.sum(-1) > 0
        rec = float(((pb[has_pos] * yb[has_pos]).sum(-1) / yb[has_pos].sum(-1)).mean().item())
        assert rlo - 0.12 <= rec <= rhi + 0.12, (name, rec, rlo, rhi)

    p0, v0 = sample_correlated_fp_probs(fp_u8[:0])
    assert p0.shape == (0, FP_BITS) and v0.shape == (0,)

    small_u8 = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
    ps, vs = sample_correlated_fp_probs(small_u8, fp_drop_p=0.0, alone_fp_drop_p=0.0, generator=torch.Generator().manual_seed(7))
    assert ps.shape == (8, 256) and bool(vs.all()) and bool(torch.isfinite(ps).all())

    used_fast = 0

    def _fast_corr(fb: torch.Tensor, f: torch.Tensor | None, q_n: int):
        nonlocal used_fast
        used_fast += 1
        return torch.zeros((fb.shape[0], FP_BITS), dtype=torch.float32), torch.ones((fb.shape[0],), dtype=torch.bool)

    cfg = _tiny_cfg(fp_cond=True)
    ev1 = {"fp_bits": fp_u8[:4], "p_slot": torch.zeros((2, 8), dtype=torch.uint8)}
    _attach_fp_evidence(ev1, cfg, use_fp=True, fp_drop_p=0.5, alone_fp_drop_p=0.25, formula=fm[:4], correlated_fn=_fast_corr)
    assert used_fast == 1

    ev2 = {"fp_bits": fp_u8[:4], "p_slot": torch.zeros((2, 8), dtype=torch.uint8)}
    _attach_fp_evidence(
        ev2,
        cfg,
        use_fp=True,
        fp_drop_p=0.0,
        alone_fp_drop_p=0.0,
        formula=fm[:4],
        generator=torch.Generator().manual_seed(11),
        correlated_fn=_fast_corr,
    )
    assert used_fast == 1


def test_train_writer_freeze_gc_and_throttled_checkpoint_saves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=False, fp_gate_init=None, context=0)
    bkt, buf = _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[:4]))

    class _StubCorpus:
        def __init__(self, **kwargs):
            self.adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
            self.distill = None
            self.analog = None
            self.held_mols = np.zeros(0, dtype=np.int64)

        def release_cache(self) -> None:
            return None

    class _StubDataset(torch.utils.data.IterableDataset):
        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            while True:
                yield 0, buf.clone()

    maybe_calls: list[bool] = []
    gc_states: list[bool] = []

    orig_batch_nll = writer_train._batch_nll

    def _spy_batch_nll(model, tokens, formula, ev, pad):
        if model.training:
            gc_states.append(gc.isenabled())
        return orig_batch_nll(model, tokens, formula, ev, pad)

    class _SpyCheckpointer(writer_train.Checkpointer):
        def maybe_save(self, force: bool = False, then=None) -> bool:
            maybe_calls.append(bool(force))
            return super().maybe_save(force=force, then=then)

    orig_make_opts = writer_train.make_optimizers

    def _cpu_make_opts(model, hidden, recipe, **kwargs):
        assert kwargs.get("stacked") is True
        opts = orig_make_opts(model, hidden, recipe, **kwargs)
        opts[0]._normuon_step = _normuon_update
        for g in opts[1].param_groups:
            g["capturable"] = False
        return opts

    monkeypatch.setattr(writer_train, "use_expandable_segments", lambda: None)
    monkeypatch.setattr(writer_train, "CrossfitWriterCorpus", _StubCorpus)
    monkeypatch.setattr(writer_train, "WriterBatchDataset", _StubDataset)
    monkeypatch.setattr(writer_train, "MEASURED_BUCKETS", (bkt,))
    monkeypatch.setattr(writer_train, "build_eval_batches", lambda *a, **kw: [(bkt, buf.clone())])
    monkeypatch.setattr(writer_train, "_batch_nll", _spy_batch_nll)
    monkeypatch.setattr(writer_train, "Checkpointer", _SpyCheckpointer)
    monkeypatch.setattr(writer_train, "make_optimizers", _cpu_make_opts)

    recipe = TrainRecipe(
        steps=4,
        warmup=1,
        decay=2,
        eval_every=2,
        log_every=2,
        ckpt_minutes=60.0,
        workers=0,
        compile_model=False,
    )
    summary = train_writer(tmp_path / "run", cfg, recipe, device="cpu")
    assert summary["step"] == 4
    assert math.isfinite(summary["val_nll_blind"])
    assert gc_states == [False, False, False, False]
    assert maybe_calls == [False, False, False, True]
    assert (tmp_path / "run" / "last.pt").is_file()
    assert (tmp_path / "run" / "final.pt").is_file()
    assert gc.isenabled() is True


@pytest.mark.gpu
def test_cuda_stacked_graphed_update_and_compiled_eval_and_fp_sampler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    vocab = Vocab.default()
    cfg = _tiny_cfg(fp_cond=True)
    recipe = TrainRecipe(steps=12, warmup=2, decay=4, schedule="wsd", optimizer="normuon", lr=1e-3, muon_lr=0.01, grad_clip=1.0)
    bkt, buf = _make_batch_buf(cfg, vocab, list(SAMPLE_SMILES[:4]))
    sh = BatchShape(bkt, cfg)

    torch.manual_seed(51)
    m_ref = AnalogWriter(cfg, vocab).to(dev).train()
    m_fast = AnalogWriter(cfg, vocab).to(dev).train()
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)

    p_ref = [p for p in m_ref.parameters() if p.requires_grad]
    p_fast = [p for p in m_fast.parameters() if p.requires_grad]
    opts_ref = make_optimizers(m_ref, m_ref.hidden_matrices(), recipe, stacked=False)
    opts_fast = make_optimizers(m_fast, m_fast.hidden_matrices(), recipe, stacked=True)
    ema_ref = EMA(p_ref, 0.9, fused=False)
    ema_fast = EMA(p_fast, 0.9, fused=True)
    updater = _StackedGraphedUpdate(p_fast, opts_fast, ema_fast, recipe.grad_clip, enabled=True)

    for opt in opts_fast:
        opt.zero_grad(set_to_none=True)

    dev_buf = buf.to(dev)
    for step in range(4):
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        tokens, formula, ev_a = _split_views(sh.views(dev_buf.clone()), cfg)
        gen_a = torch.Generator(device=dev).manual_seed(100 + step)
        _attach_fp_evidence(ev_a, cfg, use_fp=True, fp_drop_p=0.0, alone_fp_drop_p=0.0, formula=formula, generator=gen_a)
        ev_b = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in ev_a.items()}

        set_lr_scale(opts_ref, scale)
        for opt in opts_ref:
            opt.zero_grad(set_to_none=True)
        loss_ref, _ = _batch_nll(m_ref, tokens, formula, ev_a, cfg.pad)
        loss_ref.backward()
        torch.nn.utils.clip_grad_norm_(p_ref, recipe.grad_clip)
        for opt in opts_ref:
            opt.step()
        ema_ref.update()

        loss_fast, _ = _batch_nll(m_fast, tokens, formula, ev_b, cfg.pad)
        loss_fast.backward()
        updater(scale)

        torch.testing.assert_close(loss_fast.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)

    if not writer_train._is_rocm():
        assert updater._graph is not None
    for a, b in zip(p_ref, p_fast, strict=True):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
    for a, b in zip(ema_ref.avg, ema_fast.avg, strict=True):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)

    class _StubCorpus:
        def __init__(self, **kwargs):
            self.adduct_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+"])
            self.distill = None
            self.analog = None
            self.held_mols = np.zeros(0, dtype=np.int64)

        def release_cache(self) -> None:
            return None

    class _StubDataset(torch.utils.data.IterableDataset):
        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            while True:
                yield 0, buf.clone()

    monkeypatch.setattr(writer_train, "use_expandable_segments", lambda: None)
    monkeypatch.setattr(writer_train, "CrossfitWriterCorpus", _StubCorpus)
    monkeypatch.setattr(writer_train, "WriterBatchDataset", _StubDataset)
    monkeypatch.setattr(writer_train, "MEASURED_BUCKETS", (bkt,))
    monkeypatch.setattr(writer_train, "build_eval_batches", lambda *a, **kw: [(bkt, buf.clone()), (bkt, buf.clone())])

    run_dir = tmp_path / "cuda_run"
    r1 = TrainRecipe(
        steps=4,
        warmup=1,
        decay=2,
        eval_every=2,
        log_every=2,
        ckpt_minutes=60.0,
        workers=0,
        compile_model=True,
    )
    s1 = train_writer(run_dir, cfg, r1, device="cuda")
    assert s1["step"] == 4
    assert math.isfinite(s1["val_nll_blind"])
    assert math.isfinite(s1["val_nll_fp"])

    r2 = TrainRecipe(
        steps=6,
        warmup=1,
        decay=2,
        eval_every=2,
        log_every=2,
        ckpt_minutes=60.0,
        workers=0,
        compile_model=True,
    )
    s2 = train_writer(run_dir, cfg, r2, device="cuda")
    assert s2["step"] == 6
    assert math.isfinite(s2["val_nll_blind"])
    assert math.isfinite(s2["val_nll_fp"])


def test_zero_comments_and_zero_docstrings_perf() -> None:
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "src/casmi/models/writer/train.py",
        Path(__file__).resolve(),
    ]
    for path in paths:
        assert path.is_file(), path
        with path.open("rb") as f:
            for tok in py_tokenize.tokenize(f.readline):
                assert tok.type != py_tokenize.COMMENT, f"comment found in {path}:{tok.start[0]}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node, clean=False) is None, f"docstring found in {path}"
