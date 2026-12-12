"""Unit tests for SpecGen v4 analog conditioning (`SpecEmbedDonorAdapter`, `SpecGenWriterV4`, donor dropout)."""

from __future__ import annotations

import numpy as np
import torch

from casmi.aligned.wdata import Bucket
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig, c_feat_dim, context_len
from casmi.denovo.tokens import Vocab
from casmi.writer.specgen import SpecGenWriter, gpu_buf_views
from casmi.writer.specgen_v4 import (
    SpecEmbedDonorAdapter,
    SpecGenWriterV4,
    V4AnalogShape,
    apply_se_donor_dropout,
)


def _tiny_vocab() -> Vocab:
    return Vocab.build({"C", "N", "O", "c", "1", "(", ")", "="})


def _tiny_cfg(vocab: Vocab) -> WriterConfig:
    return WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        adducts=4,
        d=32,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=16,
        spectra=2,
        peaks=8,
        alts=2,
        d_alt=8,
        mass_bands=4,
        sources=2,
        energies=2,
        lossless=True,
        context=4,
        context_layers=1,
        context_v2=True,
    )


def _fake_batch(cfg: WriterConfig, vocab: Vocab, b_q: int = 2, b_s: int = 1, b_a: int = 1, d_se: int = 16):
    b_ev = b_q + b_s
    b_tot = b_ev + b_a
    L = 10
    K = cfg.context
    la = 8
    tokens = torch.full((b_tot, L), vocab.pad, dtype=torch.long)
    tokens[:, 0] = vocab.bos
    tokens[:, 1:4] = vocab.index["C"]
    tokens[:, 4] = vocab.eos
    formula = torch.zeros((b_tot, N_ELEMENTS), dtype=torch.int16)
    formula[:, 0] = 3  # C
    formula[:, 1] = 8  # H

    ev = {
        "source": torch.zeros(b_ev, dtype=torch.uint8),
        "s_adduct": torch.zeros((b_ev, cfg.spectra), dtype=torch.int16),
        "s_ce": torch.full((b_ev, cfg.spectra, cfg.energies), 20.0, dtype=torch.float32),
        "s_pmz": torch.full((b_ev, cfg.spectra), 250.0, dtype=torch.float32),
        "p_slot": torch.full((b_ev, cfg.peaks), ABSENT, dtype=torch.uint8),
        "p_mz": torch.zeros((b_ev, cfg.peaks), dtype=torch.float32),
        "p_w": torch.zeros((b_ev, cfg.peaks), dtype=torch.float32),
        "p_n": torch.zeros((b_ev, cfg.peaks), dtype=torch.uint8),
        "p_alt": torch.zeros((b_ev, cfg.peaks, cfg.alts, N_ELEMENTS), dtype=torch.uint8),
        "p_err": torch.zeros((b_ev, cfg.peaks, cfg.alts), dtype=torch.int16),
        "p_kind": torch.zeros((b_ev, cfg.peaks, cfg.alts), dtype=torch.uint8),
        "p_sw": torch.zeros((b_ev, cfg.peaks, cfg.spectra), dtype=torch.float32),
        "c_idx": torch.arange(b_q, dtype=torch.int64),
        "c_tok": torch.full((b_q, K, la), vocab.pad, dtype=torch.uint8),
        "c_formula": torch.zeros((b_q, K, N_ELEMENTS), dtype=torch.int16),
        "c_feat": torch.zeros((b_q, K, c_feat_dim(cfg)), dtype=torch.float32),
        "p_analog": torch.zeros((b_q, cfg.peaks, K, 4), dtype=torch.float32),
        "se_q": torch.randn((b_q, d_se), dtype=torch.float32),
        "se_q_valid": torch.ones((b_q,), dtype=torch.uint8),
        "se_d": torch.randn((b_q, K, d_se), dtype=torch.float32),
        "se_sim": torch.tensor([[0.85, 0.72, 0.61, 0.55]] * b_q, dtype=torch.float32),
        "se_dm": torch.tensor([[16.0, -14.0, 162.05, 0.0]] * b_q, dtype=torch.float32),
        "se_d_valid": torch.ones((b_q, K), dtype=torch.uint8),
    }
    ev["p_slot"][:, :3] = 0
    ev["p_mz"][:, :3] = torch.tensor([100.0, 150.0, 200.0])
    ev["p_w"][:, :3] = torch.tensor([0.5, 0.3, 0.2])
    ev["p_sw"][:, :3, 0] = ev["p_w"][:, :3]
    ev["c_tok"][:, :, 0] = vocab.bos
    ev["c_tok"][:, :, 1] = vocab.index["C"]
    ev["c_tok"][:, :, 2] = vocab.eos
    ev["c_formula"][:, :, 0] = 3
    ev["c_feat"][:, :, 0] = ev["se_sim"]
    return tokens, formula, ev


def test_se_donor_adapter_zero_init_and_gradients():
    torch.manual_seed(0)
    ad = SpecEmbedDonorAdapter(d_se=16, d_writer=32, d_ctx=16, n_slots=4, dm_bands=4)
    se_q = torch.randn(3, 16)
    se_q_valid = torch.tensor([1, 1, 0], dtype=torch.uint8)
    se_d = torch.randn(3, 4, 16)
    se_sim = torch.rand(3, 4)
    se_dm = torch.randn(3, 4) * 50.0
    se_d_valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.uint8)

    em, emk, chd = ad(se_q, se_q_valid, se_d, se_sim, se_dm, se_d_valid)
    assert em.shape == (3, 5, 32)
    assert emk.shape == (3, 5)
    assert chd.shape == (3, 4, 16)
    # Exact zero output at initialization
    assert torch.all(em == 0.0)
    assert torch.all(chd == 0.0)
    # Exact mask parity
    assert emk[2].sum().item() == 0
    assert emk[0].tolist() == [True, True, True, False, False]

    # Non-zero first-step gradients on all three zero-init gates
    loss = (em.sum() + chd.sum())
    loss.backward()
    assert ad.gate_q.grad is not None and ad.gate_q.grad.abs().sum().item() > 0.0
    assert ad.gate_d.grad is not None and ad.gate_d.grad.abs().sum().item() > 0.0
    assert ad.gate_ctx.grad is not None and ad.gate_ctx.grad.abs().sum().item() > 0.0


def test_specgen_v4_exact_step0_parity_with_v2():
    torch.manual_seed(42)
    vocab = _tiny_vocab()
    cfg = _tiny_cfg(vocab)
    v2 = SpecGenWriter(cfg, vocab, d_specuni=16).eval()
    v4 = SpecGenWriterV4(cfg, vocab, d_specuni=16, d_se=16).eval()
    v4.load_state_dict(v2.state_dict(), strict=False)

    tokens, formula, ev = _fake_batch(cfg, vocab, b_q=2, b_s=1, b_a=1, d_se=16)
    qp = torch.randn(3, 6, 16)
    pv = torch.ones(3, 6, dtype=torch.bool)

    # With zero-init se_adapter, ctx_hdr_delta == 0 and se extra tokens == 0 -> close/matching v2 when se_valid=0
    ev_nose = dict(ev)
    ev_nose["se_q_valid"] = torch.zeros_like(ev["se_q_valid"])
    ev_nose["se_d_valid"] = torch.zeros_like(ev["se_d_valid"])
    with torch.no_grad():
        lg_v2 = v2.forward_with_specuni(tokens[:, :-1], formula, ev, specuni_qp=qp, specuni_mask=pv)
        lg_v4 = v4.forward_v4(tokens[:, :-1], formula, ev_nose, specuni_qp=qp, specuni_mask=pv)
    assert torch.allclose(lg_v2, lg_v4, atol=1e-5), f"max diff={(lg_v2 - lg_v4).abs().max().item()}"


def test_specgen_v4_encode_matches_forward():
    torch.manual_seed(7)
    vocab = _tiny_vocab()
    cfg = _tiny_cfg(vocab)
    v4 = SpecGenWriterV4(cfg, vocab, d_specuni=16, d_se=16).eval()
    # Open gates so se_adapter actively contributes
    with torch.no_grad():
        v4.se_adapter.gate_q.fill_(0.2)
        v4.se_adapter.gate_d.fill_(0.2)
        v4.se_adapter.gate_ctx.fill_(0.2)

    tokens, formula, ev = _fake_batch(cfg, vocab, b_q=2, b_s=0, b_a=0, d_se=16)
    qp = torch.randn(2, 6, 16)
    pv = torch.ones(2, 6, dtype=torch.bool)
    with torch.no_grad():
        lg_fwd = v4.forward_v4(tokens[:, :-1], formula, ev, specuni_qp=qp, specuni_mask=pv)
        ev_only = {k: ev[k] for k in ev if k in set(ev) and not k.startswith(("c_", "p_analog", "se_"))}
        ctx_only = {k: ev[k] for k in ev if k.startswith(("c_", "p_analog", "se_"))}
        mc, mkc, cm, cmk = v4.encode_v4(formula, ev_only, ctx_only, qp, pv)
        rem = v4.heavy(formula)[:, None] - v4.token_atoms[tokens[:, :-1]].cumsum(1)
        lg_enc = v4.decode(tokens[:, :-1], rem, mc, mkc, cm, cmk)
    assert torch.allclose(lg_fwd, lg_enc, atol=1e-5)


def test_apply_se_donor_dropout_masks_both_channels():
    vocab = _tiny_vocab()
    cfg = _tiny_cfg(vocab)
    _, _, ev = _fake_batch(cfg, vocab, b_q=4, b_s=0, b_a=0, d_se=16)
    dropped = apply_se_donor_dropout(ev, drop_prob=1.0, pad_id=vocab.pad, q_drop_prob=0.0)
    assert torch.all(dropped["c_tok"] == vocab.pad)
    assert torch.all(dropped["p_analog"] == 0.0)
    assert torch.all(dropped["se_d"] == 0.0)
    assert torch.all(dropped["se_sim"] == 0.0)
    assert torch.all(dropped["se_dm"] == 0.0)
    assert torch.all(dropped["se_d_valid"] == 0)
    # Query z_se stays intact when q_drop_prob == 0.0
    assert torch.all(dropped["se_q_valid"] == 1)
    assert torch.equal(dropped["se_q"], ev["se_q"])


def test_v4_analog_shape_flat_buffer_views():
    vocab = _tiny_vocab()
    cfg = _tiny_cfg(vocab)
    b = Bucket(56, 4, 2, 2)
    sh = V4AnalogShape(b, cfg, d_se=16)
    buf, views_np = sh.empty(vocab.pad)
    layout_spec, total_bytes = sh.layout()
    assert len(buf) == total_bytes
    t_buf = torch.from_numpy(buf.copy())
    views_t = gpu_buf_views(t_buf, layout_spec)
    assert views_t["c_tok"].shape == (4, cfg.context, context_len(56))
    assert views_t["se_q"].shape == (4, 16)
    assert views_t["se_d"].shape == (4, cfg.context, 16)
    assert np.all(views_np["c_idx"] == np.arange(4))


def test_batches_external_context_flag_allows_no_legacy_analog_store(tmp_path):
    from casmi.aligned.wdata import Batches

    vocab = _tiny_vocab()
    cfg = _tiny_cfg(vocab)
    b = (Bucket(16, 2, 0, 0),)
    # Without external_context=True, context > 0 without analog_store must still raise
    try:
        Batches(tmp_path, cfg, buckets=b, analog_store=None)
        raised = False
    except ValueError:
        raised = True
    assert raised
    # With external_context=True, init succeeds and preserves flag across __getstate__
    ds = Batches(tmp_path, cfg, buckets=b, analog_store=None, external_context=True)
    assert ds.external_context is True
    assert ds.__getstate__()["external_context"] is True
