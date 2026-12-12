"""Unit tests for `SpecGen v2` (Fast Compiled + Hard CE eps=0.0 + 235k V4-Clean Real MS/MS + SpecDenoise ABC).

Verifies:
  1. `apply_spec_denoise_abc_torch` exact parity with `casmi.specuni.denoise.scan_keep_mask`
     (Filters A, B, C, `|z| != 1` exemption, `min_peaks_keep=2` fallback, per-scan weight renormalization).
  2. `eps=0.0` fused `compute_specgen_v2_loss` exact parity with `grammar_smoothed_nll_loss(..., eps=0.0)`
     and `torch.compile` vs eager forward/loss/grad parity on `SpecGenWriter`.
  3. Zero-copy `_gpu_buf_views` parity with `casmi.batchbuf.views`.
  4. Strict V4 zero-exposure of the real MS/MS owner filter (`0` overlap with `z_np`, `NP500`, `H1`, `W1`,
     `selection`, `wfsr_tuebingen_v2`, `strict_v4_blocked_keys`, `>= 230k` clean owners).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.aligned.pack import WriterPack
from casmi.aligned.wdata import Bucket
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig
from casmi.batchbuf import layout as buf_layout
from casmi.batchbuf import views as buf_views
from casmi.chem import ELEMENT_INDEX
from casmi.denovo.tokens import Vocab
from casmi.specuni.denoise import DenoiseConfig, scan_keep_mask
from casmi.writer.dpo import compute_grammar_valid_masks, grammar_smoothed_nll_loss
from casmi.writer.specgen import (
    DEFAULT_ANALOG_STORE,
    DEFAULT_WPACK,
    SpecGenWriter,
    apply_spec_denoise_abc_torch,
    build_v4_clean_wpack_filter,
    compute_specgen_v2_loss,
    gpu_buf_views,
)

TINY_VOCAB = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "c", "1", "(", ")", "="))


def _tiny_config(*, context: int = 4) -> WriterConfig:
    return WriterConfig(
        vocab=len(TINY_VOCAB.tokens),
        pad=TINY_VOCAB.pad,
        adducts=8,
        d=64,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=24,
        spectra=3,
        peaks=12,
        alts=2,
        d_alt=16,
        mass_bands=8,
        sources=2,
        annotated=True,
        energies=3,
        lossless=True,
        context=context,
        context_layers=1,
        context_v2=True,
        formula_head=False,
    )


def _fake_evidence(cfg: WriterConfig, bsz: int) -> dict[str, torch.Tensor]:
    ev: dict[str, torch.Tensor] = {
        "source": torch.zeros(bsz, dtype=torch.uint8),
        "s_adduct": torch.full((bsz, cfg.spectra), -1, dtype=torch.int16),
        "s_ce": torch.full((bsz, cfg.spectra, cfg.energies), float("nan"), dtype=torch.float32),
        "s_pmz": torch.zeros((bsz, cfg.spectra), dtype=torch.float32),
        "p_slot": torch.full((bsz, cfg.peaks), ABSENT, dtype=torch.uint8),
        "p_mz": torch.zeros((bsz, cfg.peaks), dtype=torch.float32),
        "p_w": torch.zeros((bsz, cfg.peaks), dtype=torch.float32),
        "p_n": torch.zeros((bsz, cfg.peaks), dtype=torch.uint8),
        "p_alt": torch.zeros((bsz, cfg.peaks, cfg.alts, N_ELEMENTS), dtype=torch.uint8),
        "p_err": torch.zeros((bsz, cfg.peaks, cfg.alts), dtype=torch.int16),
        "p_kind": torch.zeros((bsz, cfg.peaks, cfg.alts), dtype=torch.uint8),
        "p_sw": torch.zeros((bsz, cfg.peaks, cfg.spectra), dtype=torch.float32),
    }
    ev["s_adduct"][:, 0] = 2
    ev["s_ce"][:, 0, 0] = 20.0
    ev["s_pmz"][:, 0] = 100.05
    ev["p_slot"][:, :4] = 0
    ev["p_mz"][:, :4] = torch.tensor([41.0, 55.0, 73.0, 85.0])
    ev["p_w"][:, :4] = torch.tensor([0.3, 0.7, 1.0, 0.5])
    ev["p_sw"][:, :4, 0] = ev["p_w"][:, :4]
    if cfg.context > 0:
        ev["c_tok"] = torch.full((bsz, cfg.context, 8), TINY_VOCAB.pad, dtype=torch.uint8)
        ev["c_tok"][:, 0, :4] = torch.tensor([1, 3, 5, 2], dtype=torch.uint8)
        ev["c_formula"] = torch.zeros((bsz, cfg.context, N_ELEMENTS), dtype=torch.int16)
        ev["c_formula"][:, 0, ELEMENT_INDEX["C"]] = 2
        ev["c_formula"][:, 0, ELEMENT_INDEX["H"]] = 6
        ev["c_formula"][:, 0, ELEMENT_INDEX["O"]] = 1
        ev["c_feat"] = torch.zeros((bsz, cfg.context, 6), dtype=torch.float32)
        ev["c_feat"][:, 0, 0] = 0.8
        ev["p_analog"] = torch.zeros((bsz, cfg.peaks, cfg.context, 4), dtype=torch.float32)
        ev["p_analog"][:, :2, 0, 0] = 0.5
    return ev

DATA_ROOT = Path(__file__).resolve().parents[2]
if not (DATA_ROOT / "data/cache").exists():
    DATA_ROOT = DATA_ROOT.parents[1]


def test_spec_denoise_abc_torch_parity_and_fallback() -> None:
    cfg = DenoiseConfig.from_mode("ABC")
    # Scan 0: valid fragments + ringing peak (pmz - 0.2) + above-pmz (pmz + 1.0) + impossible mass defect (150.5)
    # Scan 1: only 2 peaks, one bad -> triggers min_peaks_keep=2 fallback (keeps both!)
    pmz_s0, pmz_s1 = 300.15, 250.10
    mz_s0 = np.array([100.05, 150.50, 200.12, pmz_s0 - 0.20, pmz_s0 + 1.00], dtype=np.float32)

    ref_s0 = scan_keep_mask(mz_s0, pmz_s0, cfg, charge=1)
    assert ref_s0.tolist() == [True, False, True, False, False]

    p_mz = torch.tensor([[100.05, 150.50, 200.12, pmz_s0 - 0.20, pmz_s0 + 1.00, 120.08, 150.50, 0.0]])
    pmz = torch.tensor([[pmz_s0, pmz_s0, pmz_s0, pmz_s0, pmz_s0, pmz_s1, pmz_s1, 0.0]])
    w_in = torch.tensor([[0.4, 0.2, 0.6, 0.3, 0.5, 0.7, 0.3, 0.0]])
    peak_valid = torch.tensor([[True, True, True, True, True, True, True, False]])
    scan_idx = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 0]], dtype=torch.long)
    abs_z = torch.ones_like(scan_idx)

    w_out, pv_out = apply_spec_denoise_abc_torch(
        p_mz, pmz, w_in, peak_valid, scan_idx, 2, cfg, abs_charge=abs_z
    )
    assert pv_out[0, :5].tolist() == ref_s0.tolist()
    # Scan 1 had only 1 surviving peak (< min_peaks_keep=2), so fallback keeps both!
    assert pv_out[0, 5:7].tolist() == [True, True]
    assert pv_out[0, 7].item() is False
    # Per-scan weights sum to 1.0
    assert abs(float(w_out[0, :5].sum()) - 1.0) < 1e-5
    assert abs(float(w_out[0, 5:7].sum()) - 1.0) < 1e-5

    # Multiply-charged (|z|=2) is exempt from Filter C (150.50 survives)
    abs_z2 = torch.full_like(scan_idx, 2)
    _, pv_z2 = apply_spec_denoise_abc_torch(p_mz, pmz, w_in, peak_valid, scan_idx, 2, cfg, abs_charge=abs_z2)
    assert pv_z2[0, 1].item() is True


def test_eps0_loss_and_compiled_step_parity() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(context=4)
    model_eager = SpecGenWriter(cfg, TINY_VOCAB, d_specuni=32)
    model_comp = SpecGenWriter(cfg, TINY_VOCAB, d_specuni=32)
    model_comp.load_state_dict(model_eager.state_dict())
    # Open gate slightly so SpecUni path participates in gradients
    with torch.no_grad():
        model_eager.specuni_adapter.gate.fill_(0.05)
        model_comp.specuni_adapter.gate.fill_(0.05)

    seq1 = TINY_VOCAB.encode("CCO")
    seq2 = TINY_VOCAB.encode("CC=O")
    assert seq1 is not None and seq2 is not None
    L = 8
    toks = np.full((2, L), TINY_VOCAB.pad, dtype=np.int64)
    toks[0, : len(seq1)] = seq1
    toks[1, : len(seq2)] = seq2
    tokens = torch.from_numpy(toks)
    formula = torch.zeros(2, N_ELEMENTS, dtype=torch.int16)
    formula[0, ELEMENT_INDEX["C"]] = 2
    formula[0, ELEMENT_INDEX["H"]] = 6
    formula[0, ELEMENT_INDEX["O"]] = 1
    formula[1, ELEMENT_INDEX["C"]] = 2
    formula[1, ELEMENT_INDEX["H"]] = 4
    formula[1, ELEMENT_INDEX["O"]] = 1

    ev = _fake_evidence(cfg, 2)
    qp = torch.randn(2, 6, 32)
    pv = torch.ones(2, 6, dtype=torch.bool)

    # 1. eps=0.0 fused CE matches grammar_smoothed_nll_loss(..., eps=0.0)
    logits_e = model_eager.forward_with_specuni(tokens[:, :-1], formula, ev, specuni_qp=qp, specuni_mask=pv)
    loss_hard = compute_specgen_v2_loss(logits_e, tokens[:, 1:], TINY_VOCAB.pad, eps=0.0)
    valid_mask = compute_grammar_valid_masks(tokens, formula, TINY_VOCAB)
    loss_gs0 = grammar_smoothed_nll_loss(logits_e, tokens[:, 1:], valid_mask, TINY_VOCAB.pad, eps=0.0)
    assert torch.allclose(loss_hard, loss_gs0, atol=1e-5, rtol=1e-5)

    # 2. torch.compile step parity (backend="eager" in CPU test for <2s budget; Inductor tested on GPU)
    compiled_fwd = torch.compile(model_comp.forward_with_specuni, backend="eager")
    logits_c = compiled_fwd(tokens[:, :-1], formula, ev, specuni_qp=qp, specuni_mask=pv)
    loss_c = compute_specgen_v2_loss(logits_c, tokens[:, 1:], TINY_VOCAB.pad, eps=0.0)
    assert torch.allclose(logits_e, logits_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(loss_hard, loss_c, atol=1e-5, rtol=1e-5)

    loss_hard.backward()
    loss_c.backward()
    for (n1, p1), (n2, p2) in zip(model_eager.named_parameters(), model_comp.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {n1}"


def test_gpu_buf_views_parity() -> None:
    cfg = _tiny_config(context=4)
    bucket = Bucket(16, queries=4, alone=2, synth=2)
    spec, total_bytes = buf_layout(bucket.fields(cfg))
    rng = np.random.default_rng(123)
    raw = rng.integers(0, 256, size=total_bytes, dtype=np.uint8)
    np_v = buf_views(raw, spec)
    t_v = gpu_buf_views(torch.from_numpy(raw.copy()), spec)
    assert set(np_v.keys()) == set(t_v.keys())
    for k in np_v:
        assert np.array_equal(np_v[k], t_v[k].numpy(), equal_nan=True), f"mismatch on field {k}"


@pytest.mark.slow(reason="Reads wpack2 molecules/spectra parquets and V4 embargo tables (~4s)")
def test_v4_clean_real_stream_zero_exposure() -> None:
    pack_path = DATA_ROOT / DEFAULT_WPACK
    an_path = DATA_ROOT / DEFAULT_ANALOG_STORE
    if not pack_path.exists():
        pytest.skip("wpack2 not present on this host")
    pack = WriterPack(pack_path)
    mols, off, rows, audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, an_path)
    assert len(mols) >= 230_000, f"expected >=230k V4-clean owners, got {len(mols)}"
    assert len(rows) >= 1_500_000, f"expected >=1.5M V4-clean scans, got {len(rows)}"
    assert len(off) == len(mols) + 1
    assert int(off[-1]) == len(rows)
    assert all(v == 0 for v in audit["overlap_counts"].values()), f"non-zero overlap: {audit['overlap_counts']}"
    for required in ("z_np_meta", "np500_meta", "h1_panel", "splits_queries", "wfsr_tuebingen_v2", "strict_v4_blocked_keys"):
        assert required in audit["overlap_counts"], f"missing forbidden check {required}"
        assert audit["overlap_counts"][required] == 0
