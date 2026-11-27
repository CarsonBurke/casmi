"""Unit tests for `analog_v5` upgrades:
1. Autoregressive `FormulaHead` forward/backward + strict zero formula leakage (formula_q, p_n, p_alt, slot_kind=1).
2. `score_formulas` parity with teacher-forced `FormulaHead` and invariance to dummy formula / `slot_kind=1` slots.
3. Warm-start from `formula_head=False` checkpoint -> `formula_head=True` with `adduct_line` loading.
4. `draw_aug(aug_rate=0.65)` cap=30 slice & backwards compatibility at default `aug_rate=0.5`.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F

from casmi.aligned.wdata import draw_aug
from casmi.aligned.writer import (
    ABSENT,
    FORMULA_COUNT_CAP,
    N_ELEMENTS,
    Writer,
    WriterConfig,
    evidence_fields,
)
from casmi.denovo.tokens import Vocab


def _tiny_v5_writer(formula_head: bool = True, context: int = 2, context_v2: bool = True):
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")", "1", "="))
    cfg = WriterConfig(
        vocab=len(vocab.tokens), pad=0, adducts=4, d=32, heads=4, enc_layers=2, dec_layers=2,
        ffn_mult=2, max_len=20, spectra=3, peaks=10, alts=2, d_alt=16, mass_bands=8,
        sources=2, energies=2, lossless=True, context=context, context_layers=1,
        context_v2=context_v2, formula_head=formula_head,
    )
    torch.manual_seed(42)
    model = Writer(cfg, vocab)
    if formula_head:
        # Adduct 0: [M+H]+ (off=+1.007276, scale=1.0)
        # Adduct 1: [M-H]- (off=-1.007276, scale=1.0)
        # Adduct 2: [M+Na]+ (off=+22.989218, scale=1.0)
        # Adduct 3: [2M+H]+ (off=+1.007276, scale=2.0)
        lines = np.array([
            [1.007276, 1.0],
            [-1.007276, 1.0],
            [22.989218, 1.0],
            [1.007276, 2.0],
        ], dtype=np.float64)
        model.set_adduct_lines(lines)
    return model, vocab


def _fake_v5_batch(cfg: WriterConfig, B: int = 4):
    ev = {
        "source": torch.tensor([0, 0, 1, 1][:B], dtype=torch.uint8),
        "s_adduct": torch.tensor([[0, 1, -1]] * B, dtype=torch.int16),
        "s_ce": torch.tensor([[[20.0, 40.0], [float("nan"), float("nan")], [float("nan"), float("nan")]]] * B),
        # True neutral mass = 300.0 -> [M+H]+ = 301.007276, [M-H]- = 298.992724
        "s_pmz": torch.tensor([[301.007276, 298.992724, 0.0]] * B, dtype=torch.float32),
        "p_slot": torch.tensor([[0, 0, 1, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT]] * B, dtype=torch.uint8),
        "p_mz": torch.tensor([[120.05, 180.08, 202.06, 0, 0, 0, 0, 0, 0, 0]] * B, dtype=torch.float32),
        "p_w": torch.tensor([[0.9, 0.5, 0.7, 0, 0, 0, 0, 0, 0, 0]] * B, dtype=torch.float32),
        "p_sw": torch.zeros(B, cfg.peaks, cfg.spectra),
        "p_n": torch.tensor([[2, 1, 2, 0, 0, 0, 0, 0, 0, 0]] * B, dtype=torch.uint8),
        "p_alt": torch.ones(B, cfg.peaks, cfg.alts, N_ELEMENTS, dtype=torch.uint8),
        "p_err": torch.full((B, cfg.peaks, cfg.alts), 5, dtype=torch.int16),
        "p_kind": torch.ones(B, cfg.peaks, cfg.alts, dtype=torch.uint8),
    }
    ev["p_sw"][:, 0, 0] = 0.9
    ev["p_sw"][:, 1, 0] = 0.5
    ev["p_sw"][:, 2, 1] = 0.7

    formula = torch.zeros(B, N_ELEMENTS, dtype=torch.int16)
    formula[:, 0] = torch.tensor([16, 18, 20, 15][:B])
    formula[:, 1] = torch.tensor([24, 28, 32, 22][:B])
    formula[:, 2] = torch.tensor([5, 4, 3, 6][:B])

    # Slot 0: measured clean_lib analog (slot_kind=0); Slot 1: same-formula DB seed (slot_kind=1)!
    c_tok = torch.tensor([[[1, 3, 4, 2, 0, 0], [1, 3, 5, 3, 2, 0]]] * B, dtype=torch.uint8)
    c_formula = torch.zeros(B, cfg.context, N_ELEMENTS, dtype=torch.int16)
    c_formula[:, 0, 0] = 15
    c_formula[:, 0, 1] = 22
    c_formula[:, 0, 2] = 5
    c_formula[:, 1] = formula  # same-formula decoy in slot 1!
    c_feat = torch.zeros(B, cfg.context, 6, dtype=torch.float32)
    c_feat[:, 0, :5] = torch.tensor([0.65, 0.72, 0.40, 0.30, 0.15])
    c_feat[:, 0, 5] = 0.0  # measured clean_lib
    c_feat[:, 1, :5] = torch.tensor([0.85, 0.85, 0.70, 0.00, 0.10])
    c_feat[:, 1, 5] = 1.0  # same-formula DB seed (MUST be dropped in blind formula encoding!)
    p_analog = torch.zeros(B, cfg.peaks, cfg.context, 4, dtype=torch.float32)
    p_analog[:, 0, 0, 0] = 0.8
    p_analog[:, 1, 0, 2] = 0.6
    p_analog[:, 0, 1, 0] = 0.9

    ev |= {
        "c_idx": torch.arange(B, dtype=torch.long),
        "c_tok": c_tok,
        "c_formula": c_formula,
        "c_feat": c_feat,
        "p_analog": p_analog,
    }
    return formula, ev


def test_neutral_mass_from_pmz_exact():
    model, _ = _tiny_v5_writer(formula_head=True)
    # Row 0: [M+H]+ and [M-H]- of mass 300.0; Row 1: [2M+H]+ of mass 250.0 (pmz = 501.007276)
    s_adduct = torch.tensor([[0, 1, -1], [3, -1, -1]], dtype=torch.int16)
    s_pmz = torch.tensor([[301.007276, 298.992724, 0.0], [501.007276, 0.0, 0.0]], dtype=torch.float32)
    m0 = model.neutral_mass_from_pmz(s_adduct, s_pmz)
    assert torch.allclose(m0, torch.tensor([300.0, 250.0], dtype=torch.float64), atol=1e-4)


def test_formula_head_zero_leakage_and_backward():
    """Verify `encode_blind_for_formula` leaks ZERO information from `formula_q`, `p_n`/`p_alt`/`p_err`/`p_kind`,
    or `slot_kind=1` same-formula DB seeds, while still using `slot_kind=0` measured `clean_lib` analogs and
    producing finite gradients through `formula_head` and shared encoder/context weights."""
    model, _ = _tiny_v5_writer(formula_head=True)
    # Give non-zero weights to peak_analog_out & ctx_attn so any leakage would be immediately visible!
    with torch.no_grad():
        model.peak_analog_out.weight.normal_(std=0.2)
        model.peak_analog_out.bias.normal_(std=0.3)
        model.ctx_unexplained.weight.normal_(std=0.2)
        model.ctx_unexplained.bias.normal_(std=0.3)
        model.formula_unknown.normal_(std=0.2)
    model.eval()

    formula, ev = _fake_v5_batch(model.config, B=4)
    ev1 = {k: v[:1].clone() for k, v in ev.items() if k != "c_idx"}
    f1 = formula[:1].clone()

    with torch.no_grad():
        mem_ref, mask_ref = model.encode_blind_for_formula(f1, ev1, drop_sim_slots=True)

        # 1. Perturb query formula_q -> MUST produce bit-identical mem & mask!
        f_mut = f1.clone()
        f_mut[0, 0] = 99
        f_mut[0, 1] = 150
        mem_f, mask_f = model.encode_blind_for_formula(f_mut, ev1, drop_sim_slots=True)
        assert torch.equal(mem_ref, mem_f) and torch.equal(mask_ref, mask_f)

        # 2. Perturb p_n, p_alt, p_err, p_kind -> MUST produce bit-identical mem & mask!
        ev_ann = {k: v.clone() for k, v in ev1.items()}
        ev_ann["p_n"].zero_()
        ev_ann["p_alt"].fill_(7)
        ev_ann["p_err"].fill_(99)
        ev_ann["p_kind"].fill_(3)
        mem_a, mask_a = model.encode_blind_for_formula(f1, ev_ann, drop_sim_slots=True)
        assert torch.equal(mem_ref, mem_a) and torch.equal(mask_ref, mask_a)

        # 3. Perturb slot_kind=1 (slot 1: tokens, c_formula, p_analog, c_feat[0:5]) -> MUST NOT change active memory!
        ev_sim = {k: v.clone() for k, v in ev1.items()}
        ev_sim["c_tok"][:, 1] = torch.tensor([1, 4, 4, 4, 2, 0], dtype=torch.uint8)
        ev_sim["c_formula"][:, 1, 0] = 77
        ev_sim["p_analog"][:, :, 1, :] = 0.99
        ev_sim["c_feat"][:, 1, :5] = 0.99
        mem_s, mask_s = model.encode_blind_for_formula(f1, ev_sim, drop_sim_slots=True)
        assert torch.equal(mask_ref, mask_s)
        assert torch.allclose(mem_ref[mask_ref], mem_s[mask_s], atol=1e-6)

        # 4. Perturb slot_kind=0 (measured clean_lib analog in slot 0) -> MUST change memory!
        ev_lib = {k: v.clone() for k, v in ev1.items()}
        ev_lib["c_formula"][:, 0, 0] = 25
        mem_l, _ = model.encode_blind_for_formula(f1, ev_lib, drop_sim_slots=True)
        assert not torch.allclose(mem_ref[mask_ref], mem_l[mask_ref], atol=1e-4)

    # 5. Zero-init FormulaHead.output gives zero step-0 shock into encoder, and non-zero grads once perturbed
    with torch.no_grad():
        for blk in model.encoder:
            blk.out.weight.normal_(std=0.05)
    model.train()
    loss0 = model.formula_nll(formula, ev)
    assert torch.isfinite(loss0) and loss0.item() > 0.0
    loss0.backward()
    assert model.formula_head.output.weight.grad is not None and model.formula_head.output.weight.grad.abs().sum() > 0
    assert model.encoder[0].qkv.weight.grad.abs().sum() == 0.0
    model.zero_grad()

    with torch.no_grad():
        model.formula_head.output.weight.normal_(std=0.05)
    loss = model.formula_nll(formula, ev)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.formula_unknown.grad is not None and torch.isfinite(model.formula_unknown.grad).all()
    assert model.formula_head.output.weight.grad is not None and model.formula_head.output.weight.grad.abs().sum() > 0
    assert model.encoder[0].qkv.weight.grad is not None and model.encoder[0].qkv.weight.grad.abs().sum() > 0
    assert model.ctx_meta.weight.grad is not None and model.ctx_meta.weight.grad.abs().sum() > 0


def test_score_formulas_matches_teacher_forced_and_invariance():
    model, _ = _tiny_v5_writer(formula_head=True)
    model.eval()
    formula, ev = _fake_v5_batch(model.config, B=2)
    ev1 = {k: v[:1].clone() for k, v in ev.items() if k != "c_idx"}

    cands = torch.zeros((3, N_ELEMENTS), dtype=torch.int16)
    cands[0, :3] = torch.tensor([16, 24, 5])
    cands[1, :3] = torch.tensor([17, 20, 4])
    cands[2, :3] = torch.tensor([15, 28, 6])

    lp = model.score_formulas(cands, ev1)
    assert lp.shape == (3,) and torch.isfinite(lp).all()

    # Exact parity with manual teacher-forced FormulaHead call
    with torch.inference_mode():
        mem, mask = model.encode_blind_for_formula(cands[:1], ev1, drop_sim_slots=True)
        logits = model.formula_head(cands, mem.expand(3, -1, -1), mask.expand(3, -1))
        lp_ref = -F.cross_entropy(
            logits.float().reshape(-1, FORMULA_COUNT_CAP),
            cands.long().reshape(-1),
            reduction="none",
        ).view(3, N_ELEMENTS).sum(-1)
    assert torch.allclose(lp, lp_ref, atol=1e-5)

    # Mutating slot_kind=1 DB seed must leave score_formulas bit-exact!
    ev_mut = {k: v.clone() for k, v in ev1.items()}
    ev_mut["c_formula"][:, 1, 0] = 88
    ev_mut["p_analog"][:, :, 1, :] = 0.5
    lp_mut = model.score_formulas(cands, ev_mut)
    assert torch.allclose(lp, lp_mut, atol=1e-6)


def test_warm_start_v4_to_v5_formula_head():
    """A `formula_head=False` checkpoint (like `analog_v4_24k/best.pt`) loads cleanly into `formula_head=True`
    with only `(formula_unknown, formula_head, adduct_line)` missing, and `hidden_matrices()` includes `formula_head`."""
    m_v4, vocab = _tiny_v5_writer(formula_head=False)
    m_v5, _ = _tiny_v5_writer(formula_head=True)
    assert dataclasses.replace(m_v4.config, formula_head=True) == m_v5.config

    loaded = m_v5.load_state_dict(m_v4.state_dict(), strict=False)
    allowed = ("formula_unknown", "formula_head", "adduct_line")
    assert not loaded.unexpected_keys
    assert loaded.missing_keys and all(k.startswith(allowed) for k in loaded.missing_keys), loaded
    # NorMuon hidden_matrices includes formula_head.blocks
    hm_v4 = len(m_v4.hidden_matrices())
    hm_v5 = len(m_v5.hidden_matrices())
    assert hm_v5 > hm_v4


def test_draw_aug_cap30_slice_and_default_compat():
    # Default aug_rate=0.5 matches original 50% untouched / 50% log-uniform
    rng = np.random.default_rng(123)
    untouched = 0
    for _ in range(400):
        caps, floors, _ = draw_aug(rng, 2, cap=128, aug_rate=0.5)
        if (caps == 128).all() and (floors == 0).all():
            untouched += 1
    assert 160 <= untouched <= 240

    # aug_rate=0.65 yields ~15% hard cap=30 slice (floor=0) and ~35% untouched
    rng = np.random.default_rng(123)
    n_cap30 = n_untouched = 0
    for _ in range(1000):
        caps, floors, _ = draw_aug(rng, 2, cap=128, aug_rate=0.65)
        if (caps == 30).all() and (floors == 0).all():
            n_cap30 += 1
        elif (caps == 128).all() and (floors == 0).all():
            n_untouched += 1
    assert 115 <= n_cap30 <= 185, f"expected ~150 cap30 slices, got {n_cap30}"
    assert 300 <= n_untouched <= 400, f"expected ~350 untouched, got {n_untouched}"


def test_heavy_synth_buckets_invariants():
    from casmi.aligned.wdata import HEAVY_SYNTH_BUCKETS, SYNTH_BUCKETS
    assert len(HEAVY_SYNTH_BUCKETS) == len(SYNTH_BUCKETS) == 3
    for hb, sb in zip(HEAVY_SYNTH_BUCKETS, SYNTH_BUCKETS, strict=True):
        assert hb.length == sb.length
        assert hb.evidence == sb.evidence
        assert hb.alone == sb.alone
        assert hb.ctx_rows >= 32, f"bucket {hb} has ctx_rows={hb.ctx_rows} < 32"
    # Bucket 0: 1.0 / 1.0; Bucket 2: 0.25 / 1.75
    b2 = HEAVY_SYNTH_BUCKETS[2]
    assert np.isclose(2.0 * b2.queries / b2.evidence, 0.25)
    assert np.isclose(2.0 * b2.synth / b2.evidence, 1.75)
