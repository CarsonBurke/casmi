"""Unit tests for Stage 2 `writer-analog`: carrier-class ModiFinder alignment, zero-init/blind invariance,
packed active-row context forward/backward, and incremental `GuidedDecodeWorkspace` parity."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F

from casmi.aligned.analog_store import (
    N_CARRIERS,
    calc_carrier_cos,
    carrier_of_adduct,
    fill_decoy_absent,
    fill_peak_analog,
)
from casmi.aligned.preference import QueryEncoder
from casmi.aligned.writer import ABSENT, N_ELEMENTS, Writer, WriterConfig, c_feat_dim
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import Vocab


def _tiny_analog_writer(context: int = 3):
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")", "1", "="))
    cfg = WriterConfig(
        vocab=len(vocab.tokens), pad=0, adducts=8, d=32, heads=4, enc_layers=2, dec_layers=4,
        ffn_mult=2, max_len=20, spectra=3, peaks=10, alts=2, d_alt=16, mass_bands=8,
        sources=2, energies=2, lossless=True, context=context, context_layers=2,
    )
    torch.manual_seed(0)
    return Writer(cfg, vocab).eval(), vocab


def _fake_evidence(cfg: WriterConfig, B: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ev = {
        "source": torch.zeros(B, dtype=torch.uint8),
        "s_adduct": torch.tensor([[0, 1, -1]] * B, dtype=torch.int16),
        "s_ce": torch.tensor([[[20.0, 40.0], [30.0, float("nan")], [float("nan"), float("nan")]]] * B),
        "s_pmz": torch.tensor([[301.1, 323.08, 0.0]] * B),
        "p_slot": torch.tensor([[0, 0, 1, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT, ABSENT]] * B, dtype=torch.uint8),
        "p_mz": torch.tensor([[120.05, 180.08, 202.06, 0, 0, 0, 0, 0, 0, 0]] * B),
        "p_w": torch.tensor([[0.9, 0.5, 0.7, 0, 0, 0, 0, 0, 0, 0]] * B),
        "p_sw": torch.zeros(B, cfg.peaks, cfg.spectra),
        "p_n": torch.zeros(B, cfg.peaks, dtype=torch.uint8),
        "p_alt": torch.zeros(B, cfg.peaks, cfg.alts, N_ELEMENTS, dtype=torch.uint8),
        "p_err": torch.zeros(B, cfg.peaks, cfg.alts, dtype=torch.int16),
        "p_kind": torch.zeros(B, cfg.peaks, cfg.alts, dtype=torch.uint8),
    }
    ev["p_sw"][:, 0, 0] = 0.9
    ev["p_sw"][:, 1, 0] = 0.5
    ev["p_sw"][:, 2, 1] = 0.7
    formula = torch.zeros(B, N_ELEMENTS, dtype=torch.int16)
    formula[:, 0] = 10  # C10
    formula[:, 1] = 14  # H14
    formula[:, 2] = 2   # O2
    return formula, ev


def test_carrier_class_modifinder_exact_and_isobaric():
    assert carrier_of_adduct("[M+H]+") == 0
    assert carrier_of_adduct("[M+NH4]+") == 0
    assert carrier_of_adduct("[M+Na]+") == 1
    assert carrier_of_adduct("[M+K]+") == 2
    assert carrier_of_adduct("[M-H]-") == 3
    assert carrier_of_adduct("[M+CH2O2-H]-") == 3

    # Query has 3 peaks: slot 0 = pos_H (adduct 0), slot 1 = pos_Na (adduct 1).
    # Analog 0 (mol 0): delta_M = +14.01565 (+CH2) -> peak 0 direct match in pos_H, peak 1 shifted match in pos_H,
    # peak 2 is in pos_Na where analog 0 has NO pos_Na peaks (must NOT cross-match pos_H!).
    # Analog 1 (mol 1): isobaric delta_M = +0.03639 (CH4 <-> O) -> shift match MUST fire!
    adduct_carrier = np.array([0, 1], dtype=np.int8)
    s_adduct = np.array([[0, 1]], dtype=np.int16)
    p_slot = np.array([[0, 0, 1]], dtype=np.uint8)
    p_mz = np.array([[150.050, 214.11565, 150.050]], dtype=np.float32)
    p_w = np.array([[0.6, 0.4, 0.5]], dtype=np.float32)

    # Analog 0 (pos_H: 150.051, 200.100; pos_Na: empty)
    # Analog 1 (pos_H: 214.07926 = 214.11565 - 0.03639)
    cc_off = np.zeros(2 * N_CARRIERS + 1, dtype=np.int64)
    cc_off[1] = 2  # mol 0 pos_H has 2 peaks
    cc_off[2:] = 2
    cc_off[1 * N_CARRIERS + 1 :] = 3  # mol 1 pos_H has 1 peak
    cc_mz = np.array([150.051, 200.100, 214.07926], dtype=np.float32)
    cc_w = np.array([0.8, 0.9, 0.7], dtype=np.float32)

    out_pa = np.zeros((1, 3, 2, 4), dtype=np.float32)
    out_fr = np.zeros((1, 2, 2), dtype=np.float32)
    fill_peak_analog(
        0, 0, 3, p_slot, p_mz, p_w, s_adduct, adduct_carrier,
        314.01565, np.array([0, 1], dtype=np.int64), np.array([300.0, 313.97926], dtype=np.float64),
        cc_off, cc_mz, cc_w, out_pa, out_fr,
    )
    # Analog 0: peak 0 direct match (pos_H)
    assert np.isclose(out_pa[0, 0, 0, 0], 0.8)
    assert abs(out_pa[0, 0, 0, 1]) < 0.3
    # Analog 0: peak 1 shifted match (214.11565 - 14.01565 = 200.100)
    assert np.isclose(out_pa[0, 1, 0, 2], 0.9)
    # Analog 0: peak 2 is pos_Na -> MUST NOT match mol 0's pos_H peak at 150.051!
    assert out_pa[0, 2, 0, 0] == 0.0 and out_pa[0, 2, 0, 2] == 0.0
    # Analog 1: isobaric 36.39 mDa shift MUST fire on peak 1!
    assert np.isclose(out_pa[0, 1, 1, 2], 0.7)
    assert abs(out_pa[0, 1, 1, 3]) < 0.1
    assert np.isclose(out_fr[0, 0, 0], 0.6 / 1.5, atol=1e-4)
    assert np.isclose(out_fr[0, 0, 1], 0.4 / 1.5, atol=1e-4)


def test_analog_zero_init_blind_identity_and_active_slice_isolation():
    model, vocab = _tiny_analog_writer(context=3)
    cfg = model.config
    B = 4  # 2 queries + 2 alone
    formula, ev = _fake_evidence(cfg, 2)
    formula_all = torch.cat([formula, formula], 0)
    tokens = torch.tensor([[1, 3, 3, 4, 2, 0, 0, 0]] * B)

    # At init (zero-init peak_analog_out & ctx_attn.out), logits WITH analogs MUST equal logits WITHOUT analogs!
    with torch.inference_mode():
        logits_blind = model(tokens[:, :-1], formula_all, ev)

        ctx_ev = dict(ev)
        ctx_ev["c_idx"] = torch.tensor([0], dtype=torch.long)  # only row 0 active!
        ctx_ev["p_analog"] = torch.randn(1, cfg.peaks, cfg.context, 4).abs()
        ctx_ev["c_tok"] = torch.tensor([[[1, 3, 4, 2, 0, 0], [1, 3, 5, 2, 0, 0], [0, 0, 0, 0, 0, 0]]], dtype=torch.uint8)
        ctx_ev["c_formula"] = formula[:1, None, :].expand(1, cfg.context, -1).clone()
        ctx_ev["c_feat"] = torch.tensor([[[0.7, 0.5, 0.4, 0.3], [0.4, 0.2, 0.1, 0.2], [0.0, 0.0, 0.0, 0.0]]])
        logits_ctx_init = model(tokens[:, :-1], formula_all, ctx_ev)
        assert torch.allclose(logits_blind, logits_ctx_init, atol=1e-5)

        # Now perturb zero-init output weights -> row 0 changes, rows 1, 2, 3 remain BIT-IDENTICAL to blind!
        for attn in model.ctx_attn:
            attn.out.weight.normal_(0, 0.05)
        model.peak_analog_out.weight.normal_(0, 0.05)
        logits_ctx_on = model(tokens[:, :-1], formula_all, ctx_ev)
        assert not torch.allclose(logits_ctx_on[0], logits_blind[0], atol=1e-4)
        assert torch.allclose(logits_ctx_on[1:], logits_blind[1:], atol=1e-5)

        # With all-pad c_tok (k=0) even with non-zero weights, row 0 equals blind with zero NaNs!
        ctx_empty = dict(ctx_ev)
        ctx_empty["c_tok"] = torch.zeros_like(ctx_ev["c_tok"])
        ctx_empty["p_analog"] = torch.zeros_like(ctx_ev["p_analog"])
        logits_k0 = model(tokens[:, :-1], formula_all, ctx_empty)
        assert torch.isfinite(logits_k0).all()
        assert torch.allclose(logits_k0, logits_blind, atol=1e-5)


def test_analog_guided_decode_matches_teacher_forcing():
    model, vocab = _tiny_analog_writer(context=2)
    # Enable non-zero context weights to prove incremental step uses ctx_attn identically to decode!
    with torch.no_grad():
        for attn in model.ctx_attn:
            attn.out.weight.normal_(0, 0.1)
        model.peak_analog_out.weight.normal_(0, 0.1)

    cfg = model.config
    formula, ev = _fake_evidence(cfg, 1)
    c_tok = torch.tensor([[[1, 3, 5, 2, 0, 0], [1, 3, 4, 2, 0, 0]]], dtype=torch.uint8)
    p_analog = torch.rand(1, cfg.peaks, cfg.context, 4)
    c_formula = formula[:, None, :].expand(1, cfg.context, -1).clone()
    c_feat = torch.tensor([[[0.8, 0.6, 0.5, 0.4], [0.3, 0.2, 0.1, 0.1]]])

    with torch.inference_mode():
        c_present = (c_tok != cfg.pad).any(-1)
        mc, mkc = model.encode(formula, **ev, p_analog=p_analog, c_present=c_present)
        ctx_mem, ctx_mask = model.encode_context(formula, mc[:, 1 + cfg.spectra :], c_tok, c_formula, c_feat, p_analog)
        mp, mkp = model.encode_formula(formula)

        gws = GuidedDecodeWorkspace(
            model, vocab, mc, mkc, mp, mkp, model.token_atoms,
            width=4, length=cfg.max_len, guidance=0.5, ctx_mem=ctx_mem, ctx_mask=ctx_mask,
        )
        heavy = torch.zeros(1, model.token_atoms.shape[-1])
        heavy[0, 0] = 2.0  # C2
        gws.rng.manual_seed(7)
        gws.reset(heavy)
        for _ in range(5):
            gws._body()

        # Verify exact parity with teacher-forced Writer.decode on the sampled prefix!
        ids = gws.ids[:, :6]
        rem = heavy.expand(4, -1)[:, None, :] - model.token_atoms[ids[:, :-1]].cumsum(1)
        # Note: Writer.decode expects remaining AFTER each input token (`tokens` includes BOS at 0, atoms[BOS]=0).
        logits_c = model.decode(ids[:, :-1], rem, mc.expand(4, -1, -1), mkc.expand(4, -1),
                                ctx_mem, ctx_mask, None, torch.zeros(4, dtype=torch.long))
        logits_p = model.decode(ids[:, :-1], rem, mp.expand(4, -1, -1), mkp.expand(4, -1))
        sc_ref = torch.zeros(4)
        sp_ref = torch.zeros(4)
        done = torch.zeros(4, dtype=torch.bool)
        for t in range(5):
            r_t = rem[:, t]
            allowed = (model.token_atoms[None] <= r_t[:, None]).all(-1)
            allowed[:, vocab.pad] = False
            allowed[:, vocab.bos] = False
            allowed[:, vocab.eos] = (r_t == 0).all(-1)
            inv = ~allowed | done[:, None]
            lc = logits_c[:, t].float().masked_fill(inv, -torch.inf)
            lp = logits_p[:, t].float().masked_fill(inv, -torch.inf)
            lc[:, vocab.eos] = torch.where(done, 0.0, lc[:, vocab.eos])
            lp[:, vocab.eos] = torch.where(done, 0.0, lp[:, vocab.eos])
            nxt = ids[:, t + 1]
            sc_ref += F.log_softmax(lc, -1).gather(1, nxt[:, None])[:, 0]
            sp_ref += F.log_softmax(lp, -1).gather(1, nxt[:, None])[:, 0]
            done = done | (nxt == vocab.eos)
        assert torch.allclose(gws.score_cond, sc_ref, atol=1e-4)
        assert torch.allclose(gws.score_prior, sp_ref, atol=1e-4)



def test_all_pad_context_equals_blind_bit_exact():
    """An all-pad context row (`c_tok == pad`, `p_analog == 0`) must match `p_analog=None` (`blind`) bit-for-bit,
    even after `peak_analog_out.bias` and `ctx_attn.out` become non-zero during training."""
    model, vocab = _tiny_analog_writer(context=2)
    cfg = model.config
    # Populate non-zero weights/biases in both Channel A and Channel B to catch any unmasked bias leak!
    torch.manual_seed(7)
    with torch.no_grad():
        model.peak_analog_out.weight.normal_(std=0.2)
        model.peak_analog_out.bias.normal_(std=0.5)
        for attn in model.ctx_attn:
            attn.out.weight.normal_(std=0.2)
            attn.out.bias.normal_(std=0.5)
    formula, ev = _fake_evidence(cfg, 2)
    tok = torch.full((2, 6), vocab.pad, dtype=torch.long)
    tok[:, 0] = vocab.bos
    tok[:, 1:4] = 3
    tok[:, 4] = vocab.eos
    ev_pad = {
        **ev,
        "c_idx": torch.arange(2, dtype=torch.long),
        "c_tok": torch.full((2, cfg.context, 8), vocab.pad, dtype=torch.uint8),
        "c_formula": torch.zeros(2, cfg.context, N_ELEMENTS, dtype=torch.int16),
        "c_feat": torch.zeros(2, cfg.context, 4, dtype=torch.float32),
        "p_analog": torch.zeros(2, cfg.peaks, cfg.context, 4, dtype=torch.float32),
    }
    with torch.no_grad():
        out_blind = model(tok[:, :-1], formula, ev)
        out_pad = model(tok[:, :-1], formula, ev_pad)
    assert torch.equal(out_pad, out_blind), f"all-pad context leaked bias: max_abs={(out_pad - out_blind).abs().max().item()}"


def test_kinetic_forward_wrapper_padding_slot_isolation():
    """Padding fragment slots (`frag_base == 0`, `frag_formula == 0`) must map to sentinel `U` in `RowHead`
    so mutating padding slots leaves formula 0's kinetic logits bit-exact."""
    from casmi.omni.model import OmniModel
    from casmi.spectra import AdductVocab
    from scripts.aligned.build_synth_v4_clean import KineticForwardWrapper
    from scripts.omni_np.v4_likelihood import precursor_model

    adducts = AdductVocab(("[M+H]+", "[M-H]-"))
    cfg = precursor_model(adducts.names, "native")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, d_model=32, n_heads=2, n_layers=1), d_row=32)
    net = OmniModel(cfg).eval()
    torch.manual_seed(11)
    with torch.no_grad():
        net.structure.rows.out.weight.normal_(std=0.2)
        net.structure.rows.out.bias.normal_(std=0.1)
    wrapper = KineticForwardWrapper(net, adducts, with_isotopes=False).eval()

    # Verify the sentinel-masking invariant directly on RowHead with synthetic padded slots.
    U, slots, d = 4, 8, 32
    frag = torch.randn(slots, d)
    glob = torch.randn(2, d)
    fv = torch.zeros(U, N_ELEMENTS, dtype=torch.int16)
    fv[:, 0] = torch.tensor([6, 4, 3, 2])
    fv[:, 1] = torch.tensor([6, 4, 4, 2])
    frag_base = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.int32)
    frag_formula = torch.tensor([0, 1, 2, 0, 0, 0, 0, 0], dtype=torch.int32)
    formula_mol = torch.tensor([0, 0, 1, 1], dtype=torch.int32)

    s_idx = {
        "slot_formula": torch.where(frag_base > 0, frag_formula.long(), U),
        "formula_mol": formula_mol.long(),
    }
    b = {"formula_vec": fv}
    with torch.no_grad():
        t1, _ = wrapper.rows_head(frag, glob, b, s_idx)
        frag2 = frag.clone()
        frag2[3:] = 99.0  # drastically perturb padding slots
        t2, _ = wrapper.rows_head(frag2, glob, b, s_idx)
    assert torch.equal(t1, t2), f"padding slots leaked into formula 0: max_abs={(t1 - t2).abs().max().item()}"


def test_fill_decoy_absent_exact_and_carrier_isolation():
    """`fill_decoy_absent` measures contradicted analog/seed peak weight strictly inside acquired query carriers."""
    adduct_carrier = np.array([0, 3], dtype=np.int8)  # 0: pos_H, 1: neg_H
    s_adduct = np.array([[0]], dtype=np.int16)  # query only has pos_H!
    p_slot = np.array([[0, 0]], dtype=np.uint8)
    p_mz = np.array([[150.050, 214.11565]], dtype=np.float32)
    p_w = np.array([[0.8, 0.6]], dtype=np.float32)

    # Analog 0 (dm = +14.01565): pos_H peaks [150.051 (direct hit, w=0.5), 200.100 (shifted hit, w=0.3), 250.000 (absent, w=0.2)];
    # neg_H peak [180.000 (w=1.0)] MUST be ignored because query has no neg_H spectrum!
    # Analog 1 (dm = 0.0, same-formula DB seed): pos_H peaks [150.050 (hit, w=0.4), 199.000 (absent, w=0.6)].
    cc_off = np.zeros(2 * N_CARRIERS + 1, dtype=np.int64)
    cc_off[1:4] = 3  # mol 0 pos_H: 0..3
    cc_off[4] = 4    # mol 0 neg_H: 3..4
    cc_off[5:] = 6   # mol 1 pos_H: 4..6
    cc_mz = np.array([150.051, 200.100, 250.000, 180.000, 150.050, 199.000], dtype=np.float32)
    cc_w = np.array([0.5, 0.3, 0.2, 1.0, 0.4, 0.6], dtype=np.float32)

    out_abs = np.zeros((1, 2), dtype=np.float32)
    fill_decoy_absent(
        0, 0, 2, p_slot, p_mz, s_adduct, adduct_carrier,
        314.01565, np.array([0, 1], dtype=np.int64), np.array([300.0, 314.01565], dtype=np.float64),
        cc_off, cc_mz, cc_w, out_abs,
    )
    assert np.isclose(out_abs[0, 0], 0.2 / (0.5 + 0.3 + 0.2), atol=1e-4)
    assert np.isclose(out_abs[0, 1], 0.6 / (0.4 + 0.6), atol=1e-4)
    # Exact carrier cosine for mol 1 (same-formula seed): only 150.050 matches (0.8 * 0.4) / sqrt((0.8^2+0.6^2)*(0.4^2+0.6^2))
    c1 = calc_carrier_cos(0, 2, p_slot, p_mz, p_w, s_adduct, adduct_carrier, 1, cc_off, cc_mz, cc_w)
    expected_c1 = (0.8 * 0.4) / np.sqrt((0.8**2 + 0.6**2) * (0.4**2 + 0.6**2))
    assert np.isclose(c1, expected_c1, atol=1e-4)


def test_context_v2_all_pad_unexplained_pool_and_slot_kind():
    """Verify `context_v2=True`: (1) all-pad == blind bit-exact with non-zero weights/biases,
    (2) `ctx_unexplained` responds to unexplained query peaks even at `dm = 0`,
    (3) `slot_kind` 0 vs 1 differentiates measured analogs from simulated DB seeds,
    (4) omitting `p_w` raises ValueError."""
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")", "1", "="))
    cfg = WriterConfig(
        vocab=len(vocab.tokens), pad=0, adducts=8, d=32, heads=4, enc_layers=2, dec_layers=4,
        ffn_mult=2, max_len=20, spectra=3, peaks=10, alts=2, d_alt=16, mass_bands=8,
        sources=2, energies=2, lossless=True, context=2, context_layers=2, context_v2=True,
    )
    assert c_feat_dim(cfg) == 6
    torch.manual_seed(13)
    model = Writer(cfg, vocab).eval()
    with torch.no_grad():
        model.peak_analog_out.weight.normal_(std=0.2)
        model.peak_analog_out.bias.normal_(std=0.4)
        model.ctx_unexplained.weight.normal_(std=0.2)
        model.ctx_unexplained.bias.normal_(std=0.3)
        for attn in model.ctx_attn:
            attn.out.weight.normal_(std=0.2)
            attn.out.bias.normal_(std=0.4)

    formula, ev = _fake_evidence(cfg, 2)
    tok = torch.full((2, 6), vocab.pad, dtype=torch.long)
    tok[:, 0] = vocab.bos
    tok[:, 1:4] = 3
    tok[:, 4] = vocab.eos

    # 1. All-pad == blind bit-exact
    ev_pad = {
        **ev,
        "c_idx": torch.arange(2, dtype=torch.long),
        "c_tok": torch.full((2, cfg.context, 8), vocab.pad, dtype=torch.uint8),
        "c_formula": torch.zeros(2, cfg.context, N_ELEMENTS, dtype=torch.int16),
        "c_feat": torch.zeros(2, cfg.context, 6, dtype=torch.float32),
        "p_analog": torch.zeros(2, cfg.peaks, cfg.context, 4, dtype=torch.float32),
    }
    with torch.no_grad():
        out_blind = model(tok[:, :-1], formula, ev)
        out_pad = model(tok[:, :-1], formula, ev_pad)
    assert torch.equal(out_pad, out_blind), f"context_v2 all-pad leaked: {(out_pad - out_blind).abs().max().item()}"

    # 2. Unexplained peak pooling responds to peak 1 (dw=0, sw=0, p_w=0.5) even at dm=0
    c_tok = torch.tensor([[[1, 3, 4, 2, 0, 0], [0, 0, 0, 0, 0, 0]]], dtype=torch.uint8)
    c_f = formula[:1, None, :].expand(1, cfg.context, -1).clone()  # dm = 0!
    p_an = torch.zeros(1, cfg.peaks, cfg.context, 4)
    p_an[0, 0, 0, 0] = 0.9  # peak 0 explained directly; peaks 1 & 2 unexplained!
    c_feat_m = torch.tensor([[[0.6, 0.6, 0.4, 0.0, 0.3, 0.0], [0.0] * 6]])
    c_feat_db = c_feat_m.clone()
    c_feat_db[0, 0, 5] = 1.0  # flip slot_kind: measured (0) -> sim_db_seed (1)
    mp = torch.randn(1, cfg.peaks, cfg.d)
    mp_mod = mp.clone()
    mp_mod[0, 1] += 2.0  # perturb unexplained peak 1 only

    with torch.no_grad():
        cm_a, _ = model.encode_context(formula[:1], mp, c_tok, c_f, c_feat_m, p_an, p_w=ev["p_w"][:1])
        cm_b, _ = model.encode_context(formula[:1], mp_mod, c_tok, c_f, c_feat_m, p_an, p_w=ev["p_w"][:1])
        cm_db, _ = model.encode_context(formula[:1], mp, c_tok, c_f, c_feat_db, p_an, p_w=ev["p_w"][:1])
    assert not torch.allclose(cm_a, cm_b, atol=1e-4), "ctx_unexplained failed to respond to unexplained peak!"
    assert not torch.allclose(cm_a, cm_db, atol=1e-4), "slot_kind failed to separate measured vs sim DB seed!"

    evidence = {name: tensor[:1] for name, tensor in ev.items()}
    with torch.no_grad():
        memory, _, context, mask = QueryEncoder(model)(
            formula[:1], evidence | {"c_tok": c_tok, "c_formula": c_f, "c_feat": c_feat_m, "p_analog": p_an},
        )
        expected, expected_mask = model.encode_context(
            formula[:1], memory[:, 1 + cfg.spectra:], c_tok, c_f, c_feat_m, p_an, p_w=evidence["p_w"],
        )
    assert torch.equal(context, expected) and torch.equal(mask, expected_mask)

    # 3. Missing p_w must raise ValueError
    try:
        model.encode_context(formula[:1], mp, c_tok, c_f, c_feat_m, p_an)
    except ValueError:
        pass
    else:
        raise AssertionError("context_v2 encode_context must require p_w")
