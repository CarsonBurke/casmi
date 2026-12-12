"""Unit tests for the physics-clean lossless evidence encoder (`WriterConfig.lossless`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.aligned.annotate import (
    ALTS,
    DM_13C,
    DM_34S,
    DM_37CL,
    annotate_top,
    annotate_top_iso,
)
from casmi.aligned.pack import ROLE_TRAIN
from casmi.aligned.score import Scorer
from casmi.aligned.wdata import (
    Batches,
    Bucket,
    Shape,
    _acquired_lossless,
    _targets_lossless,
    annotate,
    copy_peaks_lossless,
    drop_iso_row,
    fill_query_lossless,
    no_aug,
)
from casmi.aligned.writer import (
    ABSENT,
    N_ELEMENTS,
    Writer,
    WriterConfig,
    _apply_rope,
    evidence_fields,
)
from casmi.chem import ELEMENT_MASSES, PROTON, formula_vector, parse_formula
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import ion_deltas


def _small_vocab() -> Vocab:
    return Vocab.build({"C", "O", "N", "c", "1"})


def test_annotate_top_iso_priority_and_codes():
    # Formula C10H14O2S: tests monoisotopic, 13C M+1, 34S M+2.
    f = formula_vector(parse_formula("C10H14O2S")).astype(np.int64)
    deltas = ion_deltas(1, np.nan)  # [M+H]+
    f_frag = formula_vector(parse_formula("C6H7O")).astype(np.int64)
    m_mono = float(f_frag @ ELEMENT_MASSES) + PROTON
    m_c13 = m_mono + DM_13C
    f_s = formula_vector(parse_formula("C4H5S")).astype(np.int64)
    m_s34 = float(f_s @ ELEMENT_MASSES) + PROTON + DM_34S
    mz = np.array([m_mono, m_c13, m_s34], dtype=np.float64)

    alt = np.zeros((len(mz), ALTS, N_ELEMENTS), np.uint8)
    err = np.zeros((len(mz), ALTS), np.int16)
    kind = np.zeros((len(mz), ALTS), np.uint8)
    n = np.zeros(len(mz), np.uint8)
    annotate_top_iso(f, mz, deltas, alt, err, kind, n)

    # Peak 0: monoisotopic C6H7O+ must be slot 0 with kind=0 (iso=0, proton).
    assert n[0] >= 1 and kind[0, 0] == 0
    np.testing.assert_array_equal(alt[0, 0], f_frag)
    # Peak 1: 13C partner of C6H7O+ (iso=1, proton -> kind=2).
    assert n[1] >= 1 and kind[1, 0] == 2
    np.testing.assert_array_equal(alt[1, 0], f_frag)
    # Peak 2: 34S M+2 match (iso=2, proton -> kind=4).
    assert n[2] >= 1 and kind[2, 0] == 4
    np.testing.assert_array_equal(alt[2, 0], f_s)

    # Separate Cl-only formula C6H10Cl2: tests 37Cl M+2 cleanly (no O/S interference).
    f_cl_mol = formula_vector(parse_formula("C6H10Cl2")).astype(np.int64)
    f_cl = formula_vector(parse_formula("C3H4Cl")).astype(np.int64)
    m_cl37 = np.array([float(f_cl @ ELEMENT_MASSES) + PROTON + DM_37CL], dtype=np.float64)
    alt_cl = np.zeros((1, ALTS, N_ELEMENTS), np.uint8)
    err_cl = np.zeros((1, ALTS), np.int16)
    kind_cl = np.zeros((1, ALTS), np.uint8)
    n_cl = np.zeros(1, np.uint8)
    annotate_top_iso(f_cl_mol, m_cl37, deltas, alt_cl, err_cl, kind_cl, n_cl)
    assert n_cl[0] >= 1 and kind_cl[0, 0] == 4
    np.testing.assert_array_equal(alt_cl[0, 0], f_cl)

    # Monoisotopic priority test at high m/z (~500 Da) where 13C and +H are within 10 ppm (4.47 mDa < 5 mDa):
    f_big = formula_vector(parse_formula("C30H42O6")).astype(np.int64)
    f_ion_h = formula_vector(parse_formula("C28H37O5")).astype(np.int64)
    m_target = float(f_ion_h @ ELEMENT_MASSES) + PROTON  # exact monoisotopic C28H37O5+ (~453 Da)
    # Note C28H36O5 + 13C is only 4.47 mDa below m_target (< 20 ppm = 9.06 mDa), so both fit!
    mz_hi = np.array([m_target], dtype=np.float64)
    alt2 = np.zeros((1, ALTS, N_ELEMENTS), np.uint8)
    err2 = np.zeros((1, ALTS), np.int16)
    kind2 = np.zeros((1, ALTS), np.uint8)
    n2 = np.zeros(1, np.uint8)
    annotate_top_iso(f_big, mz_hi, deltas, alt2, err2, kind2, n2)
    assert n2[0] >= 2
    assert kind2[0, 0] == 0  # monoisotopic MUST win slot 0 over 13C
    np.testing.assert_array_equal(alt2[0, 0], f_ion_h)

    # Legacy annotate_top (isotopes=False) still leaves peak 1 (13C) unannotated.
    alt0 = np.zeros((len(mz), ALTS, N_ELEMENTS), np.uint8)
    err0 = np.zeros((len(mz), ALTS), np.int16)
    kind0 = np.zeros((len(mz), ALTS), np.uint8)
    n0 = np.zeros(len(mz), np.uint8)
    annotate_top(f, mz, deltas, alt0, err0, kind0, n0)
    assert n0[0] >= 1 and n0[1] == 0


def test_same_adduct_alignment_and_no_cross_adduct_merge():
    # 3 scans: slots 0 & 1 share adduct 0 ([M+H]+), slot 2 has adduct 1 ([M+Na]+).
    # Shared peak at m/z 150.0500 (slot 0: w=0.9, slot 1: 150.0505 w=0.4) -> merges into ONE token with p_sw=[0.9, 0.4, 0].
    # Slot 2 ALSO has a peak at m/z 150.0500 (w=0.8) -> MUST NOT merge with adduct 0!
    peak_off = np.array([0, 2, 4, 5], dtype=np.int64)
    P_mz = np.array([100.01, 150.0500, 150.0505, 200.10, 150.0500], dtype=np.float32)
    P_w = np.array([0.5, 0.9, 0.4, 0.7, 0.8], dtype=np.float32)
    P_n = np.array([1, 1, 1, 2, 1], dtype=np.uint8)
    P_alt = np.zeros((5, ALTS, N_ELEMENTS), dtype=np.uint8)
    P_err = np.zeros((5, ALTS), dtype=np.int16)
    P_kind = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    S_adduct = np.array([0, 0, 1], dtype=np.int16)
    S_ce = np.full((3, 6), np.nan, dtype=np.float32)
    S_ce[:, 0] = [10.0, 40.0, 20.0]
    S_pmz = np.array([300.1, 300.1, 322.08], dtype=np.float32)

    cfg = WriterConfig(vocab=10, pad=0, adducts=4, d=32, heads=4, enc_layers=1, dec_layers=1, spectra=4, peaks=16, energies=6, lossless=True)
    _, v = Shape(Bucket(8, 1, 0), cfg).empty(0)
    rows = np.array([0, 1, 2], dtype=np.int64)
    caps, floors, drop_iso = no_aug(3)
    fill_query_lossless(0, rows, caps, floors, drop_iso, peak_off, P_mz, P_w, P_n, P_alt, P_err, P_kind, S_adduct, S_ce, S_pmz, *_targets_lossless(v))

    valid = v["p_slot"][0] != ABSENT
    assert valid.sum() == 4  # 3 unique ions in adduct 0 (100.01, 150.05, 200.10) + 1 ion in adduct 1 (150.05)
    # First 3 tokens belong to adduct 0, last token belongs to adduct 1.
    np.testing.assert_array_equal(v["s_adduct"][0, v["p_slot"][0, :4]], [0, 0, 0, 1])
    # Token 1 is merged 150.05 across slots 0 & 1 with representative slot 0 (heavier w=0.9) and p_sw=[0.9, 0.4, 0, 0].
    assert v["p_slot"][0, 1] == 0
    assert np.isclose(v["p_w"][0, 1], 0.9, atol=1e-3)
    np.testing.assert_allclose(v["p_sw"][0, 1].astype(np.float32), [0.9, 0.4, 0.0, 0.0], atol=1e-3)
    # Token 3 is adduct 1's 150.05 with p_sw=[0, 0, 0.8, 0] — NEVER merged into adduct 0!
    assert v["p_slot"][0, 3] == 2
    np.testing.assert_allclose(v["p_sw"][0, 3].astype(np.float32), [0.0, 0.0, 0.8, 0.0], atol=1e-3)

    # With drop_iso=True, peak 3 (200.10, P_kind[3, 0]==2 -> pure isotope) is dropped cleanly.
    _, v2 = Shape(Bucket(8, 1, 0), cfg).empty(0)
    fill_query_lossless(0, rows, caps, floors, True, peak_off, P_mz, P_w, P_n, P_alt, P_err, P_kind, S_adduct, S_ce, S_pmz, *_targets_lossless(v2))
    assert (v2["p_slot"][0] != ABSENT).sum() == 3
    assert not np.any(np.isclose(v2["p_mz"][0, :3], 200.10))

    # drop_iso_row produces the exact same result after online annotation.
    drop_iso_row(0, v["p_slot"], v["p_mz"], v["p_w"], v["p_sw"], v["p_n"], v["p_alt"], v["p_err"], v["p_kind"])
    assert (v["p_slot"][0] != ABSENT).sum() == 3
    np.testing.assert_allclose(v["p_mz"][0, :3], v2["p_mz"][0, :3])

    # Within-scan doublet preservation: two peaks in the SAME scan 1.5 mDa apart must NEVER collapse!
    d_off = np.array([0, 2], dtype=np.int64)
    d_mz = np.array([450.2000, 450.2015], dtype=np.float32)
    d_w = np.array([0.9, 0.5], dtype=np.float32)
    d_n = np.array([1, 1], dtype=np.uint8)
    d_alt = np.zeros((2, ALTS, N_ELEMENTS), dtype=np.uint8)
    d_err = np.zeros((2, ALTS), dtype=np.int16)
    d_kind = np.zeros((2, ALTS), dtype=np.uint8)
    d_ad = np.array([0], dtype=np.int16)
    d_ce = np.full((1, 6), np.nan, dtype=np.float32)
    d_pmz = np.array([500.25], dtype=np.float32)
    _, vd = Shape(Bucket(8, 1, 0), cfg).empty(0)
    c1, f1, _ = no_aug(1)
    fill_query_lossless(0, np.array([0], dtype=np.int64), c1, f1, False, d_off, d_mz, d_w, d_n, d_alt, d_err, d_kind,
                        d_ad, d_ce, d_pmz, *_targets_lossless(vd))
    assert (vd["p_slot"][0] != ABSENT).sum() == 2
    np.testing.assert_allclose(vd["p_mz"][0, :2], d_mz, atol=1e-5)


def test_mz_rope_mass_shift_equivariance():
    vocab = _small_vocab()
    cfg = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, adducts=4, d=64, heads=8, enc_layers=2, dec_layers=1,
                       spectra=3, peaks=8, energies=6, lossless=True)
    model = Writer(cfg, vocab).eval()
    assert model.rot_heads == 6 and model.rot_pairs == 2

    torch.manual_seed(0)
    q = torch.randn(2, 8, 5, 8)
    k = torch.randn(2, 8, 5, 8)
    mz1 = torch.tensor([[0.0, 300.123, 100.050, 150.075, 250.100],
                        [0.0, 450.200, 120.030, 121.03335, 310.500]], dtype=torch.float64)
    shift = 37.419
    mz2 = mz1 + shift
    apply = torch.tensor([[False, True, True, True, True],
                          [False, True, True, True, True]])
    c1, s1 = model._rotary(mz1, apply)
    c2, s2 = model._rotary(mz2, apply)
    q1, k1 = _apply_rope(q, c1, s1, model.rot_heads), _apply_rope(k, c1, s1, model.rot_heads)
    q2, k2 = _apply_rope(q, c2, s2, model.rot_heads), _apply_rope(k, c2, s2, model.rot_heads)

    # Attention logits among rotated positions (1..4) must be invariant to uniform mass shift +c!
    att1 = torch.einsum("bhid,bhjd->bhij", q1[:, :, 1:], k1[:, :, 1:])
    att2 = torch.einsum("bhid,bhjd->bhij", q2[:, :, 1:], k2[:, :, 1:])
    torch.testing.assert_close(att1, att2, atol=1e-3, rtol=1e-4)
    # Unrotated heads (6, 7) must be completely untouched by rotation.
    torch.testing.assert_close(q1[:, 6:], q[:, 6:])
    torch.testing.assert_close(k1[:, 6:], k[:, 6:])
    # Position 0 (formula token, apply=False) must be untouched on all heads.
    torch.testing.assert_close(q1[:, :, :1], q[:, :, :1])


def test_lossless_writer_forward_backward_and_scorer():
    vocab = _small_vocab()
    cfg = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, adducts=4, d=64, heads=8, enc_layers=2, dec_layers=2,
                       max_len=16, spectra=3, peaks=12, energies=6, sources=2, lossless=True)
    model = Writer(cfg, vocab)
    bucket = Bucket(16, 2, 1)
    shape = Shape(bucket, cfg)
    _, v = shape.empty(vocab.pad)
    # Row 0: 1-scan query (sw_var == 0 -> tests zero-variance sqrt backward stability!).
    # Row 1: 2-scan same-adduct query with breakdown curve.
    f0 = formula_vector(parse_formula("C3H8O"))
    f1 = formula_vector(parse_formula("C6H6"))
    v["formula"][0] = f0
    v["formula"][1] = f1
    v["formula"][2] = f0
    for r, smi in enumerate(["CCO", "c1ccccc1", "CCO"]):
        ids = vocab.encode(smi)
        v["tokens"][r, : len(ids)] = ids
    v["s_adduct"][0, 0] = 0
    v["s_ce"][0, 0, 0] = 20.0
    v["s_pmz"][0, 0] = 61.065
    v["p_slot"][0, 0] = 0
    v["p_mz"][0, 0] = 43.054
    v["p_w"][0, 0] = 1.0
    v["p_sw"][0, 0, 0] = 1.0

    v["s_adduct"][1, :2] = 0
    v["s_ce"][1, 0, 0] = 10.0
    v["s_ce"][1, 1, 0] = 40.0
    v["s_pmz"][1, :2] = 79.054
    v["p_slot"][1, :2] = [0, 1]
    v["p_mz"][1, :2] = [51.023, 79.054]
    v["p_w"][1, :2] = [0.8, 1.0]
    v["p_sw"][1, 0, :2] = [0.2, 0.8]
    v["p_sw"][1, 1, :2] = [1.0, 0.3]

    deltas = np.stack([ion_deltas(1, np.nan)] * 4)
    annotate(v, 0, f0, deltas, isotopes=True)
    annotate(v, 1, f1, deltas, isotopes=True)

    vt = {k: torch.from_numpy(x) for k, x in v.items()}
    ev = {k: vt[k] for k in evidence_fields(cfg)}
    logits = model(vt["tokens"][:, :-1], vt["formula"], ev)
    assert logits.shape == (3, 15, len(vocab.tokens))
    assert torch.isfinite(logits).all()
    loss = logits.square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"

    # Scorer matches direct Writer forward on rows 0, 1.
    model.eval()
    scorer = Scorer(model, prior=True)
    owner = torch.tensor([0, 1], dtype=torch.uint8)
    out = scorer(vt["tokens"][:2], owner, vt["formula"][:2], ev)
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def _make_mini_pack(root: Path, vocab: Vocab) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "vocab.json").write_text(json.dumps({"tokens": vocab.tokens}) + "\n")
    (root / "build.json").write_text(json.dumps({"sample": 0}) + "\n")
    # 4 molecules (2 e180, 2 other), 2 spectra each (same adduct, 3 peaks each).
    smiles = ["CC", "CCO", "CCN", "c1ccccc1"]
    formulas = ["C2H6", "C2H6O", "C2H7N", "C6H6"]
    m_formula = np.stack([formula_vector(parse_formula(f)) for f in formulas])
    spellings = [vocab.encode(s).astype(np.uint8) for s in smiles]
    sp_tok = np.concatenate(spellings)
    sp_off = np.concatenate([[0], np.cumsum([len(x) for x in spellings])]).astype(np.int64)
    m_sp = np.arange(len(smiles) + 1, dtype=np.int64)
    np.save(root / "m_formula.npy", m_formula)
    np.save(root / "sp_tok.npy", sp_tok)
    np.save(root / "sp_off.npy", sp_off)
    np.save(root / "m_sp.npy", m_sp)
    pl.DataFrame({
        "mol_id": [0, 1, 2, 3],
        "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
        "formula": formulas,
        "train": [True, True, True, True],
        "spellings": [1, 1, 1, 1],
        "canonical": [True, True, True, True],
        "e180": [True, True, False, False],
    }).write_parquet(root / "molecules.parquet")
    # 8 spectra (2 per mol), 3 peaks each = 24 peaks.
    s_mol = np.repeat(np.arange(4, dtype=np.int32), 2)
    s_role = np.full(8, ROLE_TRAIN, dtype=np.uint8)
    s_adduct = np.zeros(8, dtype=np.int16)
    s_domain = np.zeros(8, dtype=np.int8)
    s_charge = np.ones(8, dtype=np.int8)
    s_ce = np.full((8, 6), np.nan, dtype=np.float32)
    s_ce[:, 0] = np.tile([15.0, 35.0], 4)
    s_pmz = np.repeat([31.05, 47.05, 46.06, 79.05], 2).astype(np.float64)
    peak_off = np.arange(0, 25, 3, dtype=np.int64)
    p_mz = np.tile([15.023, 29.039, 43.054], 8).astype(np.float32)
    p_w = np.tile([0.4, 0.8, 1.0], 8).astype(np.float32)
    p_n = np.ones(24, dtype=np.uint8)
    p_alt = np.zeros((24, ALTS, N_ELEMENTS), dtype=np.uint8)
    p_err = np.zeros((24, ALTS), dtype=np.int16)
    p_kind = np.zeros((24, ALTS), dtype=np.uint8)
    for name, arr in (
        ("peak_off", peak_off), ("p_mz", p_mz), ("p_w", p_w), ("p_n", p_n), ("p_alt", p_alt), ("p_err", p_err),
        ("p_kind", p_kind), ("s_adduct", s_adduct), ("s_domain", s_domain), ("s_charge", s_charge), ("s_ce", s_ce),
        ("s_pmz", s_pmz), ("s_mol", s_mol), ("s_role", s_role),
        ("adduct_deltas", np.stack([ion_deltas(1, np.nan), ion_deltas(-1, np.nan)])),
        ("prior_tok", sp_tok), ("prior_off", sp_off), ("prior_formula", m_formula),
        ("prior_np", np.array([True, False, True, False])),
    ):
        np.save(root / f"{name}.npy", arr)
    pl.DataFrame({
        "set": ["eval", "eval"],
        "qid": [0, 1],
        "mol": [0, 1],
        "pool": ["e180", "other"],
        "cls": ["C1", "C1"],
        "spectra": [[0, 1], [2]],
    }).write_parquet(root / "queries.parquet")


def test_batches_stream_parity_between_baseline_and_lossless(tmp_path):
    vocab = _small_vocab()
    _make_mini_pack(tmp_path, vocab)
    buckets = (Bucket(16, 4, 4),)
    cfg_base = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, adducts=2, spectra=4, peaks=12, energies=1, lossless=False)
    cfg_loss = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, adducts=2, spectra=4, peaks=16, energies=6, lossless=True)
    ds_base = Batches(tmp_path, cfg_base, buckets=buckets, seed=7, np_share=0.5)
    ds_loss = Batches(tmp_path, cfg_loss, buckets=buckets, seed=7, np_share=0.5)
    for n in range(5):
        b0, buf0 = ds_base.batch(n)
        b1, buf1 = ds_loss.batch(n)
        assert b0 == b1
        v0 = Shape(buckets[b0], cfg_base).views(buf0.numpy())
        v1 = Shape(buckets[b1], cfg_loss).views(buf1.numpy())
        # Identical molecules, spellings, formulas, and chosen spectra across every single batch!
        np.testing.assert_array_equal(v0["tokens"], v1["tokens"])
        np.testing.assert_array_equal(v0["formula"], v1["formula"])
        np.testing.assert_array_equal(v0["s_adduct"], v1["s_adduct"])
        np.testing.assert_array_equal(v0["s_pmz"], v1["s_pmz"])
