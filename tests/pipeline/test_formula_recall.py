"""Unit tests for casmi.v8_unify.formula_recall."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.formula_recall import (
    _softmax_logp,
    fuse_formula_menu,
    select_shelf_with_quotas,
    select_window_rescue_formulas,
)


def test_softmax_logp_stability():
    probs = _softmax_logp(np.array([-1000.0, -1001.0, -1002.0]))
    assert np.isfinite(probs).all()
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    assert probs[0] > probs[1] > probs[2]
    assert len(_softmax_logp(np.array([]))) == 0


def test_select_window_rescue_formulas_filters_existing_and_prob():
    fh_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "formula": ["C10H12O2", "C11H14O", "C9H10O3", "C20H30O2", "C19H28O3"],
            "fh_logp": [-1.0, -2.0, -6.0, -0.5, -3.0],
            "fh_prob": [0.72, 0.27, 0.005, 0.92, 0.08],
            "fh_rank": [1, 2, 3, 1, 2],
        }
    )
    existing = pl.DataFrame({"qid": [1, 2], "formula": ["C10H12O2", "C19H28O3"]})
    rescued = select_window_rescue_formulas(fh_df, existing, top_k=3, min_prob=0.01)
    assert rescued.select(["qid", "formula"]).rows() == [
        (1, "C11H14O"),
        (2, "C20H30O2"),
    ]


def test_fuse_formula_menu_modes():
    s1 = ["F1", "F2", "F3", "F4"]
    fh = ["F5", "F2", "F6"]
    assert fuse_formula_menu(s1, fh, mode="slot3", k=5) == ["F1", "F2", "F5", "F3", "F4"]
    assert fuse_formula_menu(s1, fh, mode="slot2", k=4) == ["F1", "F5", "F2", "F3"]
    assert fuse_formula_menu(s1, fh, mode="s1_only", k=3) == ["F1", "F2", "F3"]
    assert fuse_formula_menu(s1, fh, mode="fh_only", k=2) == ["F5", "F2"]
    rrf = fuse_formula_menu(s1, fh, mode="rrf", k=4)
    assert rrf[0] == "F2"  # top-2 in both -> highest RRF
    with pytest.raises(ValueError, match="Unknown formula fusion mode"):
        fuse_formula_menu(s1, fh, mode="bogus")


def test_select_shelf_with_quotas_rescues_spectral_and_formula():
    # Query 1: 6 candidates; C4 has low Stage-1 score (-5) but highest spectral score (10)
    # C5/C6 have formula F_FH (FH top-1) with low Stage-1 score (-6, -7)
    wide = pl.DataFrame(
        {
            "qid": [1] * 6,
            "ik14": ["C1", "C2", "C3", "C4", "C5", "C6"],
            "formula": ["F1", "F1", "F1", "F1", "F_FH", "F_FH"],
            "score": [5.0, 4.0, 3.0, -5.0, -6.0, -7.0],
            "inv_max": [1.0, 0.9, 0.8, 10.0, 2.0, 1.5],
        }
    )
    fh = pl.DataFrame({"qid": [1], "formula": ["F_FH"], "fh_rank": [1]})

    # Baseline top-4 misses C4 and C5
    base = select_shelf_with_quotas(wide, top_k=4)
    assert set(base["ik14"].to_list()) == {"C1", "C2", "C3", "C4"}

    # With spectral_quota=1 and fh_quota_per_formula=1 on top_k=4:
    # primary gets 2 (C1, C2), spectral quota gets 1 (C4), FH quota gets 1 (C5) -> total 4 unique
    rescued = select_shelf_with_quotas(
        wide,
        top_k=4,
        spectral_col="inv_max",
        spectral_quota=1,
        fh_df=fh,
        fh_top_k=1,
        fh_quota_per_formula=1,
    )
    assert rescued.height == 4
    assert set(rescued["ik14"].to_list()) == {"C1", "C2", "C4", "C5"}


def test_select_shelf_with_quotas_backfills_when_fh_already_present():
    wide = pl.DataFrame(
        {
            "qid": [1] * 5,
            "ik14": ["A1", "A2", "A3", "A4", "A5"],
            "formula": ["F1", "F1", "F1", "F1", "F1"],
            "score": [5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    fh = pl.DataFrame({"qid": [1], "formula": ["F1"], "fh_rank": [1]})
    out = select_shelf_with_quotas(wide, top_k=4, fh_df=fh, fh_top_k=1, fh_quota_per_formula=2)
    assert out.height == 4
    assert set(out["ik14"].to_list()) == {"A1", "A2", "A3", "A4"}


def test_load_formula_index_both_layouts_and_unsorted(tmp_path):
    from casmi.v8_unify.formula_recall import load_formula_index

    # package-v7 layout (group_mass.npy / group_formula.npy), unsorted -> auto-sorted
    d1 = tmp_path / "pkg"
    d1.mkdir()
    np.save(d1 / "group_mass.npy", np.array([300.0, 100.0, 200.0], dtype=np.float64))
    np.save(d1 / "group_formula.npy", np.array([[3, 0], [1, 0], [2, 0]], dtype=np.int16))
    idx1 = load_formula_index(d1)
    assert idx1.mass.tolist() == [100.0, 200.0, 300.0]
    assert idx1.formula[:, 0].tolist() == [1, 2, 3]

    # wpack layout (f_mass.npy / f_formula.npy)
    d2 = tmp_path / "wpack"
    d2.mkdir()
    np.save(d2 / "f_mass.npy", np.array([150.0, 250.0], dtype=np.float64))
    np.save(d2 / "f_formula.npy", np.array([[10, 20], [15, 30]], dtype=np.int16))
    idx2 = load_formula_index(d2)
    assert idx2.mass.tolist() == [150.0, 250.0]

    with pytest.raises(FileNotFoundError):
        load_formula_index(tmp_path / "missing")


def test_attach_formula_head_scores_dedup_and_nulls():
    from casmi.v8_unify.formula_recall import attach_formula_head_scores

    slate = pl.DataFrame(
        {
            "qid": [1, 1, 2],
            "formula": ["C10H12O2", "C9H10O3", "C20H30O2"],
            "f0": [-1.0, -2.0, -0.5],
        }
    )
    fh_df = pl.DataFrame(
        {
            "qid": [1, 1],
            "formula": ["C10H12O2", "C10H12O2"],
            "fh_logp": [-2.5, -1.5],
            "fh_prob": [0.2, 0.8],
            "fh_rank": [2, 1],
        }
    )
    out = attach_formula_head_scores(slate, fh_df)
    assert out.height == 3
    assert out["fh_logp"].to_list() == [-1.5, None, None]
    assert out["fh_rank"].to_list() == [1, None, None]


def test_score_formula_head_blind_batched_parity():
    """Batched score_formula_head_blind (batch_size=4) matches unbatched (batch_size=1) to < 1e-5 on CPU."""
    from types import SimpleNamespace

    import torch

    from casmi.aligned.writer import N_ELEMENTS, Writer, WriterConfig
    from casmi.chem import ELEMENT_MASSES
    from casmi.denovo.tokens import Vocab
    from casmi.v8_unify.formula_recall import MassFormulaIndex, score_formula_head_blind

    torch.manual_seed(0)
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "O", "N"))
    cfg = WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        adducts=4,
        d=32,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        max_len=16,
        spectra=2,
        peaks=8,
        lossless=False,
        context=0,
        formula_head=True,
    )
    model = Writer(cfg, vocab).eval()

    # Build 5 synthetic formulas & 5 spectra (1 empty/invalid to exercise valid_local filtering)
    el_m = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    forms = np.zeros((5, N_ELEMENTS), dtype=np.int16)
    for i, c_cnt in enumerate((8, 9, 10, 11, 12)):
        forms[i, 0] = c_cnt
        forms[i, 1] = 2 * c_cnt
        forms[i, 3] = 2
    masses = forms.astype(np.float64) @ el_m
    fidx = MassFormulaIndex(mass=masses, formula=forms)

    # Minimal Acquired-like pack for 4 valid spectra
    n_sp = 4
    n_pk = 3
    source_pack = SimpleNamespace(
        vocab=vocab,
        s_adduct=np.array([0, 0, 0, 0], dtype=np.int16),
        s_domain=np.array([0, 0, 0, 0], dtype=np.int8),
        s_charge=np.array([1, 1, 1, 1], dtype=np.int8),
        s_ce=np.full((n_sp, 1), 20.0, dtype=np.float32),
        s_pmz=(masses[:n_sp] + 1.007276).astype(np.float64),
        s_role=np.zeros(n_sp, dtype=np.int8),
        peak_off=np.arange(0, (n_sp + 1) * n_pk, n_pk, dtype=np.int64),
        p_mz=np.tile(np.array([60.0, 90.0, 120.0], dtype=np.float64), n_sp),
        p_w=np.tile(np.array([0.5, 0.3, 0.2], dtype=np.float32), n_sp),
        p_n=np.zeros(n_sp * n_pk, dtype=np.uint8),
        p_alt=np.zeros((n_sp * n_pk, cfg.alts, N_ELEMENTS), dtype=np.int16),
        p_err=np.zeros((n_sp * n_pk, cfg.alts), dtype=np.float32),
        p_kind=np.zeros((n_sp * n_pk, cfg.alts), dtype=np.uint8),
        adduct_deltas=np.zeros((4, N_ELEMENTS), dtype=np.int16),
    )
    # Set model.adduct_line[0] = [1.007276, 1.0] so neutral_mass_from_pmz recovers masses[:4]
    with torch.no_grad():
        model.adduct_line[0, 0] = 1.007276
        model.adduct_line[0, 1] = 1.0

    qids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    spectra = [np.array([0]), np.array([1]), np.array([], dtype=np.int64), np.array([2]), np.array([3])]

    df1 = score_formula_head_blind(
        model, source_pack, fidx, qids, spectra,
        tol_ppm=50000.0, max_cands=16, top_k=5, batch_size=1, device=torch.device("cpu"),
    )
    df4 = score_formula_head_blind(
        model, source_pack, fidx, qids, spectra,
        tol_ppm=50000.0, max_cands=16, top_k=5, batch_size=4, device=torch.device("cpu"),
    )
    assert df1.height == df4.height and df1.height > 0
    assert df1["qid"].to_list() == df4["qid"].to_list()
    assert df1["formula"].to_list() == df4["formula"].to_list()
    np.testing.assert_allclose(df1["fh_logp"].to_numpy(), df4["fh_logp"].to_numpy(), rtol=0.0, atol=1e-5)

