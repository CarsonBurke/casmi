"""Synthetic V5 response recovery, including real isotope annotation and CPU encoding."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.aligned.annotate import DM_13C
from casmi.aligned.pack import Acquired
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import ABSENT, Writer, WriterConfig, evidence_fields
from casmi.aligned.writer_breakdown import Breakdown
from casmi.chem import PROTON, formula_mass, formula_vector, parse_formula
from casmi.denovo.tokens import Vocab
from casmi.spectra import AdductVocab

VOCAB = Vocab.build({"C", "S", "O"})
CFG = WriterConfig(
    vocab=len(VOCAB.tokens),
    adducts=2,
    energies=6,
    peaks=182,
    lossless=True,
    formula_head=True,
    d=32,
    heads=4,
    d_alt=8,
    mass_bands=8,
    enc_layers=1,
    dec_layers=1,
    context=4,
    context_v2=True,
)
FORMULA = formula_vector(parse_formula("C10H14O2S"))[None]
ISOTOPE = formula_mass(parse_formula("C6H7O")) + PROTON + DM_13C


def store(n=128, *, intensity=0.04, adduct=0, duplicate=False, offset=0.0):
    anchor = [ISOTOPE] * (2 if duplicate else 1)
    mz = np.r_[np.linspace(30, 80, n), ISOTOPE + offset, anchor, ISOTOPE]
    it = np.ones(len(mz), np.float32)
    it[n] = intensity
    ce = np.full((3, 6), np.nan, np.float32)
    ce[0, :2] = [10.0, 30.0]
    ce[1, 0] = 60.0
    return SimpleNamespace(
        adducts=AdductVocab(["[M+H]+", "[M+Na]+"]),
        adduct_id=np.array([adduct, 0, 1], np.int16),
        ce=ce,
        precursor_mz=np.array([199.0203, 199.0204, 221.0023]),
        peak_off=np.array([0, n + 1, n + 1 + len(anchor), len(mz)]),
        intensity=it,
        mz=mz,
    )


def native(sp, spectra, formulas=None):
    src = Acquired.of(sp, np.arange(3), VOCAB, CFG.peaks)
    return hypothesis_rows(src, CFG, spectra, formulas)


def changes(old, new):
    assert old.keys() == new.keys()
    for key in old:
        assert old[key].dtype == new[key].dtype and old[key].shape == new[key].shape
        if key != "p_sw":
            assert old[key].tobytes() == new[key].tobytes(), key
    changed = old["p_sw"] != new["p_sw"]
    assert (old["p_sw"][changed] == 0).all() and (new["p_sw"][changed] > 0).all()
    assert not changed[old["p_slot"] == ABSENT].any()
    return np.argwhere(changed)


def test_stepped_acquisition_order_isotope_and_reusable_context():
    sp = store(offset=0.001)
    ids = [np.array([2, 1, 0])]
    batch = Breakdown.from_raw(sp, CFG, ids, VOCAB)
    blind = batch.rows()
    annotated = batch.rows(FORMULA)
    ((_, t, slot),) = changes(native(sp, ids), blind)
    np.testing.assert_array_equal(changes(native(sp, ids, FORMULA), annotated), [[0, t, slot]])
    assert slot == 2 and annotated["p_slot"][0, t] == 1
    assert annotated["p_kind"][0, t, 0] == 2
    assert annotated["p_sw"][0, t, slot] == pytest.approx(0.2)
    np.testing.assert_array_equal(annotated["s_ce"][0, slot, :2], [10, 30])
    assert np.isnan(annotated["s_ce"][0, 0]).all()
    blind["c_feat"].fill(9)
    blind["p_sw"].fill(0)
    assert not batch.rows()["c_feat"].any()
    np.testing.assert_array_equal(annotated["p_sw"], batch.rows()["p_sw"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"intensity": 1.0},
        {"adduct": 1},
        {"duplicate": True},
        {"offset": 0.003},
        {"n": 127},
    ],
)
def test_cutoff_tie_wrong_carrier_ambiguous_doublet_and_outside_tolerance_are_inert(kwargs):
    sp = store(**kwargs)
    ids = [np.array([0, 1])]
    assert not len(changes(native(sp, ids), Breakdown.from_raw(sp, CFG, ids, VOCAB).rows()))


def test_extra_raw_tail_uses_the_original_prefix_and_exact_scan_axis():
    sp = store(n=210)
    ids = [np.array([1, 0]), np.array([2, 0])]
    raw = Breakdown.from_raw(sp, CFG, ids, VOCAB)
    limited = Breakdown.from_acquired(raw.source, CFG, raw.spectra)
    orig = native(sp, ids)
    assert not len(changes(orig, limited.rows()))
    ((q, _, slot),) = changes(orig, raw.rows())
    assert q == 0 and slot == 1
    assert raw.source.peak_off[1] == CFG.peaks


def test_scan_cap_keeps_exact_native_prefix():
    sp = store()
    ids = [np.array([2, 0, 1])]
    cfg = replace(CFG, spectra=2)
    base = hypothesis_rows(Acquired.of(sp, np.arange(3), VOCAB, CFG.peaks), cfg, ids, None)
    assert not len(changes(base, Breakdown.from_raw(sp, cfg, ids, VOCAB).rows()))


@pytest.mark.parametrize("ids", [[0, 0], [-1], [3], [1.1], []])
def test_reject_invalid_scan_ids(ids):
    with pytest.raises(ValueError, match="unique"):
        Breakdown.from_raw(store(), CFG, [ids], VOCAB)


@torch.inference_mode()
def test_cpu_writer_accepts_blind_and_conditioned_tensors():
    ids = [np.array([0, 1])]
    batch = Breakdown.from_raw(store(), CFG, ids, VOCAB)
    model = Writer(CFG, VOCAB).eval()
    for formula in (None, FORMULA):
        rows = batch.rows(formula)
        ev = {key: torch.from_numpy(rows[key]) for key in evidence_fields(CFG)}
        if formula is None:
            out, mask = model.encode_blind_for_formula(torch.zeros_like(torch.from_numpy(FORMULA)), ev)
        else:
            out, mask = model.encode(torch.from_numpy(formula), **ev)
        assert out.shape == (1, CFG.memory, CFG.d) and torch.isfinite(out).all()
        assert mask.sum() == 1 + 2 + np.count_nonzero(rows["p_slot"] != ABSENT)
