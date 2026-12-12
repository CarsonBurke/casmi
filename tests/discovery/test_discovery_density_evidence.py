"""Owner/formula evidence batches on synthetic acquisitions, tokens and analogs."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.aligned.pack import Acquired
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import WriterConfig, evidence_fields
from casmi.chem import ELEMENT_MASSES, formula_vector, parse_formula
from casmi.denovo.tokens import Vocab
from casmi.spectra import AdductVocab
from scripts.discovery import density_evidence as d


@pytest.fixture
def example():
    vocab = Vocab.build({"C", "O"})
    cfg = WriterConfig(
        adducts=1,
        energies=6,
        peaks=182,
        spectra=3,
        lossless=True,
        context=4,
        context_v2=True,
    )
    physical = SimpleNamespace(
        adducts=AdductVocab(["[M+H]+"]),
        adduct_id=np.zeros(3, np.int16),
        precursor_mz=np.array([137.0, 137.0, 199.0]),
        ce=np.arange(18).reshape(3, 6),
        peak_off=np.array([0, 2, 3, 5]),
        mz=np.array([53.0, 70.0, 53.0, 65.0, 80.0]),
        intensity=np.array([1.0, 0.7, 1.0, 0.5, 1.0], np.float32),
    )
    source = Acquired.of(physical, np.arange(3), vocab, cfg.peaks)
    spectra = [np.array([0, 1]), np.array([2])]
    base = hypothesis_rows(source, cfg, spectra, None)
    repair = base["p_sw"].copy()
    repair[0, 1, 1] = 0.2
    formulas = np.stack([formula_vector(parse_formula(name)) for name in ("C3H8O", "C6H6")])
    lengths = np.array([129, 3, 4, 5, 6, 7])
    pack = SimpleNamespace(
        adduct_deltas=source.adduct_deltas,
        m_sp=np.arange(7),
        sp_off=np.cumsum([0, *lengths]),
        sp_tok=np.repeat(np.arange(1, 7, dtype=np.uint8), lengths),
        m_formula=np.repeat(formulas, 3, axis=0),
    )
    bank = SimpleNamespace(
        adduct_carrier=np.array([0], np.int8),
        m_mass=pack.m_formula @ ELEMENT_MASSES,
        cc_off=np.arange(25),
        cc_mz=np.full(24, 53.0, np.float32),
        cc_w=np.ones(24, np.float32),
    )
    found = np.array([np.arange(6), np.full(6, -1)], dtype=np.int32)
    sims = np.arange(24, dtype=np.float32).reshape(2, 6, 2) / 24
    data = d.Evidence(
        SimpleNamespace(config=cfg), vocab, ["a", "b"], base, repair, pack, bank, (found, sims), threads=2
    )
    yield data, source, spectra, formulas
    data.close()


def test_reuses_unique_pairs_and_shields_native_from_free_context_mutation(example, monkeypatch):
    data, source, spectra, formulas = example
    owner = np.array([1, 0, 0, 0])
    formula = formulas[[0, 1, 0, 1]]
    calls = []
    real = d.annotate

    def record(*args, **kwargs):
        calls.append(1)
        real(*args, **kwargs)

    monkeypatch.setattr(d, "annotate", record)
    native = data.rows(owner, formula, repaired=False)
    cfg = data.model.config
    baseline = hypothesis_rows(source, cfg, [spectra[q] for q in owner], formula)
    assert native.keys() == set((*evidence_fields(cfg), *d.CONTEXT))
    for key in evidence_fields(cfg):
        np.testing.assert_array_equal(native[key], baseline[key])
    # The first candidate is too long. Admit the next four in nomination order.
    assert native["c_tok"].shape == (4, 4, 128)
    np.testing.assert_array_equal(native["c_tok"][1, :, 0], [2, 3, 4, 5])
    np.testing.assert_array_equal(native["c_feat"][1, :, 0], np.array([2, 4, 6, 8], np.float32) / 24)
    for key in d.CONTEXT:
        assert not native[key][0].any()
        np.testing.assert_array_equal(native[key][1], native[key][3])
        native[key][:] = 0
    fixed = data.rows(owner, formula, repaired=True)
    assert len(calls) == 3
    assert fixed["c_tok"][1].any() and fixed["p_analog"][1].any()
    np.testing.assert_array_equal(
        np.argwhere(native["p_sw"] != fixed["p_sw"]), [[1, 1, 1], [2, 1, 1], [3, 1, 1]]
    )
    formula[0, 0] += 1
    data.rows(owner, formula, repaired=False)
    assert len(calls) == 6


def test_qualification_keeps_first_distinct_donor_keys_and_native_scores():
    hits = np.array([[0, 1, -1, 2, 3], [3, -1, -1, -1, -1]])
    scores = np.arange(20, dtype=np.float32).reshape(2, 5, 2)
    ids, sims = d.qualify(hits, scores, np.array([3, 3, 2, 1]))
    assert ids.shape == (2, 16)
    np.testing.assert_array_equal(ids[0, :4], [0, 2, 3, -1])
    np.testing.assert_array_equal(sims[0, :3], scores[0, [0, 3, 4]])
    assert (ids[1, 1:] == -1).all() and not sims[1, 1:].any()


@pytest.mark.parametrize("bad", ["owner", "empty", "negative", "dtype", "shape"])
def test_reject_unbound_owners_or_counts(example, bad):
    data, _, _, formulas = example
    owner = np.array([-1 if bad == "owner" else 0, 1])
    if bad == "empty":
        formulas[0] = 0
    if bad == "negative":
        formulas[0, 0] = -1
    if bad == "dtype":
        formulas = formulas.astype(np.int64)
    if bad == "shape":
        formulas = formulas[:, :10]
    with pytest.raises(ValueError, match="owner slots"):
        data.rows(owner, formulas, repaired=False)
