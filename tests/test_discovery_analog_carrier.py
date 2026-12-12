"""Synthetic V5 controls. Construct postings in memory without any corpus."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.aligned.analog_retrieval import ADDUCT_SHIFTS, pack_queries
from casmi.chem import parse_adduct
from casmi.spectra import AdductVocab
from scripts.aligned import build_analog_store_v4_clean as builder
from scripts.discovery import analog_carrier as carrier


def _source(adducts, masses, peaks):
    vocab = AdductVocab(list(dict.fromkeys(adducts)))
    data = SimpleNamespace(
        s_pmz=np.array([parse_adduct(a).ion_mz(m) for a, m in zip(adducts, masses, strict=True)]),
        s_adduct=np.array([vocab.index[a] for a in adducts], np.int16),
        p_mz=np.concatenate(peaks).astype(np.float32),
        p_w=np.ones(sum(map(len, peaks)), np.float32),
        peak_off=np.cumsum([0, *map(len, peaks)]),
    )
    return data, vocab


def _donors(masses, peaks, groups):
    n = len(masses)
    spectra = [p if i == 0 else [] for p in peaks for i in range(4)]
    off = np.cumsum([0, *map(len, spectra)])
    mz = np.concatenate(spectra).astype(np.float32)
    clean = np.ones(n, bool)
    mass = np.array(masses, np.float64)
    args = clean, off, mz, np.ones_like(mz), mass
    arrays = (*builder._build_ss_index(*args, 24)[:10], *builder._precompute_lib_norm_peaks(*args))
    return SimpleNamespace(
        **dict(zip((*carrier._INDEX, *carrier._LIBRARY), arrays, strict=True)),
        clean_lib=clean,
        m_mass=mass,
        m_key=np.array(groups, np.uint64),
        m_canon_len=np.full(n, 10),
    )


def test_native_arrays_and_penalty_only_agree_on_precursor_and_every_peak():
    names = ["[M+NH4]+", "[M+H]+", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M+Na]+", "[M+K]+"]
    source, vocab = _source(names, [150.0] * len(names), [[50, 70, 89]] * len(names))
    arms = carrier.controls(source, [np.array([i]) for i in range(len(names))], vocab)
    expected = pack_queries(
        [
            [(k, source.p_mz[:3], source.p_w[:3], m)]
            for k, m in zip([0, 0, 3, 3, 0, 1, 2], source.s_pmz, strict=True)
        ]
    )
    for x, y in zip(arms["native"], expected, strict=True):
        np.testing.assert_array_equal(x, y)
    for arm in ("class", "scan"):
        for x, y in zip(arms["native"][:-1], arms[arm][:-1], strict=True):
            assert x is y
        np.testing.assert_allclose(arms[arm][-1], 150.0, rtol=0, atol=1e-10)
    for i, c in enumerate([0, 0, 3, 3, 0, 1, 2]):
        expected_mz = source.s_pmz[i] if names[i] in carrier.STANDARD else 150.0 + ADDUCT_SHIFTS[c]
        assert arms["projected"][-2][i, c] == pytest.approx(expected_mz, rel=0, abs=1e-10)


def test_mass_penalty_reverses_identical_direct_matches_without_changing_channel_scores():
    source, vocab = _source(["[M+NH4]+"], [150.0], [[50, 70, 89]])
    arms = carrier.controls(source, [np.array([0])], vocab)
    bank = _donors([150.0, 167.0, 175.0], [[50, 70, 89]] * 3, [8, 9, 9])
    results = carrier.replay(arms, bank)
    native, corrected = results["native"], results["scan"]
    assert native[0][0, :2].tolist() == [1, 0]
    assert corrected[0][0, :2].tolist() == [0, 1]
    assert native[0].dtype == np.int32 and native[1].dtype == np.float32
    assert native[0].shape == (1, 16) and native[1].shape == (1, 16, 2)
    assert (native[0][0, 2:] == -1).all() and not native[1][0, 2:].any()
    np.testing.assert_array_equal(native[1], corrected[1])
    with pytest.raises(ValueError, match="native donor replay"):
        carrier.replay(arms, bank, expected="wrong")
    bank.clean_lib[0] = False
    with pytest.raises(ValueError, match="ineligible"):
        carrier.nominate(arms["native"], bank)


def test_shift_recovers_loss_only_donor_at_fixed_peaks_and_sparse_replay_matches_full():
    source, vocab = _source(
        ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H]-"],
        [150.0] * 4,
        [[50, 70, 89], [50, 70, 89, 155], [50, 70, 89, 140], [10]],
    )
    arms = carrier.controls(source, [np.array([i]) for i in [1, 3, 0, 2]], vocab)
    for x, y in zip(arms["common"][:-2], arms["shift"][:-2], strict=True):
        assert x is y
    assert arms["common"][1].size + 1 == arms["native"][1].size
    assert arms["shift"][1].size + 1 == arms["projected"][1].size
    bank = _donors([140.0, 150.0], [[40, 60, 79], [50, 70, 89]], [100, 101])
    out = carrier.replay(arms, bank)
    assert 0 not in out["common"][0][0]
    assert 0 in out["shift"][0][0]
    hit = np.flatnonzero(out["shift"][0][0] == 0)[0]
    assert np.all(out["shift"][1][0, hit] > 0.59)
    for name, values in out.items():
        assert (values[0][1] == -1).all()
        for a, b in zip(values, carrier.nominate(arms[name], bank), strict=True):
            np.testing.assert_array_equal(a, b)


def test_class_weighting_and_scan_median_are_separate_and_unmapped_charges_stay_measured():
    src, vocab = _source(
        ["[M+NH4]+", "[M+H]+", "[M-H]-", "[M+2H]2+", "[2M+H]+"],
        [150.0, 150.0, 170.0, 170.0, 170.0],
        [[40]] * 5,
    )
    arms = carrier.controls(src, [np.arange(3), np.array([3]), np.array([4])], vocab)
    np.testing.assert_allclose(arms["class"][-1], [160.0, 170.0, 170.0])
    np.testing.assert_allclose(arms["scan"][-1], [150.0, 170.0, 170.0])
    np.testing.assert_array_equal(arms["projected"][-2][1:], arms["native"][-2][1:])
    with pytest.raises(ValueError, match="duplicated scan"):
        carrier.controls(src, [np.array([1]), np.array([1])], vocab)
    src.s_adduct[0] = -1
    with pytest.raises(ValueError, match="unknown adduct"):
        carrier.controls(src, [np.arange(5)], vocab)


def test_context_skips_oversize_and_does_not_fill_from_padding():
    bank = SimpleNamespace(m_key=np.arange(101, 108), m_canon_len=np.array([129, 128, 0, 80, 47, 12, 3]))
    menu, context = carrier._orders(
        np.array([[0, 1, 2, 3, 4, 5, 6, -1], [5, -1, -1, -1, -1, -1, -1, -1]]), bank
    )
    assert menu == [(101, 102, 103, 104, 105, 106, 107), (106,)]
    assert context == [(102, 104, 105, 106), (106,)]
