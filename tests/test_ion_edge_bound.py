"""Tiny FP64 ion math fixtures, not neural/model or original-source data runs."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

os.environ["NUMBA_CACHE_DIR"] = str(
    Path(__file__).parents[1] / "data/tmp/forward_packing_cost_readiness_20261027/v2/numba-cache"
)

from casmi.chem import MONOISOTOPIC, adduct_carrier, formula_mass
from casmi.forward.data import MATCH_ABS, MATCH_PPM, item_table, match_peaks
from casmi.studies.ion_edge_bound import (
    EPSILON,
    MAX_ABS,
    ROUNDING_CEILING,
    IonSuperset,
    ion_edge_bound_detail,
    ion_edge_upper_bound,
)

VOCAB = b"[M+H]+\n[M+Na]+\n[M-H2O+Na]+\n[M-H]-\n[M+Cl]-"


def law():
    return IonSuperset.from_vocabulary(VOCAB, hashlib.sha256(VOCAB).hexdigest(), expected_count=5)


def actual_edges(base, h, o, peaks, name, charge, *, max_water=2, precursor=np.inf):
    _, carrier = adduct_carrier(name)
    cm = np.nan if carrier is None else formula_mass(carrier)
    ch = 0 if carrier is None else carrier.get("H", 0)
    mz, valid = item_table(base, h, o, charge, cm, ch, max_water)
    valid &= mz <= precursor + max(MATCH_PPM * 1e-6 * precursor, MATCH_ABS)
    return len(match_peaks(mz, valid, base, np.argsort(base, kind="stable"), peaks, MATCH_PPM, MATCH_ABS)[0])


def test_byte_seal_factory_and_multiplicity():
    with pytest.raises(ValueError, match="seal"):
        IonSuperset.from_vocabulary(VOCAB, "forged", expected_count=5)
    with pytest.raises(TypeError):
        IonSuperset()
    bound = law()
    assert (
        len(bound.finite_carriers) == 2
    )  # Equal Na values are alternative acquisitions, not simultaneous columns.
    assert sum(c is not None for c in bound.vocabulary_carriers) == 3
    assert len(bound.deltas) == 2 * 7 * 3 * (1 + 2)
    assert ROUNDING_CEILING < EPSILON


@pytest.mark.parametrize("charge", [-1, 1])
@pytest.mark.parametrize("name", ["[M+H]+", "[M+Na]+", "[M-H2O+Na]+", "[M-H]-", "[M+Cl]-"])
def test_bounds_real_source_item_table_and_matching(charge, name):
    base = np.array([14.0, 18.0, 30.0, 30.0, 44.0, 60.0], np.float64)
    h, o = np.array([0, 0, 1, 12, 8, 20]), np.array([0, 1, 0, 3, 2, 4])
    _, carrier = adduct_carrier(name)
    cm = np.nan if carrier is None else formula_mass(carrier)
    mz, _ = item_table(base, h, o, charge, cm, 0 if carrier is None else carrier.get("H", 0), 2)
    peaks = np.sort(np.r_[mz[mz > 1], [30.0, 30.0, 900.0]])
    for water in (0, 1, 2):
        for precursor in (35.0, 100.0, 1e4):
            observed = actual_edges(base, h, o, peaks, name, charge, max_water=water, precursor=precursor)
            assert observed <= ion_edge_upper_bound(base, peaks, law(), peak_chunk=7, delta_chunk=11)


def test_duplicate_base_deltas_and_peaks_are_not_unique_identity_weights():
    base = np.array([30.0, 30.0], np.float64)
    peak = np.array([30.0 + MONOISOTOPIC["H"]], np.float64)
    single = ion_edge_upper_bound(base[:1], peak, law())
    assert single > 0
    assert ion_edge_upper_bound(base, np.r_[peak, peak], law()) == 4 * single


def test_chunking_and_raw_subset_contract():
    base = np.array([30.0, 44.0, 60.0], np.float64)
    raw = np.array([30.0, 31.0073, 44.0, 60.0, 61.0073, 90.0], np.float64)
    expected = ion_edge_upper_bound(base, raw, law(), peak_chunk=1, delta_chunk=1)
    assert expected == ion_edge_upper_bound(base, raw, law(), peak_chunk=128, delta_chunk=64)
    assert ion_edge_upper_bound(base, raw[[1, 4]], law()) <= expected


@pytest.mark.parametrize(
    "bad",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([MAX_ABS + 1]),
        np.array([1], np.float32),
        np.ones((1, 1)),
    ],
)
def test_proof_domain_rejects_nonfinite_wrong_precision_or_shape(bad):
    with pytest.raises(ValueError):
        ion_edge_upper_bound(bad, np.array([1.0], np.float64), law())
    with pytest.raises(ValueError):
        ion_edge_upper_bound(np.array([1.0], np.float64), bad, law())


def test_extreme_finite_and_boundary_rounding_still_cover_actual_edges():
    base = np.array([1e-300, 1.0, MAX_ABS - 100.0, MAX_ABS], np.float64)
    mz, valid = item_table(base, np.full(4, 100), np.full(4, 2), 1, np.nan, 0, 2)
    # Keep all peaks inside the declared domain, including nextafter interval endpoints.
    peaks = mz[valid & (np.abs(mz) <= MAX_ABS)]
    peaks = np.r_[peaks, np.nextafter(peaks, -np.inf), np.nextafter(peaks, np.inf)]
    assert actual_edges(base, np.full(4, 100), np.full(4, 2), peaks, "[M+H]+", 1) <= ion_edge_upper_bound(
        base, peaks, law()
    )


def test_empty_inputs_and_invalid_chunk_limits():
    empty = np.array([], np.float64)
    assert ion_edge_upper_bound(empty, empty, law()) == 0
    assert ion_edge_upper_bound(empty, np.array([1.0], np.float64), law()) == 0
    for opts in ({"peak_chunk": True}, {"delta_chunk": 0}, {"peak_chunk": 1048577}):
        with pytest.raises(ValueError, match="chunks"):
            ion_edge_upper_bound(empty, empty, law(), **opts)


def test_changed_mass_constants_fail_the_rounding_admission(monkeypatch):
    from casmi.studies import ion_edge_bound

    monkeypatch.setattr(ion_edge_bound, "M_WATER", 1e5)
    with pytest.raises(ValueError, match="rounding proof"):
        law()


def test_repeated_carrier_alternative_does_not_multiply_per_spectrum_bound():
    subset = b"[M+H]+\n[M+Na]+\n[M-H]-\n[M+Cl]-"
    smaller = IonSuperset.from_vocabulary(subset, hashlib.sha256(subset).hexdigest(), expected_count=4)
    larger = law()  # Adds water-loss Na vocabulary alias, preserving both names as provenance.
    assert smaller.deltas == larger.deltas
    assert smaller.vocabulary_names != larger.vocabulary_names
    base = np.array([30.0, 44.0], np.float64)
    peaks = np.array([31.0073, 52.9892], np.float64)
    assert ion_edge_upper_bound(base, peaks, smaller) == ion_edge_upper_bound(base, peaks, larger)


def test_distinct_item_columns_survive_coincident_numeric_deltas(monkeypatch):
    from casmi.studies import ion_edge_bound

    # Synthetic within-proof-domain carrier collision: k=0 and k=1 coincide.
    # The real producer pins chem.py, so this is a math fixture, not a new recipe.
    monkeypatch.setattr(ion_edge_bound, "formula_mass", lambda carrier: ion_edge_bound.M_H)
    bound = law()
    assert len(bound.finite_carriers) == 1
    assert len(bound.deltas) == 2 * 7 * 3 * 2
    assert len(set(bound.deltas)) < len(bound.deltas)


def test_maximum_is_after_whole_acquisition_sum_not_per_peak():
    base = np.array([30.0], np.float64)
    from casmi.chem import ELECTRON

    peaks = np.array([30.0 + MONOISOTOPIC["Na"] - ELECTRON, 30.0 + MONOISOTOPIC["Cl"] - ELECTRON], np.float64)
    whole = ion_edge_bound_detail(base, peaks, law())
    assert whole["total"] == 1
    assert sum(ion_edge_upper_bound(base, peaks[i : i + 1], law()) for i in range(2)) == 2
    assert max(x["total"] for x in whole["alternative_totals"]) == whole["total"]
