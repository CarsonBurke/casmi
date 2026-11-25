from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.chem import MONOISOTOPIC, formula_mass, parse_adduct, parse_formula
from casmi.e2s.kpack import PackedSpectra
from casmi.inverse.annotate import A_KIND, A_MATCHED, KIND_CARRIER, KIND_PROTON, formula_counts
from casmi.spectra import MAX_CE_VALUES
from scripts.iso_rag.h1_peak_physics import annotate_scan, query_rollup, raw_packed_ordinals, selection


def test_packed_peak_replay_uses_physical_ordinal_and_byte_exact_weight():
    mz = np.arange(130, dtype=np.float64) + 30
    intensity = np.arange(1, 131, dtype=np.float32)
    chosen = np.arange(2, 130)
    w = np.sqrt(intensity[chosen].astype(np.float64))
    packed = (w / w.sum()).astype(np.float32)
    np.testing.assert_array_equal(raw_packed_ordinals(mz, intensity, mz[chosen], packed), chosen)
    with pytest.raises(ValueError, match="differ"):
        raw_packed_ordinals(mz, intensity, mz[chosen], packed[::-1])


def test_native_selector_reports_two_distinct_scan_and_peak_budgets():
    ns, width = 13, 24
    weights = np.arange(1, width + 1, dtype=np.float32)
    weights /= weights.sum()
    sp = PackedSpectra(
        mz=np.tile(np.arange(100, 100 + width, dtype=np.float64), ns),
        w=np.tile(weights, ns), off=width * np.arange(ns + 1), feat=None,
        adduct_id=np.zeros(ns, np.int64), lib_id=np.zeros(ns, np.int64), domain_id=np.zeros(ns, np.int64),
        ce=np.tile(np.arange(ns, dtype=np.float32)[:, None], (1, MAX_CE_VALUES)), precursor_mz=np.full(ns, 350.0),
        charge=np.ones(ns, np.int64), carrier_mass=np.full(ns, np.nan), carrier_h=np.zeros(ns, np.int64),
        kept=np.ones(ns, bool),
    )
    limits = selection(sp, [list(range(ns))], formula_counts(["C9H18O"]), np.array([np.nan]))
    native = limits["p160"]
    assert native["scan"].sum() == 12
    assert native["kept"].sum() == 160
    assert native["native_ann"].shape[0] == 160
    assert limits["p256"]["scan"].sum() == 12
    assert limits["p256"]["kept"].sum() == 256
    assert (native["kept"] <= limits["p256"]["kept"]).all()
    assert limits["all_scans_p160"]["scan"].all()
    assert limits["all_scans_p160"]["kept"].sum() == 160
    assert (native["kept"].reshape(ns, width).any(axis=1) == native["scan"]).all()


def test_annotation_separates_proton_from_carrier_and_binds_precursor():
    f = formula_counts(["C10H20O2"])[0].astype(np.int64)
    frag = formula_mass(parse_formula("C3H8O"))
    parent = formula_mass(parse_formula("C10H20O2"))
    proton, sodium = parse_adduct("[M+H]+"), parse_adduct("[M+Na]+")
    peaks = np.array([proton.ion_mz(frag), sodium.ion_mz(frag), 12.3178])
    all_ann, p, c = annotate_scan(f, peaks, 1, MONOISOTOPIC["Na"], sodium.ion_mz(parent))
    np.testing.assert_array_equal(p, [True, False, False, False])
    np.testing.assert_array_equal(c, [False, True, False, True])
    np.testing.assert_array_equal(all_ann[:, A_MATCHED], [1, 1, 0, 1])
    np.testing.assert_array_equal(all_ann[[0, 1, 3], A_KIND], [KIND_PROTON, KIND_CARRIER, KIND_CARRIER])


def test_rollup_keeps_nulls_and_uses_per_scan_normalized_peak_weight():
    q = pl.DataFrame({"qid": [9, 8], "heavy": [True, False]})
    p = pl.DataFrame({
        "qid": [9, 9, 8], "packed_pos": [0, -1, 0], "keep_p160": [True, False, True],
        "keep_p256": [True, False, True], "keep_all_scans_p160": [True, False, True],
        "annotation_matches": [0, 1, 64], "matched": [False, True, True],
        "proton_supported": [False, True, True], "carrier_supported": [False, False, True],
        "raw_weight": [0.9, 0.1, 1.0],
    })
    report = query_rollup(q, p)
    assert report["raw_n"].to_list() == [2, 1]
    assert report["p160_unannotated_n"].to_list() == [1, 0]
    assert report["p160_unannotated_weight"].to_list() == [.9, 0.]
    assert report["p160_capped_n"].to_list() == [0, 1]
    assert report["raw_proton_only_n"].to_list() == [1, 0]
    assert report["raw_both_n"].to_list() == [0, 1]
