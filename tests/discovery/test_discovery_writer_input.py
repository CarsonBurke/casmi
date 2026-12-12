"""Blind acquisition accounting checks with synthetic peaks and no checkpoint."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.chem import parse_adduct
from casmi.spectra import AdductVocab
from scripts.discovery.writer_input import CONFIG, Peaks, run, supplement


def audit(scans, *, limit=9):
    adducts = AdductVocab(sorted({ad for ad, *_ in scans}))
    ce = np.full((len(scans), 6), np.nan, np.float32)
    ce[0, :2] = [-10.0, 20.0]
    sp = SimpleNamespace(
        adducts=adducts,
        adduct_id=np.array([adducts.index[ad] for ad, *_ in scans], dtype=np.int16),
        precursor_mz=np.array([parse_adduct(ad).ion_mz(m) for ad, m, _ in scans]),
        peak_off=np.cumsum([0, *(len(mz) for _, _, mz in scans)]),
        mz=np.concatenate([np.array(mz, float) for _, _, mz in scans]),
        intensity=np.concatenate([np.arange(len(mz), 0, -1, np.float32) for _, _, mz in scans]),
        ce=ce,
    )
    raw = pl.DataFrame(
        dict(
            adduct=[ad for ad, *_ in scans],
            collision_energy_ev=[[-10.0, 20.0]] + [[]] * (len(scans) - 1),
            collision_energy_orig=["stepped"] * len(scans),
            instrument_type=["test"] * len(scans),
            ionization_mode=[parse_adduct(ad).mode.upper() for ad, *_ in scans],
        )
    )
    return run(sp, [np.arange(len(scans))], raw, replace(CONFIG, spectra=limit))


def test_positive_repeats_and_unused_capacity():
    data = audit([("[M+H]+", 420.0, np.arange(40.0, 240.0))] * 2)
    stages = data["peaks"]["stages"]
    assert stages["raw"]["observations"] == 400
    assert stages["raw"]["intensity"] == pytest.approx(201.0)
    assert stages["acquired"]["ions"] == 182
    assert stages["native"]["repeated"] == 128
    assert stages["relaxed"]["repeated"] == 182
    assert data["peaks"]["owners"]["observations_gross_gain"] == 108
    assert data["peaks"]["owners"]["quota_with_free_memory"] == 1
    assert data["peaks"]["additive"]["acquired"]["observations"] == 108


def test_fused_budget_drops_singletons_after_per_scan_cap():
    data = audit([("[M+H]+", 420.0, np.arange(lo, lo + 120.0)) for lo in (40, 140)])
    stages = data["peaks"]["stages"]
    assert stages["quota"]["ions"] == 220
    assert stages["native"]["ions"] == 182
    assert stages["native"]["repeated"] == 20
    assert stages["native"] == stages["relaxed"]


def test_adduct_alignment_preserves_within_scan_doublets_and_polarity():
    scans = [("[M+H]+", 310, [70.0, 70.0009]), ("[M-H]-", 310, [70.0]), ("[M+H]+", 310, [70.001])]
    data = audit(scans)
    read = data["peaks"]["stages"]["native"]
    assert (read["observations"], read["ions"], read["repeated"]) == (4, 3, 1)
    assert data["acquisition"]["mixed_polarity"] == 1
    assert data["acquisition"]["unknown_polarity"] == data["acquisition"]["polarity_conflicts"] == 0
    assert data["acquisition"]["ce_negative"] == 1
    assert data["acquisition"]["ce_original_only"] == 2
    assert data["mass"]["owners"]["window_excludes_any"] == 0


def test_multiple_precursors_can_project_to_a_window_supported_by_none():
    data = audit([("[M+Na]+", 310, [75.0]), ("[M+H]+", 311, [90.0])])
    assert data["mass"]["owners"]["window_excludes_all"] == 1
    assert data["mass"]["owners"]["neutral_span_gt_50mda"] == 1
    assert data["mass"]["mean_max_error_da"] < 0.00003


def test_scan_prefix_and_carrier_compression_are_separate():
    scans = [("[M+CH2O2-H]-", 310, [90.0]), ("[M-H]-", 310, [85.0]), ("[M+H]+", 520, [75.0])]
    data = audit(scans, limit=2)
    assert data["acquisition"]["admitted"] == 2
    assert data["peaks"]["stages"]["prefix"]["ions"] == 2
    assert data["mass"]["owners"]["carrier_collision"] == 1
    assert data["mass"]["owners"]["window_excludes_any"] == 0
    assert data["mass"]["owners"]["analog_vs_median_gt_1da"] == 1


def test_no_displacement_rejects_ties_neighbors_and_reassignment():
    native = Peaks(np.array([0, 0]), np.array([80.0, 90.0]), np.array([[1.0, 0.0], [0.9, 0.8]]))
    pool = Peaks(
        np.array([0, 0, 1, 1, 1, 1]),
        np.array([80.0, 90.0, 90.001, 100.0, 105.0, 110.0]),
        np.array([[1.0, 0.3], [0.9, 0.1], [0.0, 0.25], [0.0, 0.5], [0.1, 0.15], [0.0, 0.45]]),
    )
    # 90.001 conflicts with a native ion, 100 is exactly at the cutoff,
    # and 105 is preferred to 110 despite lower intensity because it repeats.
    out = supplement(native, pool, np.array([1, 1]), np.array([0.4, 0.5]), 3)
    np.testing.assert_array_equal(out, [[1.0, 0.3], [0.9, 0.8], [0.1, 0.15]])
    np.testing.assert_array_equal(native.sw, [[1.0, 0.0], [0.9, 0.8]])


def test_full_token_budget_still_accepts_a_missing_response():
    data = audit([("[M+H]+", 420.0, np.arange(40.0, 220.0)), ("[M+H]+", 420.0, np.arange(160.0, 270.0))])
    assert data["peaks"]["stages"]["native"]["ions"] == 182
    extra = data["peaks"]["additive"]["acquired"]
    assert extra["on_native_rows"] == extra["repeated"] > 0
    assert extra["ions"] == 0
