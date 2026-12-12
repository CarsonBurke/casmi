"""Regression for raw serving alignment and exact historical pack reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.forward.serve_scorer import _pack_scan_records
from casmi.v32.input import bag_to_serve_scans, group_rows_to_bags
from casmi.v33.pretrain_scans import bind_peak_view
from casmi.v33.serve_pipeline import CANONICAL_ADDUCT_VOCAB, ServeSpectraPacker
from scripts.v33 import build_joint_bags_from_slates as joint
from scripts.v33 import score_and_pack_v33_bilateral as detached


def _row():
    return {
        "scan_ids": [100, 101, 102],
        "scan_precursor_mz": [301.0, None, 299.0],
        "scan_adduct": ["[M+H]+", "[M-H]-", "[M-H]-"],
        "scan_instrument": ["timstof", "qtof", "orbitrap"],
        "scan_ce": [[20, 40, 60], [60], []],
        "scan_raw_mzs": [[61.0, 121.0, 301.001, 302.0], [42.0], [299.0]],
        "scan_raw_ints": [[0.001, 0.15, 1.0, 0.1], [1.0], [1.0]],
        "scan_clean_mzs": [[121.0], [42.0], []],
        "scan_clean_ints": [[1.0], [1.0], []],
    }


def _serve(row):
    rows = [
        dict(
            molecule_id="test",
            precursor_mz=pmz,
            adduct=row["scan_adduct"][i],
            collision_energy_ev=row["scan_ce"][i],
            instrument_type=row["scan_instrument"][i],
            ms2_mzs=row["scan_raw_mzs"][i],
            ms2_normalized_intensities=row["scan_raw_ints"][i],
        )
        for i, pmz in enumerate(row["scan_precursor_mz"])
    ]
    (bag,) = group_rows_to_bags(rows)
    return ServeSpectraPacker().pack_chunk([bag_to_serve_scans(bag)])[0]


def _joint_packed(scans):
    acc = joint.CompactSpectraAccumulator()
    for scan in scans:
        acc.add_scan(scan)
    return acc.build()


def test_both_builders_match_serve_with_weak_ion_precursor_and_empty_clean_view():
    row = _row()
    served = _serve(row)
    js, rmz, ids = joint._scans_from_pretrain_query_row(row)
    ds, raw = detached._scans_from_pretrain_query_row(row)
    assert ids == [100, 102]
    assert len(ds) == len(rmz) == len(raw) == 2
    assert js[0].ce == ds[0].ce == (20, 40, 60)
    assert js[1].ce == ds[1].ce == ()
    assert js[1].adduct == ds[1].adduct == "[M-H]-"
    for i in range(2):
        np.testing.assert_array_equal(rmz[i], raw[i][0].astype(np.float32))
        np.testing.assert_array_equal(ds[i].intensity, raw[i][1])
    detached_sp, kept = _pack_scan_records(ds, CANONICAL_ADDUCT_VOCAB)
    assert kept.all()
    for packed in (_joint_packed(js), detached_sp):
        for name in (
            "mz",
            "w",
            "off",
            "ce",
            "adduct_id",
            "domain_id",
            "charge",
            "carrier_mass",
            "carrier_h",
            "precursor_mz",
            "kept",
        ):
            np.testing.assert_array_equal(getattr(packed, name), getattr(served, name))


def test_historical_fit_dropped_the_precursor_and_whole_second_scan_but_retained_absence_veto():
    row = _row()
    js, rmz, ids = joint._scans_from_pretrain_query_row(row, peak_view="legacy-clean")
    ds, raw = detached._scans_from_pretrain_query_row(row, peak_view="legacy-clean")
    assert ids == [100, 102]
    assert _joint_packed(js).mz.tolist() == [121.0]
    packed, kept = _pack_scan_records(ds, CANONICAL_ADDUCT_VOCAB)
    assert kept.tolist() == [True, False]
    assert packed.mz.tolist() == [121.0]
    assert raw[0][0].tolist() == row["scan_raw_mzs"][0]
    assert rmz[1].tolist() == [299.0]
    row.pop("scan_clean_mzs")
    row.pop("scan_clean_ints")
    fallback, _, _ = joint._scans_from_pretrain_query_row(row, peak_view="legacy-clean")
    np.testing.assert_array_equal(_joint_packed(fallback).mz, _serve(row).mz)


def test_misaligned_acquisition_columns_are_rejected():
    row = _row()
    row["scan_ce"].pop()
    for builder in (joint, detached):
        with pytest.raises(ValueError, match="zip"):
            builder._scans_from_pretrain_query_row(row)
    with pytest.raises(ValueError, match="Unknown"):
        joint._scans_from_pretrain_query_row(_row(), peak_view="unregistered")


@pytest.mark.parametrize("old", ["part-000-f1.pt", "chunk_000.npz", "train/bags_shard_0000.pt"])
def test_no_mixed_resume(tmp_path, old):
    path = tmp_path / old
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="legacy-clean"):
        bind_peak_view(tmp_path, "raw")
    bind_peak_view(tmp_path, "legacy-clean")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    bind_peak_view(fresh, "raw")
    (fresh / "part-x.npz").touch()
    bind_peak_view(fresh, "raw")
    with pytest.raises(ValueError, match="conflicts"):
        bind_peak_view(fresh, "legacy-clean")
