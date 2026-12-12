"""No model, corpus, or candidate names. Exact reconstruction of native v8 ragged output."""

import numpy as np
import polars as pl
import pytest

from casmi.forward.peak_comparative import pack_bag_per_peak
from scripts.v34.slate_inputs import schedule
from scripts.v35 import common_forward as cf
from scripts.v35 import common_forward_export as ex


@pytest.fixture
def example():
    owner = np.array([0, 0, 1, 1])
    scan_owner = np.array([1, 0, 0])
    rows = np.array([9, 4, 1, 8])
    d = schedule(owner, rows, scan_owner, 2)
    d.update(scan_owner=scan_owner, owner=owner, mol_rows=rows)
    table = pl.DataFrame(
        {
            "ms2_mzs": [[81.0, 57.0], [35.0], [42.0, 66.0, 72.0]],
            "ms2_normalized_intensities": [[0.1, 1.0], [1.0], [0.45, 1.0, 0.01]],
            "precursor_mz": [101.0, 105.0, 127.0],
            "instrument_type": ["qtof", "timstof", "orbitrap"],
            "adduct": ["[M+H]+", "[M+H]+", "[M+Na]+"],
            "collision_energy_ev": [[35.0, 0.0, 10.0], [None], [10.0, 40.0]],
        }
    )
    scans, mapped = ex.scans(table, scan_owner, 2)
    assert scans[1][0].ce == (35.0, 10.0) and scans[0][0].ce == ()
    sp, _ = ex.engine._pack_scan_records(sum(scans, []), ("[M+H]+", "[M+Na]+"))
    inst_cand = np.array([2, 1, 1, 3, 0, 0])
    sid = np.array([2, 0, 1, 2, 0, 1])
    off = np.r_[0, np.diff(sp.off)[sid].cumsum()]
    pp = dict(
        packed_sp=sp,
        inst_cand=inst_cand,
        inst_spec=sid,
        inst_q=owner[inst_cand],
        inst_spos=np.array([0, 0, 1, 0, 0, 1]),
        inst_pk_off=off,
        q_valid_sids=[np.array([0, 1]), np.array([2])],
        inst_bilat=np.array([3.0, 1.0, -3.0, 10.0, 4.0, 2.0]),
    )
    for i, k in enumerate(cf.OBS):
        pp[k] = (np.arange(off[-1], dtype=np.float32) + i) / 20.0
    for i, k in enumerate(cf.CAND):
        pp[k] = np.arange(len(owner), dtype=np.float32) + i
    stats = dict(
        per_peak=pp,
        ll_fwd_max=np.array([4.0, 1.0, 3.0, 10.0]),
        ll_fwd_mh_mean=np.array([4.0, 1.0, 3.0, 10.0]),
        ll_fwd_nonmh_mean=np.array([2.0, -3.0, np.nan, np.nan]),
    )
    return d, mapped, np.array([6.0, -2.0, 3.0, 10.0]), stats, np.array([True, True, False])


def test_reordered_inputs_match_native_reader_exactly(example):
    d, _, total, stats, _ = example
    out, sp = cf.align(*example)
    np.testing.assert_array_equal(sp.mz, [57.0, 81.0, 35.0, 42.0, 66.0, 72.0])
    np.testing.assert_array_equal(sp.off, [0, 2, 3, 6])
    native = stats["per_peak"]
    restored = cf.per_peak(d | out, sp)
    for q in range(2):
        slots = np.flatnonzero(d["owner"] == q)
        for cap in (2, 256):
            a, b = (
                pack_bag_per_peak(pp, q, slots, np.array([2, 2]), total[slots], max_peaks=cap)
                for pp in (native, restored)
            )
            assert a.keys() == b.keys()
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])


def test_swapped_acquisitions_fail_closed(example):
    pp = example[3]["per_peak"]
    pp["inst_spec"][[1, 2]] = pp["inst_spec"][[2, 1]]
    with pytest.raises(ValueError, match="scan or candidate mismatch"):
        cf.align(*example)


def test_adduct_stratum_means_include_nan_only_for_absent_strata(example):
    example[3]["ll_fwd_nonmh_mean"][3] = 0.0
    with pytest.raises(AssertionError):
        cf.align(*example)


def test_changed_peak_offsets_rejected(example):
    example[3]["per_peak"]["inst_pk_off"][2] += 1
    with pytest.raises(ValueError, match="peak axis drift"):
        cf.align(*example)
