from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import analog_memory as am
from casmi.models.retrieval import reflib_v2 as ref


def bags(rows):
    out = np.zeros((len(rows), am.PEAKS, 16), np.float32)
    for i, (prec, peaks, pol) in enumerate(rows):
        for j, mz in enumerate(peaks):
            out[i, j, :8] = [mz, prec - mz, prec, 1 / len(peaks), 1, 0, 0, pol]
    return out


def raw(rows):
    m = np.concatenate([np.asarray(peaks, np.float64) for _, peaks, _ in rows])
    return SimpleNamespace(
        starts=np.arange(len(rows) + 1),
        pmz=np.array([t[0] for t in rows], float),
        negative=np.array([pol < 0 for _, _, pol in rows]),
        scans=np.arange(len(rows)),
        offsets=np.r_[0, np.cumsum([len(p) for _, p, _ in rows])],
        mz=m,
        power=np.ones(len(m), np.float32),
    )


def assignment(x):
    p = am.project(x)
    t = np.empty(am.PEAKS, np.int8)
    s = am.align(x[0], x[1], p.order[0], p.order[1], p.power[0], p.power[1], t)
    return t, s


def test_unique_directions_and_no_capacity_reuse():
    a = (150.0, [50.0, 70.0], 1)
    t, s = assignment(bags([a, (175.0, [50.0, 95.0], 1)]))
    assert t[:2].tolist() == [1, -2] and np.count_nonzero(t) == 2
    assert s == pytest.approx([0.5, 0.5, 1.0, 2])
    t, s = assignment(bags([a, a]))
    assert t[:2].tolist() == [1, 2] and s == pytest.approx([1.0, 0.0, 1.0, 2])
    t, s = assignment(bags([a, (170.0, [70.0], 1)]))
    assert s[3] == 1 and np.count_nonzero(t) == 1
    t, s = assignment(bags([a, (150.0, [50.0, 70.0], -1)]))
    assert s[3] == 0 and not t.any()


def test_duplicate_mass_not_duplicated_in_index_and_no_owner_leakage():
    base = [(150.0, [50.0, 70.0, 70.0], 1), (200.0, [50.0, 120.0], 1), (150.0, [50.0, 55.0], 1)]
    x = bags(base + [(150.0, [50.0, 55.0], 1)])
    p = am.project(x)
    assert (p.cells[0] >= 0).sum() == 4
    assert np.square(p.weight[0]).sum() == pytest.approx(1)
    index = am.make_index(p, np.array([0, 1]))
    first, weight = am.lookup(index, p, np.array([2]), 2)
    assert first[0, 0] == 0 and (first < 2).all()
    assert weight[0, 0] > weight[0, 1]
    subset = am.project(x[:3])
    subset_index = am.make_index(subset, np.array([0, 1]))
    assert all(np.array_equal(a, b) for a, b in zip(index, subset_index, strict=True))
    with pytest.raises(ValueError, match="physical order"):
        am.make_index(p, np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="depth"):
        am.lookup(index, p, np.array([2]), 3)


def test_copy_guard_agrees_with_shared_rule_for_carrier_shift():
    delta = ref.COPY_ADDUCT_DELTAS_POS[0]
    r = [
        (200.0, [45.0, 68.0, 90.0, 130.0], 1),
        (200.0 + delta, [45.0, 68.0, 90.0, 130.0], 1),
        (200.0, [45.0, 68.0, 90.0, 130.0], -1),
        (200.0, [45.0, 81.0, 90.0, 127.0], 1),
        (210.123, [45.0, 68.0, 90.0, 130.0], 1),
    ]
    source = raw(r)
    lib = SimpleNamespace(
        precursor_mz=source.pmz,
        is_neg=source.negative,
        peak_off=source.offsets,
        peak_mz=source.mz,
        peak_in=source.power,
    )
    lib._sims = ref.Reflib._sims.__get__(lib)
    q = ref.prepare([ref.Scan(source.mz[:4], source.power[:4], 200.0, False)])
    documented = ref.is_query_copy_mask(lib, q, source.scans)
    seen = [am.copy_pair(am._tuple(source), am._tuple(source), 0, i) for i in range(len(r))]
    assert np.array_equal(documented, seen) and seen[:4] == [True, True, False, False]


def test_veto_whole_reference_before_final_selection():
    r = [
        (200.0, [45.0, 68.0, 90.0, 130.0], 1),
        (200.0, [45.0, 68.0, 90.0, 130.0], 1),
        (200.0, [45.0, 68.0, 90.0, 130.0], -1),
        (200.0, [45.0, 81.0, 90.0, 127.0], 1),
    ]
    x = bags(r)
    p = am.project(x)
    source = raw(r)
    index = am.make_index(p, np.array([1, 2, 3]))
    ids, coarse = am.lookup(index, p, np.array([0]), 3)
    z = am.select(np.array([0]), ids, x, x, p, p, source, source, coarse, 2)
    assert z.rows.tolist() == [[3, -1]] and z.copies.tolist() == [1]
    assert np.array_equal(z.assignments[0, 0, :4], [1, 0, 3, 0])
    assert not z.features[0, 1].any() and not z.assignments[0, 1].any()
