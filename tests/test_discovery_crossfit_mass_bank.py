from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import crossfit_mass_bank as bank


def example():
    widths = np.array([1, 4, 36, 95, 1560])
    off = np.r_[0, widths.cumsum()]
    group = np.array([0, 1, 1, 2, 3, 4, 4])
    formula = np.zeros((len(widths), 16), np.int16)
    formula[:, 0] = [7, 8, 5, 1, 2]
    owners = np.arange(len(group), dtype=np.uint32)
    start = off[:-1] * 2 + 100
    source = SimpleNamespace(owners=owners, formula=formula, off=off, group=group, rep_start=start)
    targets = np.array([0, 1, -1, off[2], off[3], off[4], off[4] + 100])
    ids = np.arange(128)
    sid = np.where(ids < widths[group, None], start[group, None] + ids, -1)
    return source, targets, sid


def test_maps_cross_no_measured_witness_and_never_repeat_within_pass():
    source, targets, sid = example()
    x, stats = bank.build(source, targets, sid)
    assert stats["fallback"] == 0
    assert not np.intersect1d(x.slots, targets).size
    assert np.all(x.maps[:, -1] == len(x.slots))
    for i, g in enumerate(x.groups):
        physical = source.group[i]
        lo, hi = source.off[physical : physical + 2]
        eligible = np.setdiff1d(np.arange(lo, hi), targets)
        assert x.population[g] == len(eligible)
        head = x.prefix[i]
        np.testing.assert_array_equal(x.slots[head[head < len(x.slots)]], eligible[: bank.DEPTH])
        schedule = x.slots[x.maps[:, x.off[g] : x.off[g + 1]]]
        assert np.isin(schedule, eligible).all()
        assert (np.diff(np.sort(schedule, axis=1), axis=1) > 0).all()
        assert np.unique(schedule).size == min(len(eligible), bank.K * bank.EPOCHS)
        if len(eligible) <= bank.K:
            np.testing.assert_array_equal(schedule, np.tile(eligible, (bank.EPOCHS, 1)))


def test_uniform_stream_never_depends_on_head_order():
    source, targets, sid = example()
    x, _ = bank.build(source, targets, sid)
    changed = sid.copy()
    changed[-1] = changed[-1, ::-1]
    y, _ = bank.build(source, targets, changed)
    np.testing.assert_array_equal(x.slots[x.maps[:, :-1]], y.slots[y.maps[:, :-1]])
    assert not np.array_equal(x.slots[x.heads[-1]], y.slots[y.heads[-1]])


def test_censoring_requires_verified_fallback():
    source, targets, sid = example()
    with pytest.raises(ValueError, match="censored"):
        bank.build(source, targets, sid[:, :16])

    def complete(which):
        return (-np.arange(np.diff(source.off)[source.group[i]], dtype=np.float32) for i in which)

    first, _ = bank.build(source, targets, sid)
    y, stats = bank.build(source, targets, sid[:, :16], complete=complete)
    assert stats["fallback"] == 4
    for k in bank.TYPES:
        np.testing.assert_array_equal(getattr(first, k), getattr(y, k))
    sid[-1, 1:3] = sid[-1, 2:0:-1]
    with pytest.raises(ValueError, match="inconsistent"):
        bank.build(source, targets, sid[:, :16], complete=complete)


def test_cross_formula_and_repeated_answer_rejected():
    source, targets, sid = example()
    changed = targets.copy()
    changed[2] = targets[1]
    with pytest.raises(ValueError, match="duplicate"):
        bank.build(source, changed, sid)
    sid[0, 0] = sid[-1, 0]
    with pytest.raises(ValueError, match="foreign"):
        bank.build(source, targets, sid)
