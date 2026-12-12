"""Seam tests for sparse FIT carrier and geometry reuse."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_observed_two_channel import _inputs

from scripts.discovery import fit_routes_two_match as engine
from scripts.discovery import ion_two_cut_raw as raw
from scripts.discovery import observed_bridge_channel as first
from scripts.discovery import observed_two_channel as second


@pytest.mark.slow(reason="first LLVM compile of signed physical gather")
@pytest.mark.parametrize("shared", [0, 1, 2])
def test_sorted_mixed_reuse(shared):
    virtual, inventory = _inputs()
    s = virtual.source
    # The old catalogue ends at the selected point. The suffix is new.
    if shared == 1:
        # Keep the triangle as old to exercise a non-prefix merge.
        old = replace(s, sid=s.sid[[0, 2]], whole=s.whole[[0, 2]], cut_off=np.zeros(3, np.int32))
        off = np.array([0, 0, 3], np.int32)
        a = replace(inventory, ring_off=off, exposure=inventory.exposure[[0, 2]])
        fresh = [1]
    else:
        old = replace(s, sid=s.sid[: shared + 1])
        a = inventory
        fresh = list(range(shared + 1, 3))
    n = len(fresh)
    ring = int(inventory.ring_off[-1]) if 2 in fresh else 0
    new_off = np.zeros(n + 1, np.int32)
    new_off[-1] = ring
    b = SimpleNamespace(
        sid=s.sid[fresh],
        ring_off=new_off,
        ring=inventory.ring[:ring],
        group=inventory.group[:ring],
        exposure=inventory.exposure[fresh],
    )
    archive = SimpleNamespace(bridge=old)
    rows = engine.coordinates(virtual, archive, b)
    check = engine.merge(rows, np.diff(virtual.cut_off), a, b)
    for name in ("ring_off", "ring", "group", "exposure"):
        np.testing.assert_array_equal(getattr(check, name), getattr(inventory, name))
    if shared == 2:
        crossed = replace(virtual, source=replace(s, mask=np.flip(s.mask, 0).copy()))
        with pytest.raises(ValueError, match="coordinates changed"):
            engine.coordinates(crossed, archive, b)
    else:
        b.sid = b.sid + 1
        with pytest.raises(ValueError, match="novel drawing"):
            engine.coordinates(virtual, archive, b)


@pytest.mark.slow(reason="first LLVM compile of local pair and channel paths")
@pytest.mark.parametrize("shift", [0, 1, 2])
def test_ordered_reuse_does_not_change_any_events(shift):
    original, inventory = _inputs(shift)
    s = original.source
    # Common and novel offers share an owner. Include an empty owner.
    old = SimpleNamespace(bridge=s, paths=raw.assign(s, inventory))
    new = first.condition(replace(s, index=np.array([[2, 1], [1, 2], [0, 0]], np.int32)))
    expected = second.assign(new, inventory)
    slots = np.arange(len(s.sid), dtype=np.int32)
    same = np.all(new.values == s.values[new.owner], (1, 2)) & ~np.any(new.heavy, 1)
    cache = engine.first._shared(new.index, s.index, slots, new.owner, same)
    assert np.any(cache >= 0) == (shift == 0)
    for i in range(len(new.owner)):
        off, hits, isotope = engine.project(new, inventory, cache, old, i, i + 1)
        where = expected.off[i * 2 : i * 2 + 3]
        np.testing.assert_array_equal(off, where - where[0])
        np.testing.assert_array_equal(hits, expected.hits[where[0] : where[-1]])
        np.testing.assert_array_equal(isotope, expected.isotope[where[0] : where[-1]])
    bad = cache.copy()
    bad[new.position == 0] = 0
    with pytest.raises(ValueError, match="crossed cached"):
        engine.project(new, inventory, bad, old, 0, len(new.owner))
