import numpy as np
import pytest

from scripts.discovery import observed_tail_inventory as inv


@pytest.mark.slow(reason="Compile reciprocal pair extraction and check against the signed recurrence kernel")
def test_contacts_and_controls_preserve_order_and_orientation():
    scans = np.array([0, 3])
    peaks = np.arange(4) * 3
    mz = np.array([100, 120, 180.0112334, 100, 120, 180, 100, 120, 180], dtype=float)
    pmz = np.full(3, 250.0)
    carrier = np.array([[1, -1], [1, -1], [0, 1]], np.int32)
    ce = np.zeros((3, 6), dtype=np.float32)
    ce[0, 0], ce[1, 0] = 15, 30
    flags = np.full(len(mz), inv.tag.FRAGMENT, np.uint8)
    flags[[0, 1, 3]] |= inv.tag.RETAINED
    _, ref = inv.tag._link(scans, peaks, pmz, mz, carrier[:, 0], ce, flags, np.ones_like(mz))
    ptr, matches = inv.pairs(scans, peaks, mz, pmz, carrier, ce, flags, ref)
    np.testing.assert_array_equal(ptr, [0, 3])
    np.testing.assert_array_equal(
        matches, [[3, 0, 0, 1, 0, 0, 0], [4, 1, 1, 1, 0, 0, 0], [5, 2, 2, 1, 1, 0, 0]]
    )
    ref[0, 0] += 1
    with pytest.raises(ValueError, match="totals"):
        inv.pairs(scans, peaks, mz, pmz, carrier, ce, flags, ref)


def incidence(marks):
    hits = np.zeros((len(marks), 8), np.uint8)
    for i, mark in enumerate(marks):
        hits[i, :4] = mark[:4]
    return np.array([0, len(hits)], np.int32), hits, np.array([m[4] for m in marks], np.uint8)


@pytest.mark.slow(reason="Compile the sparse K1 and K2 support walker")
def test_support_needs_an_identical_route_on_one_drawing():
    scans = np.array([0, 2])
    peaks = np.array([0, 5, 10])
    ptr = np.array([0, 6], np.int32)
    events = np.array(
        [[i, i + 5, 1 if i == 0 else 2, 1, 0, 1, 0] for i in range(5)] + [[1, 6, 2, 1, 1, 1, 0]], np.int32
    )
    carrier = np.zeros((1, 10), np.int32)
    carrier[0, 9] = 1
    base = (incidence([(0, 2, 1, 4, 0)]), incidence([]), np.arange(10)[None, :], carrier)
    # K1 with a retained anchor, K1 isotope and declared species near misses.
    first = incidence(
        [
            (1, 2, 1, 4, 0),
            (6, 2, 1, 4, 0),
            (3, 2, 1, 4, 1),
            (8, 2, 1, 4, 2),
            (4, 2, 1, 12, 0),
            (9, 2, 1, 12, 0),
        ]
    )
    second = incidence([(2, 81, 2, 1, 1), (7, 81, 2, 1, 1)])
    added = first, second, base[2], carrier
    flags = np.full(10, inv.tag.REPEAT, np.uint8)
    flags[0] |= inv.tag.RETAINED
    starts = np.array([0, 1])
    owner = np.array([0], np.int32)
    rows, state = inv.support(scans, peaks, ptr, events, owner, owner[:, None], base, added, starts, 9, flags)
    np.testing.assert_array_equal(state, [0, 3, 2, 1, 1, 3])
    np.testing.assert_array_equal(rows[0, 0], [1, 8, 8, 8, 4, 2, 2, 1, 2, 8, 2, 1])


def test_moments_weight_nonconstant_groups_equally():
    x = np.array([1, 2, 5, 5, 5, 0, 10])
    y = np.array([2, 1, 1, 2, 3, 0, 30])
    groups = np.array([1, 1, 3, 3, 3, 200_000, 200_000])
    row = inv.moments(dict(x=x), dict(y=y), groups)["y"]
    assert row["active"] == 3 and row["correlation"]["x"]["n"] == 2
    assert row["correlation"]["x"]["r"] == pytest.approx(0)
