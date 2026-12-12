import numpy as np
import pytest

from scripts.discovery import observed_tail_contrast as bands
from scripts.discovery import observed_tail_contrast_audit as audit


def hit(d, c, p=0):
    data = np.array([p, 2, 1, 4, 0, 0, 0, 0], np.uint8)
    data[4:] = np.array([d, c], "<i2").view(np.uint8)
    return data


def test_mass_residual_sign_and_opposite_change_in_complement():
    def names(d, c, *correction):
        row = bands.passband(hit(d, c), 100.0, 300.0, *correction)
        return {k for j, k in enumerate(bands.FIELDS) if row & (1 << j)}

    assert names(0, 0) == {"broad", "direct", "joint", "cal_direct", "cal_joint"}
    assert names(-1123, 1123) == {"broad", "plus", "cal_plus", "direct_plus", "cal_direct_plus"}
    assert names(1123, 1123) == {"broad", "direct_minus", "cal_direct_minus"}
    assert names(70, -50, 0.0007, 0.0002) == {"broad", "cal_direct", "cal_joint"}
    assert names(-32768, 0) == {"broad"}
    assert names(0, 32767) == {"broad", "direct", "cal_direct"}


@pytest.mark.slow(reason="Compile connected component extraction")
def test_components_do_not_count_retained_or_ambiguous_connections():
    peaks = np.array([0, 4, 7, 9], np.int32)
    flags = np.zeros(9, np.uint8)
    flags[6] |= audit.prior.tag.RETAINED
    events = np.zeros((7, 7), np.int32)
    events[:, :2] = [[0, 4], [4, 7], [5, 1], [2, 8], [5, 8], [3, 6], [7, 6]]
    events[-1, 4] = 1
    ids, n, retained, duplicate = audit._components(peaks, flags, events)
    assert (n, retained, duplicate) == (1, 1, 1)
    np.testing.assert_array_equal(ids, [0, -1, -1, -1, 0, -1, -1, 0, -1])


def test_routes_require_carrier_charge_and_retained_species():
    h = hit(0, 0)
    identity = audit._identity
    assert identity(h, 0, 0, 1, 1, 0) == identity(h, 0, 0, 3, 1, 2)
    assert identity(h, 0, 0, 1, 1, 0) != identity(h, 0, 0, 1, -1, 0)
    assert identity(h, 1, 0, 1, -1, 2) != identity(h, 1, 0, 1, -1, 3)
    h[3] |= 8
    assert identity(h, 0, 0, 1, 1, 0) != identity(h, 0, 0, 3, 1, 0)


def columns(occurrences, items):
    off = np.array([0, *(np.cumsum([len(v) for v in items]))], np.int32)
    rows = np.stack([r for slot in items for r in slot])
    first = off, rows, np.zeros(len(rows), np.uint8)
    second = off * 0, rows[:0], first[2][:0]
    ids = np.asarray(occurrences, np.int32)[None]
    return first, second, ids, ids * 0, np.ones_like(ids, np.int8), np.zeros_like(ids, np.int8)


@pytest.mark.slow(reason="Compile route-specific sparse comparison and same-formula paired controls")
def test_repeated_pair_needs_identical_passband_and_candidate():
    base = columns([0], [[hit(0, 0)], [hit(0, 0)], [hit(0, 0)]])
    added = columns([1, 2], [[hit(0, 0), hit(0, 0, 1)], [hit(0, 0), hit(-1123, 1123, 1)], [hit(0, 0)]])
    values = np.array([[100, 200, 0, 0, 0]] * 3, float)
    z = np.array([0], np.int32)
    span = np.array([0, 1], np.int32)
    core, active, anchored = audit.contrast(
        np.array([0, 3], np.int32),
        z,
        np.array([[0, 1, 2]], np.int32),
        np.array([-1, 0, 0], np.int32),
        span,
        span,
        np.array([[1, 2]], np.int32),
        values,
        span,
        base,
        added,
        2,
    )
    assert active[0, 0] & 4
    np.testing.assert_array_equal(active[0, 1:], [1, 0])
    np.testing.assert_array_equal(anchored, active)
    summary = audit._summary(np.array([[4, 4, 4]], np.int32), span, core, active)
    ties = summary["ties"]["tied_joint"]
    assert ties["total"] == 3 and ties["owners"] == 1
    assert ties["separated"][:5] == [2, 2, 2, 0, 0]
    assert ties["primary_minus_null"] == pytest.approx(2 / 3)
