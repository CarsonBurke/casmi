"""Independent synthetic checks of the development reader's conditional cross-fits."""

import numpy as np
import pytest

from scripts.discovery import choice_model
from scripts.discovery import free_pricing_features as evidence
from scripts.discovery.direct_issue import DIRECT


def fixture(*, neutral=False):
    # Family 2 crosses both library and fold boundaries. Family 8 contains
    # two excluded acquisitions, one from each side of the receiving split.
    family = np.array([0, 1, 2, 3, 4, 2, 5, 6, 7, 8, 8, 9])
    active = family != 8
    width = np.array([2, 3, 2, 27, 3, 2, 3, 3, 2, 3, 2, 3])
    owner = np.repeat(np.arange(len(width)), width)
    start = width.cumsum() - width
    j = np.arange(len(owner)) - start[owner]
    correct = np.array([1, 0, 1, 25, 0, -1, 2, 1, -1, 0, 1, 2])
    y = j == correct[owner]
    x = np.zeros((len(owner), len(DIRECT)))
    x[:, 0] = -np.log1p(j)
    x[:, 2] = (j == 1) & (owner != 3)
    x[:, 6] = -((owner + j) % 3) / 3
    # Query 3 had no writer at original issue. Search ranks 25 and 26 tie.
    fallback = np.where(owner == 3, -j, np.nan)
    fallback[start[3] + 25] = -24
    outside = np.column_stack([np.ones(len(width)), np.log(width), np.arange(len(width)) / 10])
    menu = choice_model.Menu(owner, start, {"direct": x}, {"direct": outside}, fallback)
    keys = np.array(["A" * 12 + chr(65 + v // 26) + chr(65 + v % 26) for v in j])

    def writer(offset):
        offers = np.full((len(start), 16), "", dtype="U14")
        scores = np.full(offers.shape, np.nan)
        route = np.full(offers.shape, -1, int)
        if not neutral:
            offers[:, 0] = keys[start + offset]
            scores[:, 0] = -np.arange(1, len(start) + 1) / 3
            route[:, 0] = np.arange(len(start)) % 3
        return evidence.project(keys, start, offers, scores, route)

    return evidence.augment(menu, writer(1), writer(0)), y, family, active


def fit(menu, y, family, axis, active):
    return choice_model.crossfit(menu, y, family, axis, active, arms=evidence.METHODS)


@pytest.mark.parametrize(
    "axis,receiving",
    [
        (np.array([0, 1, 0, 0, 2, 1, 1, 2, 2, 0, 1, 2]), 0),
        (np.array(list("abaacbbccabc")), "a"),
    ],
)
def test_externally_excluded_rows_and_cross_axis_relatives_cannot_affect_fits(axis, receiving):
    menu, y, family, active = fixture()
    rr, trained = fit(menu, y, family, axis, active)
    row = trained[str(receiving)]
    assert (row["train"], row["test"], row["purged"]) == (6, 3, 1)
    # Independent row selection, including the unlabeled outside event at q8.
    train = np.array([1, 4, 6, 7, 8, 11])
    slots = np.isin(menu.owner, train)
    starts = np.flatnonzero(np.r_[True, np.diff(menu.owner[slots]) != 0])
    for name in evidence.METHODS:
        beta = choice_model.fit(menu.x[name][slots], menu.outside[name][train], starts, y[slots])
        np.testing.assert_array_equal(row["weights"][name], beta)
        assert rr[name].shape == (10,)
        np.testing.assert_array_equal(rr[name][[5, 8]], [0.0, 0.0])
        assert rr[name][3] == pytest.approx(0.5 / 25)

    # Poison the two excluded owners, then the entire receiving partition
    # and its nonreceiving relative. No last-stage calibration may see them.
    for owners in ([9, 10], [0, 2, 3, 5]):
        touched = np.isin(menu.owner, owners)
        y[touched] = False
        y[menu.start[owners]] = True
        for design in menu.x.values():
            design[touched, 6] += 4
        menu.outside["direct"][owners] += 3
        again, replacement = fit(menu, y, family, axis, active)
        assert replacement[str(receiving)] == row
        if owners == [9, 10]:
            assert replacement == trained
            for name in evidence.METHODS:
                np.testing.assert_array_equal(again[name], rr[name])
        else:
            assert replacement != trained  # positive control, poison is observable off-fold


def test_silent_writers_reduce_to_unmodified_direct_including_outside_calibration():
    menu, y, family, active = fixture(neutral=True)
    axis = np.array(list("abaacbbccabc"))
    rr, fits = fit(menu, y, family, axis, active)
    for name in ("native", "free", "both"):
        np.testing.assert_array_equal(rr[name], rr["direct"])
        assert not menu.x[name][:, len(DIRECT) :].any()
        for row in fits.values():
            beta = np.asarray(row["weights"][name])
            np.testing.assert_allclose(
                np.r_[beta[: len(DIRECT)], beta[-3:]], row["weights"]["direct"], atol=1e-7
            )
            assert not beta[len(DIRECT) : -3].any()
