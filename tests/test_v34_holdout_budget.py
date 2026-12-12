"""Synthetic metadata only. No archive, journal or holdout reads."""

import numpy as np
import pytest

from scripts.posterior.selection import MASKED, MEMBER, held_choices
from scripts.v34.holdout_budget import require_clean_candidate


def cohort():
    # Owner 1 links 0 to 2, even though 1 is outside the selection mix.
    # Its second view also links 3. Owner 4 is independent.
    return dict(
        original=[0, 0, 2, 3, 4, 5],
        view_qids=[0, 1, 2, 1, 3, 4, 5],
        view_families=["a", "b", "b", "c", "c", "d", "e"],
        held=np.arange(6) == 0,
        fit=np.arange(6) == 4,
        selection=np.arange(6) == 4,
        disclosed=np.arange(6) == 4,
    )


def test_archived_fold_choice_can_depend_on_a_held_relative():
    # Each archived panel family belongs to just one fold. After closure
    # owner 2 is a relative of held owner 0 and can decide its winning arm.
    fold = np.array([0, 1, 1, 1, 2, 2])
    cells = {
        MEMBER: np.array([False, False, True, False, True, False]),
        MASKED: np.isin(np.arange(6), [0, 5]),
    }
    rr = np.zeros((6, 2))
    rr[2] = [1, 0]
    assert held_choices(fold, cells, rr)[0] == 0
    rr[2] = [0, 1]
    assert held_choices(fold, cells, rr)[0] == 1
    metadata = cohort()
    metadata["selection"] = (fold != 0) & (cells[MEMBER] | cells[MASKED])
    with pytest.raises(ValueError, match="selection overlaps"):
        require_clean_candidate(**metadata)


@pytest.mark.parametrize("route", ["fit", "selection", "disclosed"])
@pytest.mark.parametrize("owner", [0, 1, 2, 3])
def test_direct_and_transitive_exposure(route, owner):
    metadata = cohort()
    require_clean_candidate(**metadata)
    metadata[route][owner] = True
    with pytest.raises(ValueError, match=route):
        require_clean_candidate(**metadata)


@pytest.mark.parametrize(
    "change",
    [
        dict(held=[False] * 6),
        dict(fit=None),
        dict(disclosed=np.ma.masked_all(6, dtype=bool)),
        dict(view_families=["a", "b", np.nan, "c", "c", "d", "e"]),
        dict(disclosed=[False] * 4),
        dict(selection=[0] * 6),
        dict(view_qids=[0, 1, 2, 1, 3, 4, -1]),
        dict(view_families=["a", "b"]),
        dict(original=[0, 0, None, 3, 4, 5]),
    ],
)
def test_unknown_exposure_is_not_clean(change):
    with pytest.raises(ValueError):
        require_clean_candidate(**(cohort() | change))
