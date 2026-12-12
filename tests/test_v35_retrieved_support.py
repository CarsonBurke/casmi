import json

import numpy as np
import pytest

from scripts.v35.retrieved_support import bounds


def test_certified_and_literal_labels_and_possible_aliases_are_distinct():
    # Complete hit, filtered hit, lost literal, possible alias, confirmed miss.
    report = bounds(
        [0, 2, 4, 5, 5, 5],
        [0, 0, -1, -1, -1],
        {"full": ([0, 0, 1, 0, 9], None), "source": ([0, 0, 0, 1, 9], None)},
        full_width=[2, 3, 2, 1, 0],
        full_present=[True, True, True, False, False],
    )
    assert report["owners"] == 5 and list(report["counts"].values()) == [1] * 5
    assert report["reach"] == dict(certified=0.4, literal=0.6, canonical=[0.4, 0.8])
    row = report["rr25"]["full"]
    assert row["certified"] == pytest.approx(1.75 / 5)
    assert row["frozen_rivals_only"] == pytest.approx([1.25 / 5, 1.75 / 5])
    assert row["frozen_literal"] == pytest.approx([1.75 / 5, 2.75 / 5])
    assert row["frozen_canonical"] == pytest.approx([1.25 / 5, 3.75 / 5])
    assert row["rerank_literal"] == pytest.approx([(1.25 + 1 / 3) / 5, 2.75 / 5])
    assert row["rerank_canonical"] == pytest.approx([(0.75 + 1 / 3) / 5, 3.75 / 5])
    pair = report["paired_rr25"]["full - source"]
    assert pair["certified"] == pytest.approx(0.1)
    assert pair["frozen_rivals_only"] == pytest.approx([0, (1 - 1 / 3) / 5])
    assert pair["frozen_literal"] == pytest.approx([-0.5 / 5, (1.5 - 1 / 3) / 5])
    # A singleton can change marginal scores but cannot separate readers.
    assert pair["frozen_canonical"] == pair["frozen_literal"]
    assert pair["rerank_canonical"] == pytest.approx([-(0.5 + 2 / 3) / 5, (0.5 + 2 / 3) / 5])
    json.dumps(report, allow_nan=False)


def test_tie_and_insertions_cross_cutoff_in_original_logit_units():
    x = np.r_[np.full(23, 200), 100.0, 100.0005, 99.9995]
    row = bounds([0, 26], [23], {"full": (x, None)}, full_width=[27], full_present=[True])["rr25"]["full"]
    assert row["certified"] == pytest.approx((1 / 24 + 1 / 25) / 3)
    assert row["frozen_rivals_only"] == pytest.approx([1 / 75, row["certified"]])
    assert row["rerank_canonical"] == [0.0, 1.0]


def test_no_certified_slots_and_unknown_identity_do_not_create_guaranteed_credit():
    report = bounds(
        [0, 0, 0],
        [-1, -1],
        {"full": ([], None), "source": ([], None)},
        full_width=[25, 26],
        full_present=[True, True],
    )
    assert report["reach"] == dict(certified=0.0, literal=1.0, canonical=[0.0, 1.0])
    row = report["rr25"]["full"]
    assert row["frozen_literal"] == [1 / 50, 1.0]
    assert row["frozen_canonical"] == [0.0, 1.0]
    assert report["paired_rr25"]["full - source"]["frozen_canonical"] == [-0.98, 0.98]


def test_unchanged_slates_leave_no_uncertainty_even_for_ties():
    report = bounds(
        [0, 0, 2, 2, 3],
        [-1, 0, -1, -1],
        {"full": ([0, 0, 1], None)},
        full_width=[0, 2, 0, 1],
        full_present=[False, True, False, False],
    )
    assert report["reach"]["canonical"] == [0.25, 0.25]
    row = report["rr25"]["full"]
    for key, value in row.items():
        if key != "certified":
            assert value == [row["certified"]] * 2


@pytest.mark.parametrize(
    "offsets,target,width,literal,x",
    [
        ([0, 1], [0], [1], [False], [0]),
        ([0, 1], [-1], [1], [True], [0]),
        ([0, 1], [0], [0], [True], [0]),
        ([0, 1], [1], [2], [True], [0]),
        ([0, 1], [0], [1], [True], [np.inf]),
        ([0, 1], [0], [1], [True], []),
        ([0, 1], [0], [1], [1], [0]),
        ([0, 1, 0], [0], [1], [True], [0]),
    ],
)
def test_reject_impossible_support(offsets, target, width, literal, x):
    with pytest.raises(ValueError):
        bounds(offsets, target, {"full": (x, None)}, full_width=width, full_present=literal)
