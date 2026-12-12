"""Synthetic cross-checks from frozen drawing positions to unique system slots."""

from string import ascii_uppercase

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_assembly, system_grade, system_policy
from scripts.discovery.assembly_union import DENOMINATOR, pad


def _keys(letters):
    return [c * 14 for c in letters]


def _check_ballot(assembly_keys, joint, direct_keys, direct, library):
    offered = system_policy.row(direct_keys, direct, library, assembly_keys, joint)
    assert set(offered) == set(system_grade.ARMS)
    padded = {}
    for method, row in offered.items():
        assert len(row) <= 25 and all(row)
        padded[method] = np.array([list(row) + [""] * (25 - len(row))])
        system_grade.validate_rankings(padded[method], 1)
    # The assembly file encodes missing keys as nulls. No access to an answer is needed.
    tape = pl.DataFrame(
        {
            "molecule_id": ["opaque"] * 25,
            "rank": list(range(1, 26)),
            "mk": [k or None for k in assembly_keys],
        }
    )
    graded, charged = system_grade.assembly_positions(["opaque"], tape)
    assert charged[0].tolist() == [k or "" for k in assembly_keys]
    system_grade.support_counts(np.array([0]), np.asarray(direct_keys), padded, graded)
    return offered


def test_drawing_budget_is_spent_before_metric_key_compaction():
    # Two spellings share a certificate, then two different certificates share
    # one key. A third drawing yields no usable key. X would be drawing 26.
    names = ["first", "other", "invalid", *"BCDEFGHIJKLMNOPQRSTUVWX"]
    ballots = [
        ["first", "alias", None, "other", "invalid", *"BCDEFGHIJKLMNOPQRSTU"],
        [None] * 24 + ["X"],
        names[:25],
        pad([]),
    ]
    graphs = {name: (name.encode(), b"") for name in names}
    graphs["alias"] = graphs["first"]
    # No fragment paths. The actual worker orders just by exact graph votes.
    issued = system_assembly.predict(ballots, None, None, graphs)
    credits = dict(zip(issued["proposals"], issued["vote_numerator"], strict=True))
    assert len(credits) == 26 and "alias" not in credits
    assert credits["first"] == 3 * DENOMINATOR
    assert credits["other"] == DENOMINATOR // 4 + DENOMINATOR
    assert issued["joint"] == names[:25]
    mk = {"first": "A" * 14, "other": "A" * 14, "invalid": None}
    slate = [mk.get(name, name * 14) for name in issued["joint"]]
    scores = np.log([credits[name] / DENOMINATOR for name in issued["joint"]])
    out = _check_ballot(slate, scores, _keys("YZ"), [0.0, 1.0], [1.0, 0.0])
    assert out["assembly"] == _keys("ABCDEFGHIJKLMNOPQRSTUVW")
    assert all("X" * 14 not in row for row in out.values())


def test_assembly_normalization_ignores_blanks_and_later_aliases():
    a, b = _keys("AB")
    slate = [None, a, a, ""] + [None] * 20 + [b]
    joint = np.full(25, np.nan)
    joint[[1, 2, 24]] = [0.0, -0.01, -0.02]
    incumbent = np.log([0.975, 0.025])
    out = _check_ballot(slate, joint, _keys("DE"), incumbent, incumbent[::-1])
    # The second incumbent has posterior .02375. With two distinct keys,
    # B gets .02475, but a second vote for A would drop it below the incumbent.
    assert out["mixture"] == _keys("DABE")
    assert out["mixture_library"] == _keys("EABD")
    assert out["assembly"] == [a, b]
    joint[2] = 1000.0
    assert _check_ballot(slate, joint, _keys("DE"), incumbent, incumbent[::-1]) == out


def test_mixture_can_recover_a_retained_key_beyond_the_direct_cutoff():
    keys = _keys(ascii_uppercase)
    logits = np.r_[np.zeros(25), -0.1]
    out = _check_ballot([keys[0], keys[-1]] + [None] * 23, np.zeros(25), keys, logits, logits)
    assert out["direct"] == keys[:25]
    assert out["assembly"] == [keys[0], keys[-1]]
    # Half the reserve alone (.025) cannot beat any top 25 incumbent.
    # Recovering Z requires adding its original probability from below rank 25.
    assert out["mixture"] == out["confirm"] == [keys[0], keys[-1], *keys[1:24]]
    assert out["new_only"] == out["tail"] == out["interleave"] == keys[:25]


@pytest.mark.parametrize("blank", ["", None])
def test_empty_assembly_leaves_each_incumbent_unchanged(blank):
    out = _check_ballot([blank] * 25, [np.nan] * 25, _keys("ZA"), [0.0, 1.0], [1.0, 0.0])
    assert out["assembly"] == []
    assert out["mixture_library"] == out["direct_library"] == _keys("ZA")
    assert all(
        row == _keys("AZ")
        for k, row in out.items()
        if k not in {"assembly", "direct_library", "mixture_library"}
    )


@pytest.mark.parametrize(("n_keys", "n_scores"), [(24, 24), (24, 25), (25, 26), (26, 26)])
def test_source_truncation_cannot_be_hidden_by_aliases(n_keys, n_scores):
    with pytest.raises(ValueError):
        system_policy.row(_keys("D"), [0.0], [0.0], ["A" * 14] * n_keys, np.zeros(n_scores))
