"""Literal family resampling, independent of the replay and production score reducers."""

from math import fsum
from statistics import stdev

import numpy as np
import pytest

from scripts.discovery.system_grade import intervals


def _case():
    # Twenty families with both classes, three with just catalogue members,
    # two with just masked answers. Class frequencies also vary inside families.
    rows = []
    for f in range(25):
        if f < 23:
            rows.extend((f, True) for _ in range(1 + f % 4))
        if f < 20 or f >= 23:
            rows.extend((f, False) for _ in range(1 + (f * 5) % 3))
    code, member = np.asarray(rows)[::-1].T
    member = member.astype(bool)
    family = np.array([f"group-{f}" for f in code])
    cells = dict(v13_C1C2=member, c3=~member, nineteen=code < 19, twenty=code < 20)
    RR = np.array([0.0, 1.0, 0.5, 0.25])
    i = np.arange(len(rows))
    scores = {
        "direct": RR[(code + i) % 4],
        "first": np.where(member, RR[code % 4], RR[(3 * code + i) % 4]),
        "second": np.where(member, RR[(code + i * 3) % 4], RR[code % 3]),
        "third": np.where((code < 8) == member, 1.0, 0.0),
        "always": np.ones(len(i)),
        "half": np.full(len(i), 0.5),
    }
    scores["direct_library"] = scores["direct"].copy()
    pairs = [(a, b) for a in ("first", "second", "third") for b in ("direct", "direct_library")]
    pairs.extend([("always", "half"), ("direct_library", "direct")])
    return family, cells, scores, pairs


def _literal(indices, cells, values):
    """One vote per view, even when a resampled family contributes several views."""
    grade = {}
    for name, mask in cells.items():
        selected = [values[i] for i in indices if mask[i]]
        grade[name] = fsum(selected) / len(selected)
    # These denominators must be recomputed after each draw. Families can
    # contribute to both numerators and have different weights in each one.
    grade["exact"] = (17 * grade["v13_C1C2"] + 3 * grade["c3"]) / 20
    return grade


def _quantile(values, q):
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    lo = int(rank)
    return ordered[lo] + (rank - lo) * (ordered[lo + 1] - ordered[lo])


def _copies(family, draws):
    rosters = [[i for i, k in enumerate(family) if k == name] for name in sorted(set(family))]
    n = len(rosters)
    # Only the registered random sequence is shared with the implementation.
    samples = np.random.default_rng(20261211).multinomial(n, [1 / n] * n, size=draws)
    return [
        [i for rows, count in zip(rosters, sample, strict=True) for i in rows * count] for sample in samples
    ]


def test_literal_mixed_family_bootstrap_and_joint_maximum():
    family, cells, scores, pairs = _case()
    copies = _copies(family, draws=257)
    result = intervals(family, cells, scores, pairs, draws=len(copies))
    assert result["n_families"] == 25 and result["draws"] == len(copies)
    assert len({len(rows) for rows in copies}) > 1
    assert result["counts"]["nineteen"]["n"] > 20
    assert result["counts"]["nineteen"]["families"] == 19
    assert result["counts"]["twenty"]["families"] == 20
    for name, values in scores.items():
        for cell, expected in _literal(range(len(family)), cells, values).items():
            assert result["scores"][cell][name] == pytest.approx(expected, abs=1e-13)

    # Compute the paired difference directly on the repeated owner indices.
    # Use all exact contrasts in the same draw, including aliased controls
    # and nonzero constants whose sampling errors must be identically zero.
    expected_se, joint = {}, [0.0] * len(copies)
    for a, b in pairs:
        key = f"{a} - {b}"
        diff = scores[a] - scores[b]
        actual = result["contrasts"][key]
        original = _literal(range(len(family)), cells, diff)
        sampled = [_literal(views, cells, diff) for views in copies]
        for cell, effect in original.items():
            assert actual[cell]["delta"] == pytest.approx(effect, abs=1e-13)
            if cell == "nineteen":
                assert set(actual[cell]) == {"delta"}
                continue
            column = [rep[cell] for rep in sampled]
            limits = [_quantile(column, q) for q in (0.025, 0.975)]
            assert actual[cell]["ci95"] == pytest.approx(limits, abs=1e-13)
            if cell != "exact":
                assert set(actual[cell]) == {"delta", "ci95"}
                continue
            errors = [value - effect for value in column]
            sigma = stdev(errors)
            expected_se[key] = (effect, sigma)
            if sigma:
                joint = [max(m, abs(e) / sigma) for m, e in zip(joint, errors, strict=True)]

    critical = _quantile(joint, 0.95)
    assert result["critical"] == pytest.approx(critical, abs=1e-12)
    for key, (effect, sigma) in expected_se.items():
        exact = result["contrasts"][key]["exact"]
        assert exact["se"] == pytest.approx(sigma, abs=1e-13)
        assert exact["simultaneous95"] == pytest.approx(
            [effect - critical * sigma, effect + critical * sigma], abs=1e-13
        )
    assert result["contrasts"]["always - half"]["exact"]["simultaneous95"] == [0.5, 0.5]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1e-5, 1.001])
def test_impossible_owner_score_rejected_before_sampling(bad):
    family, cells, scores, pairs = _case()
    scores["first"][-1] = bad
    with pytest.raises(ValueError, match="invalid bootstrap scope"):
        intervals(family, cells, scores, pairs, draws=8)


def test_ambiguous_pair_and_noncomplementary_or_empty_reporting_cells():
    family, cells, scores, pairs = _case()
    with pytest.raises(ValueError, match="invalid bootstrap scope"):
        intervals(family, cells, scores, pairs + [pairs[0]], draws=8)
    for wrong in (cells["c3"].astype(int), cells["c3"][:-1], np.zeros(len(family), bool)):
        with pytest.raises(ValueError, match="invalid reporting cell"):
            intervals(family, cells | {"other": wrong}, scores, pairs, draws=8)
    with pytest.raises(ValueError, match="invalid exact mixture"):
        intervals(family, cells | {"c3": np.ones(len(family), bool)}, scores, pairs, draws=8)
