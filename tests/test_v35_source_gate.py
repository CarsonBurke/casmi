import numpy as np
import pytest

from scripts.v35.source_gate import READERS, transfer
from scripts.v35.source_gate_grade import place


def solve(d, gen, p, f=None):
    start, owner = np.zeros(1, int), np.zeros(len(d), int)
    p = np.array(p, dtype=np.float64)
    if p.ndim == 1:
        p = np.tile(p, (3, 1))
    fields = dict(zip(READERS, p, strict=True))
    return transfer(
        start, owner, owner if f is None else np.array(f), np.array(gen, bool), np.array(d, float), fields
    )


def test_margins_and_source_reversals_preserve_each_conditional_distribution():
    d = np.array([6.0, 4.0, 3.0, 5.0, 2.0])
    gen = np.array([False, False, False, True, True])
    # Catalogue B over A under all mixtures. The two endpoints must both
    # prefer generation, so the tighter bound comes from comparing it to B.
    p = [[0, 4, 0, 9, 0], [0, 4, 0, 6, 0], [0, 6, 0, 11, 0]]
    result = solve(d, gen, p)
    one = result.values["within"]
    np.testing.assert_array_equal(one, [4.0, 6.0, 3.0, 5.0, 2.0])
    assert result.shifts[0] == 1.5
    joint = result.values["joint"]
    assert joint[3] - joint[1] == 0.5
    for m in (gen, ~gen):

        def profile(a, m=m):
            x = np.exp(a[m])
            return np.sort(x / x.sum())

        np.testing.assert_allclose(profile(joint), profile(d))
    p[2][3] = 6
    assert solve(d, gen, p).shifts[0] == 0


def test_source_abstains_on_ties_solo_or_different_formula_and_caps_strong_evidence():
    assert solve([4, 3], [0, 1], [0, 100]).shifts[0] == 2
    assert solve([4, 3], [1, 0], [0, 100]).shifts[0] == -2
    assert solve([4, 3], [0, 1], [0, 100], [0, 1]).shifts[0] == 0
    assert solve([4, 4], [0, 1], [0, 100]).shifts[0] == 0
    assert solve([4, 4, 3], [0, 0, 1], [0, 50, 100]).shifts[0] == 0
    assert solve([4], [1], [0]).shifts[0] == 0
    assert solve([4, 3], [0, 1], [[0, 3], [0, 1], [0, 2]]).shifts[0] == 0


def test_every_inversion_agrees_across_readers_at_original_gap():
    rng = np.random.default_rng(35)
    d = rng.standard_normal(40)
    f, g = rng.integers(0, 3, (2, 40))
    g = g > 0
    p = rng.standard_normal((3, 40)) + rng.standard_normal(40) * 2
    issued = solve(d, g, p, f)
    u = issued.values["within"]
    count = 0
    for group in np.unique(f * 2 + g):
        i = np.flatnonzero(f * 2 + g == group)
        np.testing.assert_array_equal(np.sort(u[i]), np.sort(d[i]))
        for a in i:
            for b in i:
                if d[a] > d[b] and u[a] < u[b]:
                    assert np.all(p[:, b] - p[:, a] > d[a] - d[b])
                    count += 1
    assert count == issued.stats["within_inversions"] and count > 0
    order = rng.permutation(len(d))
    changed = solve(d[order], g[order], p[:, order], f[order])
    for k, x in issued.values.items():
        np.testing.assert_allclose(x[order], changed.values[k])


def test_tied_block_is_fixed_and_partial_placement_cannot_mix_sources():
    prior = dict(
        generated=np.array([0, 0, 0, 1, 1, 1], bool), owner=np.zeros(6, int), formula_id=np.zeros(6, int)
    )
    d = np.array([8.0, 8.0, 5.0, 4.0, 3.0, 2.0])
    proposal = solve(d, prior["generated"], [0, 0, 25, 0, 2, 50])
    np.testing.assert_array_equal(proposal.values["within"], [8, 8, 5, 2, 3, 4])
    use = np.array([0, 0, 1, 1, 0, 1], bool)
    result = place(prior, proposal, d, np.arange(len(d)), use)
    for scores in result.values():
        np.testing.assert_array_equal(scores[~use], d[~use])
    np.testing.assert_array_equal(result["within"], [8, 8, 5, 2, 3, 4])


def test_wrong_support_and_missing_evidence_fail_closed():
    with pytest.raises(ValueError, match="reader"):
        solve([1, 2], [0, 1], [0, np.nan])
    with pytest.raises(ValueError, match="support"):
        solve([1, 2], [0], [0, 1])
    with pytest.raises(ValueError, match="formula"):
        solve([1, 2], [0, 1], [0, 1], [0, -1])
