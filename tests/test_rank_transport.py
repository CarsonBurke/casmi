"""Synthetic stress comparisons, no panel inputs."""

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.discovery import rank_transport as r


def test_credit_boundaries_and_rank_changes_are_separate():
    a = np.array([1, 0, 0.1, 0.5, 0])
    b = np.array([0.5, 1, 0, 0.75, 0])
    parts = r.mechanism(a, b)
    np.testing.assert_allclose(parts.sum(axis=0), [0.25, 0.1, 1, 1, 1])
    np.testing.assert_allclose(r.modes(parts)[:, -1], a - b)
    np.testing.assert_allclose(r.modes(parts.sum(axis=0)), [0.25, -0.75, -0.70, -0.65])
    with pytest.raises(ValueError, match="invalid paired"):
        r.mechanism(a, b + 0.5)


def test_ranks_missing_and_marginal_ties():
    x = np.zeros((4, 25))
    x[0, 0] = 1
    x[1, 24] = 0.5
    x[2, [4, 5]] = 0.5
    cells = r.buckets(x, np.array([0, 1, 0, 1], bool))
    np.testing.assert_allclose(cells.sum(axis=0), [1, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0.5, 1.5])


@pytest.mark.parametrize("mix", [(0.15, 0.15), (0.15, 0.39)])
@pytest.mark.parametrize("reach", [(0.81, 0.81), (0.7, 0.9)])
def test_common_extrema_match_independent_linear_programs(mix, reach):
    pop = r.Moments((0.44, 0.44), (0.517, 0.519), reach, mix)
    cells = np.eye(12)
    cells[9, 9], cells[9, 8] = 0, 1  # No extrapolation into an empty cell.
    rng = np.random.default_rng(28)
    x = rng.normal(size=(12, 6, 3))
    bounds, _ = r.bounds(pop, cells, x)
    keep = cells.sum(axis=0) > 0
    for j, k in np.ndindex((6, 3)):
        delta = cells[:, keep].T @ x[:, j, k] / cells[:, keep].sum(axis=0)
        for i, sign in enumerate((1, -1)):
            out = linprog(sign * delta, *pop.constraints(keep))
            assert out.success and bounds[j, k, i] == pytest.approx(sign * out.fun)


def test_flexible_rank_bucket_can_match_moment_and_fixed_support():
    pop = r.Moments((0.4, 0.4), (0.5, 0.5), (0.8, 0.8), (0, 0))
    mass = np.zeros(12, bool)
    mass[[0, 2, 5]] = True
    np.testing.assert_allclose(pop.vertices(mass), [[0.4, 0.4, 0.2]])
    mass[2] = False
    with pytest.raises(ValueError, match="infeasible"):
        pop.vertices(mass)


def test_transport_budget_and_unsupported_contamination():
    assert r.fraction_to_erase(0.01, [-0.03, 0.05]) == pytest.approx(0.25)
    assert r.fraction_to_erase(-0.01, [-0.05, 0]) == pytest.approx(1)
    assert r.fraction_to_erase(0.01, [0.02, 0.05]) is None
    assert r.contamination([-0.08, -0.02]) == pytest.approx(0.02 / 1.02)
    assert r.contamination([-0.03, 0.02]) == 0


def test_both_anchors_and_entry_loss_are_separate_constraints():
    out = r.union([[1, 2], [0, 1]], [[2, 3], [-1, 0]])
    np.testing.assert_allclose(out, [[1, 3], [-1, 1]])


def test_summary_never_calls_absent_outcomes_correct():
    rows = np.array([[0.1, 0.2], [-0.2, 0.1], [-0.1, -0.01]])
    ref = np.array([0.3, -0.1, 0.2])
    use = np.ones(3, bool)
    assert r.summarize(rows, ref, np.full(3, np.nan), use)["wrong_public"] is None
    result = r.summarize(rows, ref, -ref, use)
    assert result["wrong_public"] == 1
    assert result["positive_no_possible_gain"] == 1
    assert result["identified"] == 2


def test_two_sided_boundary_repricing():
    x = r.mechanism(np.array([0.5, 0, 1]), np.array([0, 0.125, 0.5]))
    np.testing.assert_allclose(r.boundary(x).mean(axis=0), np.array([0.375, 1, -0.5, 1.5]) / 3)


def test_replacement_inverts_vertices_separately():
    values = np.array([[0.4, 0.3, 0.1, -0.4], [0.3, 0.2, -0.2, -0.3]])
    low = np.array([[0.1, 0.2, 0.0, -0.4], [0.2, -0.2, -0.3, -0.3]])
    targets = np.zeros((4, 2))
    result = r.shift_fraction(values, low, values + 0.5, targets)
    assert result[0] is None
    assert result[1:] == pytest.approx([0.5, 0, 0.6])


def test_residual_respects_disjoint_intervals():
    intervals = [[[-0.2, -0.1], [0.2, 0.4]], [[0.3, 0.5], [0.6, 0.8]]]
    target = np.array([[-0.001, 0.001], [0.25, 0.35]])
    assert r.residual(intervals, target) == pytest.approx([0.099, 0])


def test_future_reader_forces_cumulative_binding_before_diagnostics(monkeypatch, tmp_path):
    import polars as pl

    from scripts.discovery import rank_transport_pair as reader

    n = 845
    panel = pl.DataFrame({"uid": [f"owner{i}" for i in range(n)]})
    member = np.arange(n) < 607
    masks = {"v13_C1C2": member, "c3": ~member}
    masks.update(
        v13_C1=np.arange(n) < 48,
        v13_C2_np=(np.arange(n) >= 48) & (np.arange(n) < 429),
        v13_C2_nonnp=(np.arange(n) >= 429) & member,
        pub=np.arange(n) < 234,
    )
    d = reader.cumulative.Design.build(panel["uid"].to_list(), np.arange(n), member)
    key = reader.cumulative.digest(reader.cumulative.encode(["panel", "a", "b"]))
    registration = dict(
        comparison=key, allow_promotion=False, scores={k: dict(delta=0.25) for k in reader.screen.ROW_NAMES}
    )
    bindings = dict(control=dict(receipt="a"), trial=dict(receipt="b", cumulative=registration))
    rr = {
        arm + suffix: np.full(n, score)
        for suffix in reader.screen.ROW_NAMES.values()
        for arm, score in (("trial", 0.50), ("control", 0.25))
    }
    reads = []

    def registered(data, a, b):
        reads.append((a, b))
        return panel, masks, rr, bindings

    monkeypatch.setattr(reader.screen, "read_pair", registered)
    monkeypatch.setattr(reader.deltas, "exact_roster", lambda a, b: (a, b, np.ones(n, bool)))
    monkeypatch.setattr(reader.cumulative, "load_design", lambda _: (d, {}, np.ones(8)))
    monkeypatch.setattr(
        reader.acquisition_replay,
        "frozen",
        lambda *_: pl.DataFrame({k: np.ones(n) / n for k in ("eligible", "host")}),
    )
    ranks = np.zeros((n, 25))
    for j in range(5):
        ranks[np.arange(n) % 6 == j, [0, 1, 3, 6, 15][j]] = 1
    monkeypatch.setattr(reader, "historical_ranks", lambda *_: {"W1": ranks, "v7-fix": ranks})
    fixed = reader.study.Moments((0.44, 0.44), (0.518, 0.518), (0.78, 0.78), (0.15, 0.39))
    monkeypatch.setattr(
        reader.study, "populations", lambda: [("W1", "w1_free", fixed), ("v7-fix", "v7_jitter_free", fixed)]
    )
    result = reader.compare(tmp_path, "control", "trial")
    assert reads == [("control", "trial")]
    assert set(result["rows"]) == set(reader.screen.ROW_NAMES)
    assert result["allow_promotion"] is False
    assert result["rows"]["ll_total"]["delta"] == pytest.approx(0.25)
    registration["scores"]["ll_total"]["delta"] = 0.125
    with pytest.raises(ValueError, match="contrast mismatch"):
        reader.compare(tmp_path, "control", "trial")
    registration["comparison"] = "unbound"
    with pytest.raises(ValueError, match="invalid registered"):
        reader.compare(tmp_path, "control", "trial")
