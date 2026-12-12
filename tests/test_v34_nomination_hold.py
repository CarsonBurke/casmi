import numpy as np
import polars as pl
import pytest

from scripts.v34 import nomination_hold as held
from scripts.v34 import nomination_hold_grid as grid
from scripts.v34 import nomination_hold_issue as issue
from scripts.v34 import nomination_hold_judge as judge


def test_disjoint_roles_and_closed_cells():
    p = pl.DataFrame(
        dict(
            fold=[0, 1],
            formula=["X", "Y"],
            component=["x", "y"],
            s=[7, 8],
            t=[9, 6],
            row_x=[1, 2],
            row_y=[3, 4],
            owner_x=[5, 6],
            owner_y=[7, 8],
        )
    )
    np.testing.assert_array_equal(held.separate(p), [0, 1])
    with pytest.raises(ValueError, match="component"):
        held.separate(p.with_columns(component=pl.lit("x")))
    with pytest.raises(ValueError, match="repeated"):
        held.separate(p.with_columns(t=pl.lit(8)))


def test_reused_and_supplemental_columns_are_recovered_independently():
    p = pl.DataFrame(dict(cell=[2, 1, 2]))
    idx = np.arange(6)
    d = grid.grid.plan(p, idx, idx + 10, idx, np.arange(7))
    pos, _ = grid.grid.additional(d)

    def physics(shape):
        g = np.arange(np.prod(shape) * 4, dtype=np.float32).reshape(*shape, 4)
        obs = np.zeros((*shape, 16), np.float32)
        obs[..., 6] = 1
        obs[..., 14:] = g[..., 1::-1]
        return {"obs": obs, "global": g}

    archive = physics((6, 2))
    extra = dict(physics((len(pos),)), position=pos)
    data = grid.grid.assemble(d, archive, extra)
    grid.verify_merged(d, data, archive, extra)
    data["obs"][pos[0], 0] = 1
    with pytest.raises(ValueError, match="replay"):
        grid.verify_merged(d, data, archive, extra)


def test_issue_independent_permutations_and_strict_tie_gate():
    start = np.array([0, 2, 6, 8])
    off = np.arange(0, 17, 2)
    g = np.arange(32, dtype=np.float32).reshape(8, 4)
    obs = np.zeros((16, 16), np.float32)
    obs[:, 6] = 1
    obs[:, 14:] = np.repeat(g[:, 1::-1], 2, axis=0)
    data = {"start": start, "ion_off": off, "obs": obs, "global": g}
    p = issue.model.features(start, off, obs, g).shape[1]
    fit = {arm: dict(scale=np.ones(p), beta=np.arange(p) / 10) for arm in issue.ARMS[1:]}
    scores, checks = issue.check(fit, data)
    assert checks["max_permutation"] == 0
    q, ix, anon = issue.arrangement(start)
    np.testing.assert_array_equal(scores["raw"], g[ix, 0])
    np.testing.assert_array_equal(np.diff(anon), np.diff(start)[q])
    ref = {k: np.zeros(2) for k in issue.ARMS}
    with pytest.raises(ValueError, match="ranking drift"):
        issue.compare(ref, dict(ref, pair=np.array([0.0, 1e-15])), np.array([0, 2]))


def test_half_credit_exact_expected_rank_and_large_logits():
    start = np.array([0, 4, 6])
    truth, partner = np.array([1, 5]), np.array([0, 4])
    values = np.array([1000.0, 999.0, 999.0, -500.0, -2.0, -2.0])
    metrics, _ = judge.measure(start, truth, partner, values)
    np.testing.assert_allclose(metrics["rr"], [(1 / 2 + 1 / 3) / 2, 0.75])
    np.testing.assert_allclose(metrics["top1"], [0, 0.5])
    np.testing.assert_allclose(metrics["partner_wins"], [1, 0.5])
    np.testing.assert_allclose(metrics["nll"], [np.log(np.e + 2), np.log(2)])
    with pytest.raises(ValueError, match="roles"):
        judge.measure(start, truth, truth, values)


def test_reciprocal_rank_deltas_on_one_joint_component():
    start = np.array([0, 3, 6])

    def evaluate(values):
        return judge.measure(start, np.array([0, 3]), np.array([1, 4]), np.array(values, dtype=float))

    arms = dict(selection=evaluate([2, 1, 0, 0, 2, 1]), complete=evaluate([0, 2, 1, 0, 1, 2]))
    row = judge.contrast(start, np.zeros(2), np.ones(2, bool), arms)["selection_minus"]["complete"]
    np.testing.assert_allclose(row["rr"], [1 / 3] * 3)
    assert row["winner_set_changed"] == 2 and row["winner_other"] == 1
    assert row["rescue"] == 1.0 and row["damage"] == 0.0
