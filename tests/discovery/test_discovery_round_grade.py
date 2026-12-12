"""Compare accelerated multi-arm grade to the signed two-arm reference implementation."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import round_grade as lab


def fixture():
    group = np.array([1, 0, 2, 1, 3, 1, 0, 2, 1, 1, 3])
    bank = SimpleNamespace(group=group, rep_start=np.array([1, 100, 145, 235], np.int64))
    layout = lab.prior.stream.Layout(group, np.array([0, 2, 45, 92, 94]))
    keys = np.array(list("caefbklwxdy"))
    answers = np.array([2, 0, -1, 3, 92, 4, -1, 53, 44, 6, 93])
    state = np.random.default_rng(123)
    scores = state.normal(size=(2, layout.scores[-1])).astype(np.float32)
    scores[:, :43] = 1
    scores[0, :20] = 2
    scores[1, :42] = 1 + np.arange(42) * 1e-6
    scores[0, layout.scores[3] : layout.scores[3] + 43] = -2.0
    i = layout.scores[8]
    scores[:, i : i + 43] = np.linspace(-1.00003, -0.99997, 43, dtype=np.float32)
    return SimpleNamespace(answers=answers, keys=keys, bank=bank, layout=layout), scores


def test_rank_ties_rotation_misses_and_uniform():
    c, prices = fixture()
    ref, order, uniform = lab.prior.grade.rank(c.bank, c.layout, prices, c.answers, c.keys)
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    prices.flags.writeable = False
    for j, row in enumerate(prices):
        counts, physical, null = lab.ranks(c, row, displaced)
        np.testing.assert_array_equal(counts, ref[:, j])
        np.testing.assert_array_equal(physical, order[j])
        np.testing.assert_allclose(null, uniform[j, :, 0], rtol=1e-14)
        assert (counts[:, c.answers == -1, 0] == lab.LIMIT).all()
        assert (physical[c.bank.group == 0, 2:] == -1).all()


def test_reject_nonfinite_and_invalid_addresses():
    c, prices = fixture()
    prices.flags.writeable = False
    row = prices[0]
    with pytest.raises(ValueError, match="alignment"):
        lab.ranks(c, row, np.roll(np.arange(len(c.keys)), 1))
    c.answers[0] = 44
    with pytest.raises(ValueError, match="alignment"):
        lab.ranks(c, row, np.arange(len(c.keys)))
    c.answers[0] = 2
    prices.flags.writeable = True
    prices[0, -1] = np.nan
    prices.flags.writeable = False
    with pytest.raises(ValueError, match="nonfinite"):
        lab.ranks(c, prices[0], np.arange(len(c.keys)))


def test_intervals_share_draws_and_control_familywise_error():
    rng = np.random.default_rng(1234)
    family = np.repeat(np.arange(70), rng.integers(1, 5, size=70))
    x = rng.normal(size=(len(family), 4, 3))
    x[:, 1] = x[:, 0]
    x[:, 3] = 0
    point, sim = lab.intervals(family, x, draws=512)
    control = lab.judge.bootstrap(family, x.reshape(len(x), -1), draws=512).reshape(4, 3, 2)
    np.testing.assert_allclose(point, control, atol=1e-14)
    np.testing.assert_array_equal(sim[3], 0)
    np.testing.assert_allclose(sim[1], sim[0], atol=1e-14)
    _, one = lab.intervals(family, x[:, :1], draws=512)
    assert (sim[0, :, 0] <= one[0, :, 0] + 1e-14).all()
    assert (sim[0, :, 1] >= one[0, :, 1] - 1e-14).all()


def test_reciprocal_orientation_and_connected_components():
    arms = ("catalogue", "v")
    # A-observed score of A minus B then B-observed score of B minus A.
    u = np.array([[2, 1], [3, 1], [3, -3], [0, 1]])
    v = np.array([[-1, 1], [-3, 1], [-4, 2], [1, 1]])
    costs = np.stack([u, np.zeros_like(u), v, np.zeros_like(v)])
    family = np.array([[1, 2], [2, 3], [4, 5], [1, 3]])
    owners = np.array([[1, 2], [2, 3], [4, 5], [1, 3]])
    cell = lab.reciprocal(arms, costs, family, owners, {"all": np.ones(4, bool)})["all"]
    assert cell["components"] == 2 and cell["owners"] == 5
    assert cell["scores"]["catalogue"] == dict(
        assigned=0.625, both=0.0, same=0.75, directional=0.5, positive_same=0.25
    )
    assert cell["scores"]["v"]["both"] == 0.75
    assert cell["paired"]["v - catalogue"]["both"]["delta"] == 0.75


def test_control_collisions_rejected():
    with pytest.raises(ValueError, match="unexpected arms"):
        lab.summarize(("catalogue", "catalogue"), np.arange(5), {"rr": np.ones((5, 2))})
    with pytest.raises(ValueError, match="insufficient clusters"):
        lab.intervals(np.zeros(2), np.ones((2, 1, 1)))


def test_seven_arm_owner_reduction_and_control_reconciliation(monkeypatch, tmp_path):
    c, prices = fixture()
    c.family = np.arange(len(c.answers))
    keep = np.flatnonzero(c.answers >= 0)
    local = c.answers[keep] - c.layout.starts[keep]
    rivals = (local + 1) % np.diff(c.layout.scores)[keep]
    similarities = np.where(keep % 2 == 1, 0.72, 0.82)
    best = np.full(len(c.answers), -1.0)
    best[keep] = similarities
    c.edges = lab.prior.Edges(best, keep, c.layout.scores[keep] + rivals, similarities)
    slots = np.array([[0, 1], [1, 0], [2, 4], [8, 7]])
    arms = lab.ARMS
    rows = prices[np.arange(len(arms)) % 2]
    rows.flags.writeable = False
    order, counts, uniform, nearest, restricted, measurements = lab.reduce_rows(c, arms, rows, slots)
    cells = lab.owner_cells(c, arms, counts, uniform, nearest, restricted)
    np.testing.assert_array_equal(measurements, rows[:, slots].transpose(1, 2, 0))
    assert len(cells["all"]["paired"]) == 6
    assert cells["all"]["matches"] == len(keep)
    assert cells["all"]["paired"]["local - catalogue"]["rr25"]["simultaneous95"] == [0.0, 0.0]
    for k in ("close", "very_close"):
        for losses in cells[k]["scores"].values():
            assert losses["near_loss"] + losses["far_loss"] + losses["rr25"] == pytest.approx(1)
    monkeypatch.setattr(lab.prior, "ROOT", tmp_path)
    (tmp_path / "grade").mkdir()
    archive = tmp_path / "grade" / "order.i32"
    order[:2].tofile(archive)
    ref = dict(
        controls=lab.judge.CONTROL,
        issued=lab.CONTROL_ISSUE,
        fit=lab.CONTROL_FIT,
        grader=lab.data.digest(lab.judge.__file__),
        order=lab.data.digest(archive),
        cells=cells,
    )
    lab.match_controls(cells, {}, order[0], ref, {})
    with pytest.raises(ValueError, match="order mismatch"):
        lab.match_controls(cells, {}, order[1], ref, {})
    order[1:3].tofile(archive)
    with pytest.raises(ValueError, match="order receipt"):
        lab.match_controls(cells, {}, order[1], ref, {})
