"""Numerical and authentication contracts shared by the V34 training and slate readers."""

import json
from itertools import combinations

import numpy as np
import pytest

from scripts.v34 import calibration_geometry, slate_drawings, slate_judge
from scripts.v34 import nomination_fit as train
from scripts.v34 import nomination_model as issuer
from scripts.v34 import nomination_transfer as transfer
from scripts.v34 import slate_prior as prior
from scripts.v34 import slate_prior_route as route
from scripts.v34.slate_response import Partition


@pytest.mark.parametrize("split", [True, False])
def test_blocked_training_preserves_equal_decision_scaling(split):
    # Exercise both a full block and an uneven tail on both axes.
    rng = np.random.default_rng(7)
    widths = rng.integers(2, 43, size=1107)
    start = np.r_[0, widths.cumsum()]
    x = rng.normal(size=(start[-1], 7))
    x[:, :2] *= [0, 1e-10]
    x[start[0], -1] = 1e6
    train_mask = np.arange(len(widths)) % 4 != 0 if split else None
    variance = np.add.reduceat(x**2, start[:-1], axis=0) / widths[:, None]
    expected = np.sqrt((variance[train_mask] if split else variance).mean(0))
    expected = np.where(expected > 1e-8, expected, 1)
    reference = issuer.design(x, expected)
    actual, scale = train.training_design(x, start, train_mask)
    assert actual is x
    np.testing.assert_array_equal(scale, expected)
    np.testing.assert_array_equal(actual, reference)
    assert actual[0, -1] == 8


def test_marker_laws_share_draws_and_keep_treatment_order():
    slate = train.Choice.make(np.array([0, 2, 6]), np.array([1, 4]))
    raw = np.arange(6.0)
    arms = ("selection", "pair", "nominee", "complete", "independent")
    laws = train.marker_laws(slate, raw, arms)
    assert tuple(laws) == arms
    assert laws["pair"] is laws["complete"] is None
    assert laws["nominee"][2] is laws["selection"][2]
    assert laws["nominee"][0] is laws["independent"][0]
    for arm, law in laws.items():
        expected = train.choice_loss(raw, slate, train.marker(slate, raw, arm))
        actual = train.choice_loss(raw, slate, law)
        assert actual[0] == expected[0]
        np.testing.assert_array_equal(actual[1], expected[1])
    with pytest.raises(ValueError, match="unknown treatment"):
        train.marker_laws(slate, raw, ("selection", "unregistered"))


@pytest.mark.parametrize("missing", [0, 0.35, 1])
def test_reused_formula_allocation_matches_input_order_log_sums(missing):
    rng = np.random.default_rng(8)
    n = 290
    valid = rng.random(n) >= missing
    fields = rng.integers(5, size=n), rng.integers(10, size=n), rng.random(n) < 0.5
    base = rng.normal(size=n) * 20
    keys = np.column_stack([x[valid] for x in fields])
    _, group, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    partition = Partition(valid, *fields)
    np.testing.assert_array_equal(partition.group, group)
    np.testing.assert_array_equal(partition.counts, counts)

    def mass(scores):
        z = np.full(len(counts), -np.inf)
        np.logaddexp.at(z, group, scores[valid])
        return z[group]

    allocate = partition.allocator(base)
    for rank in (rng.normal(size=n), -base, np.zeros(n)):
        expected = np.full(n, np.nan)
        relative = rank[valid] - mass(rank)
        expected[valid] = np.where(counts[group] == 1, base[valid], relative + mass(base))
        np.testing.assert_array_equal(allocate(rank), expected)
        np.testing.assert_array_equal(partition.allocate(base, rank), expected)


def test_prior_digests_and_route_coefficients():
    x = np.array([[1.0, 0], [1.0, 1], [1.0, 3], [1.0, 4]])
    for array in (x, x.T, x[::-1], x[:0], x[:, 1] > 0):
        assert prior.array_sha(array) == prior.sha(array.tobytes())
    weights = np.array([0.5, 3.25])
    raw = x @ weights
    beta, proof = route.solve_coefficients(x, raw, 1)
    np.testing.assert_array_equal(beta, weights)
    clean, removed = route.separate(x, raw, 1)
    np.testing.assert_array_equal(clean, np.full(4, weights[0]))
    assert proof["removed"] == 0
    assert removed == {**proof, "removed": weights[1]}


def test_route_uses_metadata_from_the_authenticated_load(monkeypatch):
    metadata, arrays = {"slots": "fixed"}, {"origin": np.zeros((0, 6))}
    monkeypatch.setattr(prior, "load_with_receipt", lambda pin: (metadata, arrays))

    class ReachedInputs(Exception):
        pass

    def check_inputs(data, receipt):
        assert data is arrays and receipt is metadata
        raise ReachedInputs

    monkeypatch.setattr(route, "inputs", check_inputs)
    with pytest.raises(ReachedInputs):
        route.project()


def test_route_receipt_and_scores_remain_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(prior, "SLOTS", 2)
    path = tmp_path / "route.npz"
    np.savez(path, route=np.arange(2.0), balanced_route=-np.arange(2.0))
    meta = dict(
        schema=route.SCHEMA,
        parent=route.PARENT,
        allow_promotion=False,
        predictions=prior.sha(path.read_bytes()),
        slots="original",
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(meta))
    pin = prior.sha(receipt.read_bytes())
    loaded, scores = route.load_with_receipt(pin, tmp_path)
    assert loaded == meta
    assert all(not values.flags.writeable for values in scores.values())
    np.testing.assert_array_equal(scores["route"], route.load(pin, tmp_path)["route"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed route observations"):
        route.load_with_receipt(pin, tmp_path)
    receipt.write_text(json.dumps({**meta, "slots": "different"}))
    with pytest.raises(ValueError, match="changed route receipt"):
        route.load(pin, tmp_path)


def test_prior_search_uses_one_read_for_projection_and_grouping(monkeypatch):
    from scripts.v34 import prior_limits_upstream as upstream

    meta, arrays = {"slots": "original"}, {"owner": np.arange(2)}
    reads = []

    def read(pin):
        reads.append(pin)
        return meta, arrays

    def prepare(data, receipt):
        assert data is arrays and receipt is meta
        return "search", "controls", "parts"

    monkeypatch.setattr(prior, "load_with_receipt", read)
    monkeypatch.setattr(prior, "receipt", lambda pin: pytest.fail("unexpected second read"))
    monkeypatch.setattr(upstream, "_raw_inputs", prepare)
    stamps, data, *projection = upstream.load_search()
    assert stamps is meta and data is arrays and reads == [upstream.METHOD]
    assert projection == ["search", "controls", "parts"]
    # The existing array-only caller still checks the projection's metadata.
    monkeypatch.setattr(prior, "receipt", lambda pin: meta if pin == upstream.METHOD else None)
    assert list(upstream.raw_inputs(arrays)) == projection


def test_nominee_reader_authenticates_fixed_scan_and_judge_axes(tmp_path, monkeypatch):
    # A synthetic complete transfer shape, including a global-only observation.
    n, m = 9212, 3499
    off = np.r_[0, np.arange(n)]
    duel = np.linspace(0, n, m + 1, dtype=int)
    sign = np.where(np.arange(m) % 2, -1, 1)
    np.save(tmp_path / "off.npy", off)
    np.save(tmp_path / "duel_off.npy", duel)
    np.savez(tmp_path / "judge.npz", sign=sign, family=np.arange(845))
    manifest = dict(
        files={k: issuer.sha(tmp_path / k) for k in ("off.npy", "duel_off.npy")},
        judge=issuer.sha(tmp_path / "judge.npz"),
    )
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(transfer.judge, "ROOT", tmp_path)
    monkeypatch.setattr(transfer.judge, "RECEIPT", issuer.sha(path))
    monkeypatch.setattr(transfer.judge, "eligibility", lambda fixed, physics: {})
    scores = tmp_path / "scores.npz"
    np.savez(scores, **{name: np.arange(n, dtype=float) for name in issuer.ARMS})
    meta = dict(
        model=transfer.nomination_issue.FIT,
        projection=transfer.judge.RECEIPT,
        schema=transfer.nomination_issue.PAIR_TRANSFER,
        reversed_exact=True,
        allow_promotion=False,
        direction="column0_minus_column1",
        forward=transfer.slate_physics.FORWARD,
        arms=list(issuer.ARMS),
        predictions=issuer.sha(scores),
    )
    _, _, margins = transfer.load_transfer(tmp_path, meta)
    assert tuple(margins) == issuer.ARMS
    for x in margins.values():
        np.testing.assert_array_equal(x, sign * (duel[1:] + duel[:-1] - 1) / 2)
    with pytest.raises(ValueError, match="partial tape"):
        transfer.load_transfer(tmp_path, {**meta, "arms": meta["arms"][::-1]})
    scores.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed"):
        transfer.load_transfer(tmp_path, meta)


def test_pair_selection_skips_singletons_and_preserves_exact_tie_order():
    widths = np.array([1, 5, 2, 1, 1, 9, 1])
    starts = np.r_[0, widths.cumsum()]
    owner = np.repeat(np.arange(len(widths)), widths)
    pairs = np.array(
        [pair for a, b in zip(starts[:-1], starts[1:], strict=True) for pair in combinations(range(a, b), 2)]
    )
    # Test direct addressing in arbitrary order as well as sequential output.
    pos = np.arange(len(pairs))[::-1]
    left, right = calibration_geometry._edges(starts, pos)
    np.testing.assert_array_equal(np.column_stack((left, right)), pairs[pos])
    formula = np.arange(len(owner)) % 3
    equal = np.arange(len(pairs)) % 4 == 0
    archive = dict(intersection=equal.astype(int), union=np.ones(len(pairs), int))
    groups, a, b = slate_drawings.neighborhoods(owner, formula, formula, archive, {})
    sparse = slate_drawings.collision_pairs(owner, formula, archive)
    exact = pairs[equal & (formula[pairs[:, 0]] == formula[pairs[:, 1]])]
    np.testing.assert_array_equal(np.column_stack((a, b)), exact)
    np.testing.assert_array_equal(np.column_stack(sparse), exact)
    assert groups["all"] == {"pairs": len(pairs), "owners": 3, "slots": 16}
    archive["union"][-1] = 0
    with pytest.raises(ValueError, match="pair tables"):
        slate_drawings.collision_pairs(owner, formula, archive)


@pytest.mark.parametrize("pairs", [1, 32, 33, 129])
def test_blocked_joint_intervals_preserve_family_draw_order(pairs):
    rng = np.random.default_rng(25)
    estimates = rng.random((514, 21))
    left = rng.integers(0, 21, size=pairs)
    right = rng.integers(0, 21, size=pairs)
    left[0] = right[0]  # A degenerate comparison contributes no standardized error.
    delta, ci, se, critical = slate_judge._contrast_stats(estimates, left, right, joint=True)
    dense = estimates[:, left] - estimates[:, right]
    np.testing.assert_array_equal(delta, dense[0])
    np.testing.assert_array_equal(ci, np.quantile(dense[1:], [0.025, 0.975], axis=0))
    error = dense[1:] - dense[0]
    scale = error.std(axis=0, ddof=1)
    np.testing.assert_array_equal(se, scale)
    np.divide(error, scale, out=error, where=scale > 0)
    assert critical == np.quantile(np.max(np.abs(error), axis=1), 0.95)
    point = slate_judge._contrast_stats(estimates, left, right, joint=False)
    np.testing.assert_array_equal(point[0], delta)
    np.testing.assert_array_equal(point[1], ci)
    assert point[2:] == (None, None)
