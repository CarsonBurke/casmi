"""Guard per-endpoint source exclusion, graph equivalence, fixed slots and independent judgments."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import assembly_rank as issuer
from scripts.discovery import assembly_rank_evidence as scorer
from scripts.discovery import assembly_rank_fit as fit
from scripts.discovery import assembly_rank_judge as judge
from scripts.discovery import assembly_rank_run as run
from scripts.discovery.assembly_rank_cohort import pair_rows
from scripts.discovery.assembly_rank_cross import attribution
from scripts.discovery.assembly_rank_graph import projected
from scripts.discovery.assembly_union import DENOMINATOR, merge


def test_projection_cannot_pick_a_nearer_training_mask():
    masks = np.array([[True, False], [False, True]])
    assert run.assignment(masks[[1, 0, 1]], masks).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="ambiguous"):
        run.assignment(np.ones((1, 2), bool), masks)
    with pytest.raises(ValueError, match="ambiguous"):
        run.assignment(masks[:1], masks[[0, 0]])


def test_mutual_training_pairs_have_disjoint_sources_and_equal_formulas():
    formula = ["f", "f", "f", "f", "other"]
    group = np.array([0, 1, 1, 0, 1])
    keep = np.array([True, True, True, False, True])
    disjoint = group[None] != np.arange(2)[:, None]
    rows = pair_rows(formula, group, disjoint, keep)
    assert rows.tolist() == [[0, 0], [0, 1], [0, 2], [1, 1], [1, 0], [2, 2], [2, 0]]


def test_excluded_negatives_cannot_change_scales_or_gradients():
    pairs = np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 0], [2, 2], [2, 0], [3, 3], [3, 2]])
    x = np.array([[1.0], [0.0], [0.0], [2.0], [1.0], [1.0], [1.0], [8.0], [9.0]])
    keep = np.array([True, True, False, True])
    original, support = fit.fit_one(x, pairs, keep, ["f"] * 4)
    x[(pairs == 2).any(axis=1)] = np.nan
    # 3 loses its only rival after projection. Even the singleton must disappear.
    x[7] = np.nan
    second, info = fit.fit_one(x, pairs, keep, ["f"] * 4)
    np.testing.assert_array_equal(original, second)
    assert support == info and support["owners"] == 2 and original[0] > 0


def test_consensus_deduplicates_within_and_combines_between_ballots():
    rows = [["a", "duplicate", "b"], ["duplicate", "b"], ["b"], []]
    certs = {"a": (b"x", b""), "duplicate": (b"x", b""), "b": (b"y", b"")}
    names, amounts = issuer.graph_votes(rows, certs)
    assert dict(zip(names, amounts, strict=True)) == {
        "duplicate": 2 * DENOMINATOR,
        "b": DENOMINATOR // 3 + DENOMINATOR // 2 + 2 * DENOMINATOR,
    }


def test_identical_drawings_agree_with_literal_control_and_no_candidates_drop():
    rows = [["a", "b"], ["b", "a"], ["z", "g"], ["x", "e"]]
    certs = {n: (n.encode(), b"") for row in rows for n in row}
    names, totals = issuer.graph_votes(rows, certs)
    result = issuer.choices(names, np.log(totals), np.zeros(len(names)))
    assert result["joint"] == result["graph"] == merge(rows)["union"]
    assert issuer.choices([], np.empty(0), np.empty(0))["joint"] == [None] * 25


def test_path_projection_is_atom_order_invariant():
    atoms = np.zeros((3, 9), np.int64)
    atoms[:, 0] = [0, 0, 3]
    atoms[:, 2] = [3, 2, 1]
    ends = np.array([[0, 1], [1, 2]], np.int64)
    features = np.array([[1, 0, 0], [1, 0, 0]], np.int64)
    a, x = projected((atoms, ends, features))
    b, y = projected((atoms[::-1].copy(), ends, features))
    assert a and a == b
    np.testing.assert_array_equal(np.sort(np.frombuffer(x, np.int64)), np.sort(np.frombuffer(y, np.int64)))


def test_multiple_cuts_cannot_inflate_observed_support():
    mz = np.array([32.0, 32.004, 32.006])
    off = np.searchsorted(mz, np.arange(645) / 20)
    obs = (mz, np.array([1.0, 0.4, 0.1]), np.array([0, 1, 1]), off)
    paths = np.array([32_000_000 << 8, (32_000_000 << 8) | 8], np.int64)
    f = scorer.features(paths, obs)
    assert f[0] == pytest.approx(np.arcsinh(1))
    assert f[scorer.WIDTH] == pytest.approx(np.arcsinh(1))
    assert f[7] == pytest.approx(np.arcsinh(1))
    assert f[scorer.WIDTH + 1] == pytest.approx(np.arcsinh(0.4))
    assert np.count_nonzero(f[2 * scorer.WIDTH : 4 * scorer.WIDTH]) == 0


def test_worker_rejects_unexpected_payload_and_judge_requires_lock(tmp_path):
    (tmp_path / "truth.arrow").touch()
    with pytest.raises(ValueError, match="workspace"):
        issuer.issue(tmp_path)
    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises((ValueError, RuntimeError)):
        judge.lock(tmp_path)


def test_reply_cannot_insert_unlogged_molecules():
    cols = {k: [["a"]] for k in run.ROLES}
    requests = pl.DataFrame({"molecule_id": ["id"], **cols})
    bad = pl.DataFrame(
        {
            "molecule_id": ["id"],
            **{k: [["b"] + [None] * 24] for k in issuer.METHODS},
            "proposals": [["b"]],
            "rank_prior": [[0.0]],
            "physical_score": [[0.0]],
        }
    )
    with pytest.raises(ValueError, match="unlogged"):
        run.verify_response(requests, bad)


def test_factorization_and_rank_decomposition():
    a, b, c, d = np.array([[1.0, 0.2, 0.0], [0.2, 0.3, 0.1], [0.4, 0.0, 0.0], [0.0, 0.5, 0.2]])
    factors = attribution(a, b, c, d)
    np.testing.assert_allclose(factors["menu"] + factors["reader"], a - d)
    parts = judge.differences(d, a)
    assert (parts["new"], parts["removed"], parts["common"]) == (1, 1, 1)
    assert sum(parts[k] for k in ("gain", "cost", "ordering")) == pytest.approx((a - d).mean())
