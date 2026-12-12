"""Numerical source controls on synthetic slates, independent of development scores."""

import json

import numpy as np
import polars as pl
import pytest

from scripts.discovery import direct_issue
from scripts.v34 import slate_prior as prior
from scripts.v34 import slate_prior_inputs as builder


def census():
    # Raw a and aa share A. Unretained C and alias aa beat a after prior removal.
    primary = pl.DataFrame(
        dict(
            uid=["u"] * 4,
            metric_key=["a", "aa", "b", "c"],
            mk=["A", "A", "B", "C"],
            score=[10.0, 9.0, 8.0, 7.0],
            formula=["CH", "CH", "", "CH"],
            is_c3=[0, 1, 1, 0],
        )
    )
    components = primary.select("uid", "metric_key", "score", pl.col("is_c3").cast(pl.Boolean)).with_columns(
        ll_E=pl.Series([1.0, 3.0, 3.0, 4.0]),
        c1_term=pl.lit(0.0),
        log_pi=pl.Series([8.0, 5.0, 4.0, 2.0]),
        channel_term=pl.lit(1.0),
    )
    slots = pl.DataFrame(
        dict(
            uid=["u"] * 3,
            metric_key=["a", "b", None],
            mk=["A", "B", "D"],
            score=[10.0, 8.0, None],
            writer_formula=[None, None, ""],
        )
    )
    return primary, components, slots


def test_clear_sees_all_rivals_and_keeps_original_drawing():
    primary, components, slots = census()
    data, clear, rank, error = builder.search_terms(primary.reverse(), components, slots)
    np.testing.assert_array_equal(data["generated"], [False, True, True])
    np.testing.assert_array_equal(data["is_search"], [True, True, False])
    np.testing.assert_array_equal(data["log_pi"], [8.0, 4.0, 0.0])
    np.testing.assert_array_equal(data["ll_E"], [1.0, 3.0, 0.0])
    assert len(set(data["formula_id"])) == 3
    np.testing.assert_array_equal(clear, [3, 3, 0])
    np.testing.assert_allclose(rank, -np.log([[2.5, 2], [2.5, 2], [1, 1]]))
    assert error == 0


def test_clear_invariant_to_priors_at_fixed_support():
    primary, components, slots = census()
    _, expected, rank, _ = builder.search_terms(primary, components, slots)
    components = components.with_columns(
        score=pl.col("score") + 2, log_pi=pl.col("log_pi") + 3, channel_term=pl.col("channel_term") - 1
    )
    _, new, changed, _ = builder.search_terms(
        primary.with_columns(score=pl.col("score") + 2),
        components,
        slots.with_columns(score=pl.col("score") + 2),
    )
    np.testing.assert_array_equal(new, expected)
    np.testing.assert_array_equal(changed, rank)


def test_missing_or_forged_components_rejected():
    primary, components, slots = census()
    for bad in (
        components.slice(1),
        components.with_columns(log_pi=pl.lit(0.0)),
        components.with_columns(ll_E=pl.lit(float("nan"))),
        components.with_columns(is_c3=~pl.col("is_c3")),
    ):
        with pytest.raises(ValueError):
            builder.search_terms(primary, bad, slots)


def test_channel_normalization_includes_writer_and_single_source():
    start = np.array([0, 3, 5])
    gen = np.array([True, True, False, False, False, True])
    x = np.array([np.log(3), 0, -1e4, 1e4, 1e4, 0])
    expected = [0.375, 0.125, 0.5, 0.5, 0.5, 1]
    np.testing.assert_allclose(np.exp(prior.balanced(start, gen, x)), expected)


def packet(folds):
    w = np.arange(1.0, 1 + folds * len(prior.DIRECT)).reshape(folds, -1) / 10
    return direct_issue.pack_weights(w, w[:, :6])


def fixture():
    data = dict(
        owner=np.array([0, 0, 0, 1]),
        start=np.array([0, 3]),
        channel=np.array([0, 1, 2, 0], np.uint8),
        formula_id=np.array([1, 2, 3, 4]),
        generated=np.array([False, True, True, False]),
        is_search=np.array([True, True, False, True]),
        fallback=np.array([0.0, 0.0, 0.0, 17.0]),
        origin=np.array([[0.0] * 6, [-1, -2, 0, 0, 1, -1], [0, 0, 1, 0, 0, 0], [0] * 6]),
        ll_E=np.array([1.0, 2.0, 0.0, 3.0]),
        c1_term=np.zeros(4),
        channel_term=np.zeros(4),
        log_pi=np.array([2.0, 4.0, 0.0, 14.0]),
        catalogue=np.array([2.0, 0.0, 0.0, 14.0]),
        flat=np.zeros(4),
    )
    data["balanced"] = prior.balanced(data["start"], data["generated"], data["log_pi"])
    x = np.column_stack((data["origin"], np.arange(40.0).reshape(4, 10)))
    return data, x, data["ll_E"], np.zeros((4, 2))


@pytest.mark.parametrize("folds", [5, 8])
def test_direct_uses_external_selector_and_native_fallback(folds):
    payload = packet(folds)
    data, x, clear, ranks = fixture()
    w = np.asarray(json.loads(payload)["direct"])
    y = builder.issue(payload, np.array([folds - 1, 0]), data, x, clear, ranks)
    np.testing.assert_array_equal(y["terms"][:3], x[:3] * w[-1])
    np.testing.assert_array_equal(y["terms"][3], 0)
    np.testing.assert_allclose(y["direct"], np.r_[x[:3] @ w[-1], 17.0])
    np.testing.assert_allclose(y["direct_clear"], np.r_[x[:3, 2:] @ w[-1, 2:], 3.0])
    np.testing.assert_array_equal(y["source"], [0, w[-1, 4], w[-1, 2], 0])
    for wrong in (np.array([-1, 0]), np.array([folds, 0]), np.array([0.0, 0.0]), np.array([0])):
        with pytest.raises(ValueError, match="fold"):
            builder.issue(payload, wrong, data, x, clear, ranks)


def test_source_invariant_to_all_scores_and_rank_terms():
    data, x, clear, ranks = fixture()
    selector = np.array([2, 1])
    a = builder.issue(packet(5), selector, data, x, clear, ranks)
    x[:, [0, 1, 3, 5, *range(6, 16)]] -= 350
    b = builder.issue(packet(5), selector, data, x, -clear, ranks - 1)
    np.testing.assert_array_equal(a["source"], b["source"])
    assert not np.allclose(a["proposal"], b["proposal"])
    assert not np.allclose(a["direct"], b["direct"])


def test_only_bound_complete_arrays_can_be_loaded(tmp_path, monkeypatch):
    data, x, clear, ranks = fixture()
    for suffix, folds in (("", 5), ("_library", 8)):
        result = builder.issue(packet(folds), np.array([2, 1]), data, x, clear, ranks)
        data.update({k + suffix: v for k, v in result.items()})
    validate = prior.validate
    monkeypatch.setattr(prior, "validate", lambda d: validate(d, n=2, m=4))
    meta = dict(
        schema=prior.SCHEMA,
        direction="higher",
        projection=prior.PROJECTION,
        allow_promotion=False,
        packets=prior.PACKETS,
        observations=prior.OBSERVATIONS,
        primary=prior.PRIMARY,
        features=prior.DIRECT,
        channels=prior.SOURCES,
        arrays={k: prior.sha(v.tobytes()) for k, v in data.items()},
    )
    out = tmp_path / "prior.npz"
    receipt = tmp_path / "receipt.json"
    np.savez(out, **data)
    meta["predictions"] = prior.sha(out.read_bytes())
    receipt.write_text(json.dumps(meta))
    pin = prior.sha(receipt.read_bytes())
    assert not prior.load(pin, tmp_path)["source"].flags.writeable
    np.savez(out, **data, rogue=np.ones(4))
    with pytest.raises(ValueError, match="changed prior observations"):
        prior.load(pin, tmp_path)
    meta["predictions"] = prior.sha(out.read_bytes())
    receipt.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="changed prior receipt"):
        prior.load(pin, tmp_path)
    with pytest.raises(ValueError, match="unexpected prior fields"):
        prior.load(prior.sha(receipt.read_bytes()), tmp_path)


def test_route_identity_removes_only_measured_seed_and_preserves_ties():
    from scripts.v34.slate_prior_route import separate

    x = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 2.0], [1.0, 2.0, 2.0], [1.0, 1.0, 0.0], [1.0, 3.0, 6.0]])
    expected = np.array([0.5, 0.5, 2.5, 1.5, 3.5])
    for seed_weight in (0.25, 3.27, 0.0):
        raw = x @ np.array([0.5, 1.0, seed_weight])
        clean, proof = separate(x, raw, remove=2)
        np.testing.assert_array_equal(clean, expected)
        assert proof["removed"] == seed_weight
        assert proof["rank"] == 3 and proof["observations"] == 5
        assert proof["max_error"] < 1e-10


def test_prior_identity_rejects_mixed_or_unidentified_seed_terms():
    from scripts.v34.slate_prior_route import separate

    x = np.array([[1.0, 0.0], [1.0, 0.25], [1.0, 0.5], [1.0, 0.75], [1.0, 1.0]])
    raw = x @ np.array([1.5, 0.65])
    with pytest.raises(ValueError, match="not identifiable"):
        separate(np.column_stack((x, 2 * x[:, 1])), raw, remove=1)
    raw[-1] += 0.00001
    with pytest.raises(ValueError, match="identity"):
        separate(x, raw, remove=1)
