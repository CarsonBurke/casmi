"""Synthetic fixed-menu evidence, signed origin alignment and movement accounting."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import choice_model, free_grade, free_resolve
from scripts.discovery import free_pricing as pricing
from scripts.discovery import free_pricing_features as f

A, B, C = ("A" * 14, "B" * 14, "C" * 14)


def projection(rows, keys=None):
    offers = np.full((len(rows), 16), "", dtype="U14")
    scores = np.full_like(offers, np.nan, dtype=float)
    routes = np.full_like(offers, -1, dtype=int)
    for i, row in enumerate(rows):
        for j, (key, score, route) in enumerate(row):
            offers[i, j] = key
            scores[i, j] = score
            routes[i, j] = route
    if keys is None:
        keys = np.tile([A, B], len(rows))
    return f.project(keys, np.arange(len(rows)) * 2, offers, scores, routes)


def menu(x=None):
    if x is None:
        x = np.zeros((4, 16))
        x[[1, 3], 2] = 1
    return choice_model.Menu(
        np.repeat(np.arange(2), 2),
        np.array([0, 2]),
        {"direct": x},
        {"direct": np.ones((2, 3))},
        np.array([np.nan, np.nan, 1.0, 0.0]),
    )


def test_same_key_two_owners_off_menu_leader_missing_and_co_leads():
    e = projection(
        [[(C, -1, 0), (A, -4, 1)], [(B, -2, 2), (A, -2, 1)], [], [(A, -1, 0)], [(B, -2, 0), (C, -8, 0)]]
    )
    np.testing.assert_array_equal(e.present, [1, 0, 1, 1, 0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(e.lead, [0, 0, 1, 1, 0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(e.margin, [0, 0, 0, 0, 0, 0, 0, 0, 0, 6])
    np.testing.assert_array_equal(e.gap, [-3, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert e.budget[0] == pytest.approx(np.log(64 / 160))
    assert e.multiplicity[3] == pytest.approx(np.log1p(32 * np.exp(-2)))
    assert not e.features(np.ones(10))[~e.present].any()


@pytest.mark.parametrize(
    "row",
    [
        [(A, np.nan, 0)],
        [(A, 0.1, 0)],
        [(A, -1, 3)],
        [(A, -2, 0), (A, -2, 1)],
        [(A, -2, 0), (B, -1, 0)],
        [("", -3, 0), (B, -4, 0)],
    ],
)
def test_invalid_offer_refused(row):
    with pytest.raises(ValueError):
        projection([row])


def test_design_is_nested_and_joint_terms_require_both():
    native = projection([[(B, -1, 0), (A, -4, 0)], [(A, -1, 1)]])
    free = projection([[(B, -2, 2)], [(B, -1, 1)]])
    original = menu()
    design = f.augment(original, native, free)
    x = design.x
    for name in f.METHODS:
        np.testing.assert_array_equal(x[name][:, :16], original.x["direct"])
        assert design.outside[name] is original.outside["direct"]
    assert design.fallback is original.fallback
    np.testing.assert_array_equal(x["both"][:, 16:26], x["native"][:, 16:])
    np.testing.assert_array_equal(x["both"][:, 26:36], x["free"][:, 16:])
    assert not x["both"][[0, 2, 3], 36:].any()
    np.testing.assert_allclose(
        x["both"][1, 36:], 0.5 * np.array([1, 1, free.multiplicity[1], np.arcsinh(-0.25), 1, 1])
    )
    assert x["both"].shape[1] == len(f.DIRECT) + len(f.COLUMNS["both"])
    original.x["direct"][0, 1] = np.nan
    with pytest.raises(ValueError, match="Direct"):
        f.augment(original, native, free)


def test_reversed_opaque_axis_origin_joins_and_draw_index_invariance():
    uid = np.array(sorted(["w1:1", "w1:2"], key=free_grade.opaque, reverse=True))
    ids = np.array(sorted(map(free_grade.opaque, uid)))
    tables = {
        "routes": pl.DataFrame(
            {
                "qid": np.repeat(np.arange(2), 3),
                "route": np.tile(np.arange(3), 2),
                "formula": ["CH4"] * 6,
                "planned_draws": np.tile(free_grade.DRAWS, 2),
            }
        ),
    }
    for suffix in ("", "128"):
        tables["counts" + suffix] = pl.DataFrame({"molecule_id": ids, "count": np.array([1, 1], np.uint16)})
        tables["offers" + suffix] = pl.DataFrame(
            [(uid, 1, A, "C", "CH4", 16.0) for uid in ids], schema=free_grade.COLUMNS, orient="row"
        )
        tables["origins" + suffix] = pl.DataFrame(
            [(ids[0], 1, 2, 224, 0, -7.0), (ids[1], 1, 0, 3, 3, -1.0)],
            schema=free_resolve.ORIGINS,
            orient="row",
        )

    def view():
        return f.observations(uid, np.array([A, A]), np.arange(2), dict.fromkeys(free_grade.ARMS, tables))[
            "free"
        ]

    obs = view()
    np.testing.assert_array_equal(obs.conditional, [-1, -7])
    np.testing.assert_allclose(obs.budget, [0, np.log(32 / 160)])
    for suffix in ("", "128"):
        key = "origins" + suffix
        tables[key] = tables[key].with_columns(pl.col("draw") + 1, pl.col("route_draw") + 1)
    np.testing.assert_array_equal(obs.features(np.ones(2)), view().features(np.ones(2)))
    tables["origins"] = tables["origins"].reverse()
    with pytest.raises(ValueError, match="origin"):
        view()


def test_fixed_wrong_rival_accounts_for_refit_and_override_and_missing():
    original = menu()
    design = f.augment(original, projection([[(B, -1, 0)], [(B, -2, 2)]]), projection([[], []]))
    # New writer contribution +1, inherited refit +.25, direct gap .5. Owner 2 takes fallback.
    beta = np.zeros(45)
    beta[2] = -0.25
    beta[16] = 2
    fit = {"0": {"weights": {"both": beta}}}
    score = {"direct": np.array([0.0, -0.5, 1.0, 0.0]), "both": np.array([0.0, 0.75, 1.0, 0.0])}
    both = np.ones(2, bool)
    labels = np.array([0, 1, 0, 1], bool)

    def summary():
        return pricing.attribution(design, labels, np.zeros(2, int), fit, score, both, {"all": both})["all"]

    report = summary()
    assert report["n"] == 2 and report["crossed_up"] == 1
    assert report["mean_refit"] == 0.125 and report["mean_writer"] == 0.5
    labels[3] = False
    assert summary()["n"] == 1 and summary()["mean_total"] == 1.25
    score["both"][0] = 3
    with pytest.raises(ValueError, match="accounting"):
        summary()


def test_missing_retained_and_losing_first_and_gaining_paid():
    rr = {"direct": np.array([1.0, 0.0, 0.0]), "both": np.array([0.5, 0.04, 0.0])}
    rank = {"direct": np.array([1, 0, 0]), "both": np.array([2, 25, 0])}
    row = pricing.summary(np.array([90, 91, 91]), {"all": np.ones(3, bool)}, rr, rank)["all"]
    assert (row["n"], row["families"]) == (3, 2)
    stats = row["arms"]["both"]
    assert stats["rr"] == pytest.approx(0.18)
    assert stats["first_lost"] == stats["paid_saved"] == stats["wins"] == stats["harms"] == 1
    assert stats["differs_on_ties"] == 0
    assert stats["gross_gain"] == 0.04 and stats["gross_loss"] == 0.5


def test_unreleased_pair_refused_before_inputs():
    with pytest.raises(ValueError, match="unapproved"):
        pricing.run("a" * 64)
