import numpy as np
import polars as pl
import pytest

from scripts.discovery import arbitrate as a


def offers():
    ids = pl.Series("uid", ["a", "b", "c"])
    counts = pl.DataFrame(
        {
            "molecule_id": sorted(map(a.opaque, ids)),
            "count": pl.Series([0, 2, 1], dtype=pl.UInt16),
        }
    )
    writer = pl.DataFrame(
        {
            "molecule_id": counts["molecule_id"][[1, 1, 2]],
            "rank": pl.Series([1, 2, 1], dtype=pl.UInt16),
            "metric_key": [s * 14 for s in "ABA"],
        }
    )
    return ids, counts, writer


def fixture():
    ids = pl.Series("uid", list("abcdef"))
    search = pl.DataFrame(
        {
            "uid": [u for u in ids for _ in range(3)],
            "mk": ["A", "B", "A"] * len(ids),
            "score": [float(s) for j in range(len(ids)) for s in (j, 0, -1)],
        }
    )
    writer = pl.DataFrame(
        {
            "uid": [u for u in ids[1:] for _ in range(2)],
            "mk": ["X", "B"] * (len(ids) - 1),
            "writer_rank": [1, 2] * (len(ids) - 1),
        }
    )
    return ids, search, writer


def test_response_validation_counts_empty_and_unknown():
    ids, counts, writer = offers()
    bound = a.bind_writer(ids, counts, writer)
    assert [a.opaque(x) for x in bound["uid"]] == writer["molecule_id"].to_list()
    with pytest.raises(ValueError, match="roster"):
        a.bind_writer(ids, counts[1:], writer)
    with pytest.raises(ValueError, match="order"):
        a.bind_writer(ids, counts, writer.reverse())
    with pytest.raises(ValueError, match="bad writer key"):
        a.bind_writer(ids, counts, writer.with_columns(metric_key=pl.lit("B" * 14)))
    with pytest.raises(ValueError, match="counts"):
        a.bind_writer(ids, counts, writer.head(2))


def test_relative_design_rejects_metadata_and_handles_permutations():
    ids, search, writer = fixture()
    with pytest.raises(ValueError, match="unexpected input"):
        a.design(ids, search.with_columns(is_true=pl.lit(True)), writer)
    with pytest.raises(ValueError, match="search list"):
        a.design(ids, search[3:], writer)
    keys, d = a.design(ids, search, writer)
    again, shifted = a.design(ids, search.reverse().with_columns(pl.col("score") + 8), writer.reverse())
    np.testing.assert_array_equal(keys, again)
    np.testing.assert_array_equal(d.x, shifted.x)
    np.testing.assert_array_equal(d.outside, shifted.outside)
    assert keys.tolist() == ["A", "B"] + ["A", "B", "X"] * 5
    np.testing.assert_array_equal(d.equal[:5], [0, 0, 1, 1, 1])
    assert d.x[4, -1] == pytest.approx(0.25)
    assert d.x[4, -3] == pytest.approx(np.log(2))


def test_expected_ties_empty_responses_and_misses():
    keys, d = a.design(*fixture())
    y = keys == np.array(list("AXXBAR"))[d.owner]
    rr, top1 = d.judge(y, d.equal)
    np.testing.assert_allclose(rr, [0.75, 11 / 18, 11 / 18, 11 / 18, 11 / 18, 0])
    np.testing.assert_allclose(top1, [0.5, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 0])
    rr, top1 = d.judge(y, d.writer)
    np.testing.assert_allclose(rr, [0, 1, 1, 0.5, 0, 0])
    np.testing.assert_array_equal(top1, [0, 1, 1, 0, 0, 0])


def test_shared_tail_and_25th_exclusive_ties():
    ids = pl.Series("uid", ["q"])
    # S0 and S28 are shared. S25 and S26 tie for the 25th exclusive slot.
    search = pl.DataFrame(
        {
            "uid": ["q"] * 29,
            "mk": [f"S{i}" for i in range(29)],
            "score": [-float(i if i != 26 else 25) for i in range(29)],
        }
    )
    writer = pl.DataFrame({"uid": ["q"] * 3, "mk": ["X", "S28", "S0"], "writer_rank": [1, 2, 3]})
    keys, d = a.design(ids, search, writer)
    assert keys[~d.retain].tolist() == ["S27"]
    assert np.count_nonzero(keys == "S28") == 1


@pytest.mark.parametrize("gate", [False, True])
def test_crossfit_excludes_every_relative_and_preserves_empty_ranks(gate):
    keys, d = a.design(*fixture())
    y = keys == np.array(list("AXBAXZ"))[d.owner]
    family = np.array([1, 2, 2, 3, 4, 5])
    split = np.array([0, 0, 1, 1, 2, 2])
    scores, fitted = a.crossfit(d, y, family, split, gate=gate)
    altered = y.copy()
    altered[d.owner <= 2] = False
    scores2, fitted2 = a.crossfit(d, altered, family, split, gate=gate)
    np.testing.assert_array_equal(scores[d.owner < 2], scores2[d.owner < 2])
    assert fitted["0"] == fitted2["0"]
    assert fitted["0"]["purged"] == 1 and fitted["0"]["train"] == 3
    np.testing.assert_array_equal(scores[d.owner == 0], d.base[d.owner == 0])
    assert all(rec["coefficients"]["search_rank"] >= 0.001 for rec in fitted.values())
    assert all(("writer_margin" in rec["coefficients"]) == gate for rec in fitted.values())
    with pytest.raises(ValueError, match="bad split"):
        a.crossfit(d, y, np.ones(6), split, gate=gate)


def test_outside_learning_and_regularized_likelihood():
    # Two keys and an outside event, with counts (1,6,3). The only free
    # predictors are offsets for the second key and for the outside event.
    x = np.zeros((20, 6))
    x[1::2, 2] = 1
    y = np.zeros(20, bool)
    y[0] = True
    y[3:14:2] = True
    beta = a.fit(x, np.ones((10, 1)), np.arange(10) * 2, y)
    p = np.exp([0, beta[2], beta[-1]])
    np.testing.assert_allclose(10 * p[1:] / p.sum() + beta[[2, -1]], [6, 3], atol=1e-5)
    y[1] = True
    with pytest.raises(ValueError, match="invalid target"):
        a.fit(x, np.ones((10, 1)), np.arange(10) * 2, y)


def test_gate_can_switch_when_only_search_confidence_changes():
    # Equal rank inputs in every query. Only the search margin indicates
    # whether a lower-ranked search rival is competitive with its leader.
    n = 36
    ids = pl.Series("uid", [f"q{i:02}" for i in range(n)])
    search = pl.DataFrame(
        {
            "uid": np.repeat(ids.to_numpy(), 2),
            "mk": ["A", "B"] * n,
            "score": [0.0, -0.01, 0.0, -8.0] * (n // 2),
        }
    )
    writer = pl.DataFrame({"uid": ids, "mk": ["X"] * n, "writer_rank": [1] * n})
    keys, d = a.design(ids, search, writer)
    target = keys == np.where(d.owner % 2 == 0, "X", "A")
    batch = np.arange(n)
    scores, _ = a.crossfit(d, target, batch, batch % 3, gate=True)
    rr = {"gate": d.judge(target, scores)[0], "v32": d.judge(target, d.base)[0]}
    np.testing.assert_array_equal(rr["gate"], np.ones(n))
    changes = a.contributions(d, target, {"all": np.ones(n, bool)}, rr)["all"]
    assert changes["writer_only"]["contribution"] == 0.5
    assert changes["search_only"]["contribution"] == 0
