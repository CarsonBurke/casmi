import polars as pl
import pytest

from scripts.physics.own_negatives import admit_lists, own_lists


def fixtures():
    bags = pl.DataFrame({
        "bag_id": ["train", "held", "copy"], "formula": ["F1", "F2", "F3"], "truth_key": ["T", "H", "C"],
        "truth_smiles": ["truth", "held", "copy"], "spectra": [[8, 2], [3], [7, 9]],
    })
    rows = [
        ("train", "X", "alias-x", "own_write", "c5", 1, "F1", "F1"),
        ("train", "X", "draw-x", "own_write", "c2", 1, "F1", "F1"),
        ("train", "U", "draw-u", "own_write", "c5", 2, "F1", "F1"),
        ("train", "T", "truth-alias", "own_write", "c2", 1, "F1", "F1"),
        ("train", "Y", "outside", "own_write", "c2", 1, "F4", "F1"),
        ("train", "Z", "wrong-bag", "own_write", "c2", 1, "F1", "F4"),
        ("train", "P", "pool", "search_pool", "c2", 1, "F1", "F1"),
        ("held", "I", "held-write", "own_write", "c2", 1, "F2", "F2"),
        ("copy", "J", "copy-write", "own_write", "c2", 1, "F3", "F3"),
    ]
    names = ["bag_id", "metric_key", "smiles", "source", "producer", "rank", "candidate_formula", "native_hypothesis_formula"]
    return bags, pl.DataFrame(rows, schema=names, orient="row")


def test_own_negatives_use_only_native_writes_and_keep_physical_bag_order():
    bags, obs = fixtures()
    bound, train, provenance = own_lists(bags, obs, ["F2"], [7], primary="c2", independent=["c5"], limit=8)
    assert bound["spectra"].to_list() == [[8, 2]]
    assert train.select("metric_key", "smiles", "is_true").rows() == [
        ("T", "truth", True), ("U", "draw-u", False), ("X", "draw-x", False),
    ]
    assert provenance.filter(pl.col("metric_key") == "X")["producer"].to_list() == ["c2", "c5"]


def test_independent_writer_cannot_substitute_for_required_c2():
    bags, obs = fixtures()
    with pytest.raises(ValueError, match="required producer"):
        own_lists(bags, obs.filter(pl.col("producer") == "c5"), ["F2"], [7], primary="c2", independent=["c5"], limit=8)


def test_c2_minimum_counts_only_complete_own_writes_per_bag():
    roster = pl.DataFrame({
        "qid": [1] * 4 + [2] * 4 + [3] * 3,
        "is_true": [True, False, False, False] * 2 + [True, False, False],
        "source": ["truth", "own_write", "own_write", "own_write", "truth", "own_write", "own_write",
                   "search_pool", "truth", "own_write", "own_write"],
        "producer": [None, "c2", "c2", "c5", None, "c2", "c2", "c2", None, "c2", "c2"],
        "fragment_status": [0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0],
    })
    assert admit_lists(roster, "c2", 2).equals(roster.head(4))


def test_placement_trainer_keeps_complete_bags_from_both_writers():
    from scripts.physics.fit_own import known_bags

    roster = pl.DataFrame({
        "qid": [1, 1, 2, 2, 3, 3], "drawing_id": [10, 11, 10, 12, 10, 11],
        "row": [20, 21, 20, 22, 20, 21], "fragment_status": [0] * 6,
        "spectrum_rows": [[5], [5], [5], [5], [5, 6], [5, 6]],
        "is_true": [True, False] * 3, "producer": [None, "c2", None, "c5", None, "c2"],
    })
    req = pl.DataFrame({"row": [20, 21, 22, 20], "spectrum_row": [5, 5, 5, 6]})
    assert known_bags(roster, req)["qid"].to_list() == [1, 1, 2, 2]


def test_placement_list_loss_is_equal_weight_per_bag_and_offset_invariant():
    import torch

    from scripts.physics.fit_own import list_loss

    score = torch.tensor([0., 1., 1., 2., 4.], requires_grad=True)
    group = torch.tensor([0, 0, 1, 1, 1])
    truth = torch.tensor([True, False, False, True, False])
    expected = (score[:2].logsumexp(0) - score[0] + score[2:].logsumexp(0) - score[3]) / 2
    actual = list_loss(score, group, truth, 2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual, list_loss(score + torch.tensor([15., 15., -8., -8., -8.]), group, truth, 2))


def test_search_rivals_preserve_native_negatives_and_exclude_cross_formula():
    from scripts.physics.own_negatives import search_rivals

    bags, obs = fixtures()
    bags, selected, _ = own_lists(bags, obs, ["F2"], [7], primary="c2", independent=["c5"], limit=8)
    extra = obs.filter(pl.col("source") == "search_pool")
    extra = pl.concat([extra, extra.with_columns(metric_key=pl.lit("X")),
                       extra.with_columns(metric_key=pl.lit("other"), candidate_formula=pl.lit("F2"))])
    assert search_rivals(bags, selected, extra, 2)["metric_key"].to_list() == ["P"]
