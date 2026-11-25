import numpy as np
import polars as pl
import torch

from casmi.setrank import SetRank
from casmi.setrank_features import pair_features
from casmi.setrank_nomination import nominate, nominate_many


def test_union_reaches_reader_heads_and_reuses_the_best_scored_alias():
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1],
        "mkey": [key * 14 for key in "AABCD"],
        "ik14": ["a1", "a2", "b", "c", "d"],
        "r1": [9., 1., 4., 3., float("inf")],
        "r2": [0., 10., 0., 9., None],
        "r3": [1., 1., 11., 2., float("nan")],
    })
    got = nominate(rows, ["r1", "r2", "r3"], limit=2)
    assert got["ik14"].to_list() == ["a1", "b"]
    assert nominate(rows.reverse(), ["r1", "r2", "r3"], limit=2).equals(got)
    assert nominate(rows, ["r2", "r1", "r3"], limit=2)["ik14"].to_list() == ["a2", "b"]


def test_nomination_treats_tied_zeros_as_a_block_and_ignores_missing_scores():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1, 1],
        "mkey": [key * 14 for key in "ABCDE"],
        "ik14": ["a", "b", "c", "d", "e"],
        "kin2": [1., 3., 2., None, None],
        "analog": [0., 0., 0., None, 7.],
    })
    got = nominate(rows, ["kin2", "analog"], limit=2)
    assert got.select("ik14", "nomination_rank").rows() == [("b", 1), ("c", 2), ("e", 1)]


def test_128_nominees_fit_the_structural_attention_interface():
    fingerprints = np.ones((128, 32), dtype=np.uint64)
    similarity, relations = pair_features(fingerprints, [None] * 128)
    model = SetRank(1, 1, 1, width=16)
    with torch.no_grad():
        logits = model(torch.zeros((1, 128, 1)), torch.zeros((1, 128, 1)), torch.zeros((1, 1)),
                       torch.zeros((1, 128), dtype=torch.int32),
                       torch.from_numpy(similarity).unsqueeze(0), torch.from_numpy(relations).unsqueeze(0))
    assert logits.shape == (1, 129)
    assert logits.isfinite().all()


def test_shared_reader_ranks_preserve_each_arms_votes_and_drawings():
    rows = pl.DataFrame({
        "qid": [0, 0, 0],
        "mkey": [key * 14 for key in "AAB"],
        "ik14": ["a1", "a2", "b"],
        "kin2": [5., 0., 2.],
        "another": [0., 9., 1.],
    })
    arms = {"control": ["kin2"], "union": ["another", "kin2"]}
    paired = nominate_many(rows, arms)
    for name, channels in arms.items():
        assert paired[name].equals(nominate(rows, channels))
    assert paired["union"]["ik14"].to_list() == ["a2", "b"]
