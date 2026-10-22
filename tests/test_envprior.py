"""The environment prior (`casmi.envprior`): leave-one-out counts and the substitution-pattern preference."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.envprior import ENV_SCORES, count_environments, env_scores, environments

PARA = ["Oc1ccc(C)cc1", "Oc1ccc(CC)cc1", "Oc1ccc(CCC)cc1", "Oc1ccc(OC)cc1", "Oc1ccc(Cl)cc1"]
BG = ["CCCC", "CCN", "c1ccccc1", "CC(=O)O", "Cc1cccc(O)c1"]


def keys(smiles: list[str]) -> list[str]:
    return [f"K{i:013d}" for i in range(len(smiles))]


def test_environments_are_distinct_and_ascending_per_molecule():
    ids, off = environments(["CCO", "not a smiles", "c1ccccc1O", "CCO"], workers=1, chunk=2)
    assert len(off) == 5 and off[2] == off[1]  # the unparsable molecule has none
    for a, b in zip(off[:-1], off[1:], strict=True):
        assert (np.diff(ids[a:b].astype(np.int64)) > 0).all()
    np.testing.assert_array_equal(ids[off[0]:off[1]], ids[off[3]:off[4]])


def test_a_counted_structure_scores_as_if_it_were_not_counted():
    nat_keys = keys(PARA)
    with_it = count_environments(PARA, nat_keys, BG, [f"B{i:013d}" for i in range(len(BG))])
    without = count_environments(PARA[1:], nat_keys[1:], BG, [f"B{i:013d}" for i in range(len(BG))])
    cands = pl.DataFrame({"qid": [0], "ik14": [nat_keys[0]], "smiles": [PARA[0]]})
    a, b = env_scores(cands, with_it), env_scores(cands, without)
    for c in ENV_SCORES:
        assert a[c][0] == pytest.approx(b[c][0])
    # The same left out of the background.
    bg_keys = [f"B{i:013d}" for i in range(len(BG))]
    full = count_environments(PARA, nat_keys, BG, bg_keys)
    part = count_environments(PARA, nat_keys, BG[:-1], bg_keys[:-1])
    cands = pl.DataFrame({"qid": [0], "ik14": [bg_keys[-1]], "smiles": [BG[-1]]})
    for c in ENV_SCORES:
        assert env_scores(cands, full)[c][0] == pytest.approx(env_scores(cands, part)[c][0])


def test_the_corpus_substitution_pattern_scores_higher_than_its_regioisomer():
    # para- and meta-cresol: one formula, one scaffold; only the para pattern is in the natural products (in
    # other molecules: p-cresol itself is not counted)
    counts = count_environments(PARA[1:], keys(PARA[1:]), BG, [f"B{i:013d}" for i in range(len(BG))])
    cands = pl.DataFrame({"qid": [1, 1, 2], "ik14": ["PARAxxxxxxxxxx", "METAxxxxxxxxxx", "NONExxxxxxxxxx"],
                          "smiles": ["Oc1ccc(C)cc1", "Oc1cccc(C)c1", "bad"]})
    s = env_scores(cands, counts)
    assert s["qid"].to_list() == [1, 1, 2] and s["ik14"].to_list() == cands["ik14"].to_list()
    para, meta = s.row(0, named=True), s.row(1, named=True)
    assert para["env_np"] > meta["env_np"] and para["env_ratio"] > meta["env_ratio"]
    assert para["env_seen"] > meta["env_seen"] and meta["env_np_min"] == 0
    assert all(s.row(2, named=True)[c] is None for c in ENV_SCORES)


def test_scores_follow_the_candidates_order_and_workers_agree():
    counts = count_environments(PARA, keys(PARA), BG, [f"B{i:013d}" for i in range(len(BG))])
    smiles = ["Oc1cccc(C)c1", PARA[2], "CCO", PARA[2], None]
    cands = pl.DataFrame({"qid": [3, 1, 2, 1, 0], "ik14": ["M" * 14, keys(PARA)[2], "E" * 14, keys(PARA)[2], "N" * 14],
                          "smiles": smiles})
    one = env_scores(cands, counts, workers=1)
    assert one.select("qid", "ik14").equals(cands.select("qid", "ik14"))
    assert one.row(1) == one.row(3)
    ids1, off1 = environments(smiles * 3, workers=1, chunk=2)
    ids2, off2 = environments(smiles * 3, workers=2, chunk=2)
    np.testing.assert_array_equal(ids1, ids2)
    np.testing.assert_array_equal(off1, off2)
