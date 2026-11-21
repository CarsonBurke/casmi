from rdkit import Chem

from casmi.absent.crossover import formula, joins, propose


def _ik14(s: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


def test_crossover_joins_pieces_of_two_draws_under_the_formula():
    # phenacetin from paracetamol's aryloxy side and ethoxybenzene's ethyl side
    draws = ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccccc1"]
    target = "C10H13NO2"
    out = propose((7, draws, target, 10_000, "CCOc1ccc(NC(C)=O)cc1")).to_dicts()
    cross = [r for r in out if r["source"] == "cross"]
    assert _ik14("CCOc1ccc(NC(C)=O)cc1") in {r["ik14"] for r in cross}
    assert [r["ik14"] for r in out if r["is_true"]] == [_ik14("CCOc1ccc(NC(C)=O)cc1")]
    assert all(formula(Chem.rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(r["smiles"]))) == formula(target)
               for r in cross)
    assert len({r["ik14"] for r in out}) == len(out)  # distinct products, none a draw
    assert [r["rank"] for r in cross] == list(range(1, len(cross) + 1))


def test_joins_are_unordered_pairs_by_donor_rank():
    js = joins(["CCO", "CCN"], formula("C4H10O"))
    keys = [(hi, lo) for hi, lo, _, _ in js]
    assert keys == sorted(keys)
    assert len({frozenset((a, b)) for _, _, a, b in js}) == len(js)


def test_rr_counts_null_rivals_level_and_null_truths_zero():
    import numpy as np
    import polars as pl

    from casmi.absent.crossover import _rr
    from casmi.metric import expected_rr

    rows = pl.DataFrame({"qid": [1, 1, 1, 2, 2], "is_true": [True, False, False, True, False],
                         "F": [1.0, 2.0, None, None, 0.0], "pmi": [0.0, 0.0, 0.0, 0.0, 0.0],
                         "prop": [False] * 5})
    r = dict(_rr(rows, {"F": 1.0, "pmi": .1}).iter_rows())
    assert abs(r[1] - float(expected_rr(np.array([1]), np.array([1]))[0])) < 1e-12  # one better, one null level with it
    assert r[2] == 0.0


def test_rr_offset_moves_proposals_only():
    import polars as pl

    from casmi.absent.crossover import _rr

    rows = pl.DataFrame({"qid": [1, 1, 1], "is_true": [True, False, False], "prop": [False, True, False],
                         "F": [1.0, 2.0, 0.0]})
    assert dict(_rr(rows, {"F": 1.0}).iter_rows())[1] == 0.5
    assert dict(_rr(rows, {"F": 1.0}, -float("inf")).iter_rows())[1] == 1.0
    assert dict(_rr(rows, {"F": 1.0}, -0.5).iter_rows())[1] == 0.5


def test_joins_keep_self_pairs():
    # biphenyl is phenyl + phenyl: one piece on both sides
    out = propose((1, ["c1ccccc1"], "C12H10", 1000, "c1ccc(-c2ccccc2)cc1")).to_dicts()
    assert any(r["is_true"] and r["source"] == "cross" for r in out)


def test_truth_keys_cover_tautomers():
    from casmi.absent.crossover import truth_keys

    assert _ik14("Oc1ccccn1") in truth_keys("O=c1cccc[nH]1")


def test_rr_proposals_last_puts_unscored_proposals_below():
    import polars as pl

    from casmi.absent.crossover import _rr

    rows = pl.DataFrame({"qid": [1, 1, 1], "is_true": [True, False, False], "prop": [False, True, True],
                         "F": [1.0, None, 2.0]})
    assert dict(_rr(rows, {"F": 1.0}, -float("inf")).iter_rows())[1] == 1.0


def test_metric_dedupe_drops_listed_and_repeated_tautomers():
    import polars as pl

    from casmi.absent.crossover import _metric_dedupe
    from casmi.chem import metric_key

    hp, pyr = "Oc1ccccn1", "O=c1cccc[nH]1"  # one metric key, two plain keys
    props = pl.DataFrame({"qid": [1, 1, 1, 2], "ik14": [_ik14(hp), _ik14(pyr), _ik14("CCO"), _ik14("CCO")],
                          "smiles": [hp, pyr, "CCO", "CCO"], "source": ["draw", "cross", "cross", "draw"],
                          "rank": [1, 1, 2, 1], "is_true": [False] * 4, "F": [1.0, 2.0, 0.5, 0.0],
                          "pmi": [0.0] * 4, "canon": [0.0] * 4})
    catalogue = pl.DataFrame({"qid": [2], "ik14": [metric_key("CCO")]})
    kept, report = _metric_dedupe(props, catalogue, workers=1)
    assert kept.select("qid", "smiles").rows() == [(1, hp), (1, "CCO")]
    assert report["listed_dropped"] == 1 and report["repeat_dropped"] == 1
