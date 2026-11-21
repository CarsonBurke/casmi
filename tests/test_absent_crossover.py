from rdkit import Chem

from casmi.absent.crossover import formula, joins, propose


def _ik14(s: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


def test_crossover_joins_pieces_of_two_draws_under_the_formula():
    # phenacetin from paracetamol's aryloxy side and ethoxybenzene's ethyl side
    draws = ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccccc1"]
    target = "C10H13NO2"
    out = propose((7, draws, target, 10_000)).to_dicts()
    cross = [r for r in out if r["source"] == "cross"]
    assert _ik14("CCOc1ccc(NC(C)=O)cc1") in {r["ik14"] for r in cross}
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
