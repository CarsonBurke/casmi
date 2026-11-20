import sys
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/toys"))
from astra_bond_keys import distinct_keys

from casmi.chem import metric_key
from scripts.toys.astra_bond import fit, formula_code, products, write_bond


def test_two_open_ends_write_aromatic_and_branched_graphs():
    for a, b, want in [
        ("*c1ccccc1", "*c1ccccc1", "c1ccccc1-c1ccccc1"),
        ("*C(C)O", "*Cl", "CC(O)Cl"),
        ("*[NH2+]C", "*C", "C[NH2+]C"),
    ]:
        assert metric_key(write_bond(a, b)) == metric_key(want)
        assert len(Chem.GetMolFrags(Chem.MolFromSmiles(write_bond(a, b)))) == 1


def test_symmetric_halves_need_independent_donors():
    class Cuts:
        info = {0: (formula_code("CH3"), 15.0, 1)}

        def pieces(self, _):
            return [0]

    class Peaks:
        def peak(self, _):
            return 1.0

    assert products(Cuts(), "C2H6", [1], Peaks())[0] == []
    pairs, x, donors = products(Cuts(), "C2H6", [1, 2], Peaks())
    assert pairs == [(0, 0)] and donors == [(1, 2)]
    beta, r = fit([(x, np.array([True]))])
    assert r["positive"] == 1 and np.allclose(beta, 0)


def test_formula_complement_conserves_charge_and_rare_elements():
    assert formula_code("CH3+") + formula_code("O-") == formula_code("CH3O")
    assert formula_code("FeH2") != formula_code("H2")


def test_conditional_fit_rewards_informative_evidence_and_ignores_unreachable_training_bags():
    x = np.zeros((3, 8))
    x[:, 0] = [0, 1, 1]
    reachable = (x, np.array([False, True, True]))
    unreachable = (x * 10, np.zeros(3, dtype=bool))
    beta, info = fit([unreachable, reachable])
    assert info["positive"] == info["competitive"] == 1
    assert beta[0] > 0 and np.all(beta[1:] == 0)
    assert np.allclose(fit([reachable])[0], beta)


def test_issue_key_collapses_seams_before_cutoff_and_keeps_best_emission():
    ranks = pl.DataFrame({"arm": ["own", "alt", "own", "own", "alt"], "pair": [1, 2, 2, 3, 4]})
    outputs = pl.DataFrame({"pair": [1, 2, 3, 4], "key": ["K", "K", "J", None]})
    got = distinct_keys(ranks, outputs, ["arm"]).select("arm", "pair", "key", "rank")
    assert got.rows() == [("own", 1, "K", 1), ("alt", 2, "K", 1), ("own", 3, "J", 2)]
