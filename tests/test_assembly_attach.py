import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.studies.assembly_ceiling import (
    N_HASH,
    SITE_TYPES,
    SitePrior,
    _attach_task,
    _classes,
    _key14,
    _rr_by_cut,
    _split,
)


def _acyl_oxygen_bond(mol):
    """The ester's C(=O)-O single bond."""
    return next(b.GetIdx() for b in mol.GetBonds() if b.GetBondTypeAsDouble() == 1 and not b.IsInRing()
                and sorted(x.GetSymbol() + str(x.GetDegree()) for x in (b.GetBeginAtom(), b.GetEndAtom())) == ["C3", "O2"])


def test_split_caps_both_pieces():
    mol = Chem.MolFromSmiles("CC(=O)OCC")
    m, u, v, fa, fb = _split(mol, _acyl_oxygen_bond(mol))
    pieces = sorted(Chem.MolToSmiles(x) for x in Chem.GetMolFrags(m, asMols=True))
    assert pieces == sorted([Chem.CanonSmiles("CC=O"), Chem.CanonSmiles("CCO")])
    # acetaldehyde: CH3 and CHO bear H; ethanol: CH3, CH2, OH
    assert len(_classes(m, fa)) + len(_classes(m, fb)) == 5


def test_attach_finds_the_truth_and_merges_symmetric_sites():
    smiles = "CC(=O)Oc1ccc(O)cc1"
    mol = Chem.MolFromSmiles(smiles)
    bonds = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondTypeAsDouble() == 1]
    pairs, sites, info = _attach_task((0, smiles, bonds))
    j = pl.DataFrame(pairs, schema=["t", "b1", "ra", "rb", "na", "nb", "key", "true"], orient="row")
    assert info["truth"] == _key14(mol)
    true = j.filter("true")
    assert true.height == len(bonds)  # one true class pair a cut
    assert (true["key"] == info["truth"]).all()
    # cut at C(=O)-O: acetaldehyde (CH3, CHO) and hydroquinone (both OH one class, the four CH one class)
    cut = _acyl_oxygen_bond(mol)
    assert sorted(x[4] for x in sites if x[1] == cut) == [1, 1, 2, 4]
    assert j.filter(pl.col("b1") == cut)["key"].n_unique() == 4


def _joins(rows):
    return pl.DataFrame(rows, schema={"t": pl.UInt32, "b1": pl.Int16, "ra": pl.Int32, "rb": pl.Int32, "na": pl.Int32,
                                      "nb": pl.Int32, "key": pl.String, "true": pl.Boolean, "truth_key": pl.String},
                        orient="row")


def test_rr_uniform_and_ties():
    # four distinct keys, the truth one of them: uniform E[RR] = (1 + 1/2 + 1/3 + 1/4) / 4
    rows = [(0, 1, a, b, 1, 1, k, k == "T", "T") for a, b, k in [(0, 0, "T"), (0, 1, "X"), (1, 0, "Y"), (1, 1, "Z")]]
    r = _rr_by_cut(_joins(rows), None, None)
    assert r["n_keys"][0] == 4 and r["has_truth"][0]
    assert r["rr_uniform"][0] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert r["rr_prior"][0] == pytest.approx(1 / 2.5)  # a flat prior: every key tied, expected rank 2.5


def test_rr_key_weight_sums_its_class_pairs():
    sites = pl.DataFrame({"t": [0] * 4, "b1": [1] * 4, "side": [0, 0, 1, 1], "r": [0, 1, 0, 1], "n": [1] * 4,
                          "h0": [0, 1, 2, 3], "h1": [4, 5, 6, 7], "ty": [0] * 4},
                         schema={"t": pl.UInt32, "b1": pl.Int16, "side": pl.Int8, "r": pl.Int32, "n": pl.Int32,
                                 "h0": pl.Int64, "h1": pl.Int64, "ty": pl.Int8})
    U = np.zeros(N_HASH, np.float32)
    U[1] = 1.0  # site class 1 of piece a preferred
    model = SitePrior(U, np.zeros(N_HASH, np.float32), np.zeros((SITE_TYPES, SITE_TYPES), np.float32))
    # key T from (0, 0) and (0, 1): weight 2; key X from (1, 0), (1, 1): weight 2e > 2. Truth T ranks 2nd.
    rows = [(0, 1, 0, 0, 1, 1, "T", True, "T"), (0, 1, 0, 1, 1, 1, "T", False, "T"),
            (0, 1, 1, 0, 1, 1, "X", False, "T"), (0, 1, 1, 1, 1, 1, "X", False, "T")]
    assert _rr_by_cut(_joins(rows), sites, model)["rr_prior"][0] == pytest.approx(1 / 2)
    U[1] = -1.0
    assert _rr_by_cut(_joins(rows), sites, model)["rr_prior"][0] == pytest.approx(1.0)


def test_prior_at_zero_is_uniform_over_site_atoms():
    # one example: piece a has classes of 1 and 2 atoms, piece b of 3; the true pair is (class of 2, class of 3)
    d = pl.DataFrame({"ex": [7, 7, 7], "side": [0, 0, 1], "n": [1, 2, 3], "h0": [0, 1, 2], "h1": [3, 4, 5],
                      "ty": [0, 1, 2], "true": [False, True, True]},
                     schema={"ex": pl.Int64, "side": pl.Int8, "n": pl.Int32, "h0": pl.Int64, "h1": pl.Int64,
                             "ty": pl.Int8, "true": pl.Boolean})
    zero = np.zeros(N_HASH, np.float32)
    model = SitePrior(zero, zero, np.zeros((SITE_TYPES, SITE_TYPES), np.float32))
    assert model.loss(d) == pytest.approx(np.log(3 * 3) - np.log(2 * 3), abs=1e-5)


@pytest.mark.parametrize("smiles, symbols, expected", [
    ("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", ("C", "O"), "glycosidic"),  # phenyl glucoside: anomeric C to the aryl O
    ("OCC1OC(c2ccccc2)C(O)C(O)C1O", ("C", "C"), "C-glycosidic"),  # aryl C-glucoside
    ("O=c1cc(-c2ccccc2)oc2ccccc12", ("C", "C"), "C-C"),  # flavone C2-aryl: an aromatic ring O is no sugar
])
def test_bond_classes(smiles, symbols, expected):
    from casmi.studies.assembly_ceiling import bond_classes

    mol = Chem.MolFromSmiles(smiles)
    bonds = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondTypeAsDouble() == 1
             and sorted((b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())) == sorted(symbols)
             and all(x.IsInRing() for x in (b.GetBeginAtom(), b.GetEndAtom())) == (expected != "glycosidic")]
    assert expected in bond_classes(mol, bonds)
