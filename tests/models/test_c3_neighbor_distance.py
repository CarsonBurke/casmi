from types import SimpleNamespace

import pytest
from rdkit import Chem

from casmi.absent import neighbor_distance as nd


def test_drawings_cache_stereo_free_canonical_tautomers():
    left = nd.load_drawing("C[C@H](O)F")
    right = nd.load_drawing("C[C@@H](O)F")
    assert left is nd.load_drawing("C[C@H](O)F")
    assert nd.compare_drawings(left, right).edit_ops == 0
    enol = nd.load_drawing("OC1=CC=CC=N1")
    keto = nd.load_drawing("O=C1CC=CC=N1")
    assert enol.smiles == keto.smiles
    assert nd.compare_drawings(enol, keto).mcs_jaccard == 1.0
    assert nd.load_drawing("[2H]O").heavy == 1
    assert nd.load_drawing("[2H][2H]") is None
    assert nd.load_drawing("") is None


def test_brics_reports_only_nontrivial_attachment_labeled_cut_products():
    anisole = nd.load_drawing("COc1ccccc1")
    phenetole = nd.load_drawing("CCOc1ccccc1")
    pair = nd.compare_drawings(anisole, phenetole)
    assert anisole.brics == phenetole.brics == frozenset({("[16*]c1ccccc1", 6)})
    assert pair.scaffold_match and pair.brics_atoms == 6
    assert pair.brics_truth_fraction == 0.75
    assert nd.load_drawing("COc1ccccc1.CCCCCCC").brics == anisole.brics
    assert nd.load_drawing("c1ccccc1").brics == frozenset()
    assert not nd.compare_drawings(nd.load_drawing("CC"), nd.load_drawing("CCC")).scaffold_match


def test_mcs_keeps_ring_membership_completeness_and_exact_bond_orders():
    cyclohexane = nd.load_drawing("C1CCCCC1")
    for other in ("CCCCCC", "C1CCCC1"):
        pair = nd.compare_drawings(cyclohexane, nd.load_drawing(other))
        assert pair.mcs_atoms == pair.mcs_atoms_upper == 0
        assert pair.mcs_element_upper > 0
        assert not pair.mcs_canceled

    pair = nd.compare_drawings(nd.load_drawing("CCC=CC"), nd.load_drawing("CCCCC"))
    assert (pair.mcs_atoms, pair.mcs_bonds, pair.mcs_atoms_upper) == (3, 2, 3)
    assert pair.mcs_truth_fraction == 0.6
    assert pair.mcs_jaccard == pytest.approx(3 / 7)


def test_whole_tree_certificate_saves_search_and_uses_both_heavy_counts(monkeypatch):
    def unexpected_search(*args):
        pytest.fail("a verified whole tree match already certifies the maximum")

    monkeypatch.setattr(nd.rdFMCS, "FindMCS", unexpected_search)
    ethane, butane = map(nd.load_drawing, ("CC", "CCCC"))
    forward = nd.compare_drawings(ethane, butane)
    reverse = nd.compare_drawings(butane, ethane)
    assert forward.mcs_atoms == reverse.mcs_atoms == 2
    assert forward.edit_ops == reverse.edit_ops == 1
    assert forward.mcs_truth_fraction == 1.0
    assert reverse.mcs_truth_fraction == forward.mcs_jaccard == reverse.mcs_jaccard == 0.5


def test_canceled_search_reports_witness_and_element_upper_once(monkeypatch):
    def find(mols, params):
        assert params.Timeout == 3
        assert not params.MaximizeBonds
        for fields in (params.AtomCompareParameters, params.BondCompareParameters):
            assert fields.RingMatchesRingOnly and fields.CompleteRingsOnly
        assert params.AtomTyper == nd.rdFMCS.AtomCompare.CompareElements
        assert params.BondTyper == nd.rdFMCS.BondCompare.CompareOrderExact
        calls.append(mols)
        return SimpleNamespace(
            numAtoms=2, numBonds=1, canceled=True, queryMol=Chem.MolFromSmarts("[#6]-[#6]"),
        )

    calls = []
    monkeypatch.setattr(nd.rdFMCS, "FindMCS", find)
    pair = nd.compare_drawings(nd.load_drawing("CCC=CC"), nd.load_drawing("CCCCCO"), timeout=3)
    assert len(calls) == 1
    assert pair.mcs_canceled
    assert (pair.mcs_atoms, pair.mcs_atoms_upper, pair.mcs_element_upper) == (2, 5, 5)
    assert pair.mcs_truth_fraction == 0.4
    assert pair.mcs_truth_fraction_upper == 1.0
    assert pair.mcs_jaccard == pytest.approx(2 / 9)
    assert pair.mcs_jaccard_upper == pytest.approx(5 / 6)
    assert pair.edit_ops is not None


@pytest.mark.parametrize("bad_timeout", [0, -1, 2.0, True, "1"])
def test_timeout_requires_positive_integer(bad_timeout):
    drawing = nd.load_drawing("CC")
    with pytest.raises(ValueError, match="positive integer"):
        nd.compare_drawings(drawing, drawing, timeout=bad_timeout)
