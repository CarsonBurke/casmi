from rdkit import Chem

from scripts.bench.key_topology import relax


def test_topology_screen_preserves_element_and_adjacency_constraints():
    query = Chem.MolFromSmarts(relax("[C,N;!H0]-[C]=[O,S]"))
    assert Chem.MolFromSmiles("COc1ccccc1").HasSubstructMatch(query)
    assert Chem.MolFromSmiles("CCS").HasSubstructMatch(query)
    assert not Chem.MolFromSmiles("CCC").HasSubstructMatch(query)
    assert not Chem.MolFromSmiles("CC.O").HasSubstructMatch(query)


def test_topology_screen_relaxes_an_unknown_disjunct():
    query = Chem.MolFromSmarts(relax("[$([N]-[c]),#8]-[C]"))
    assert Chem.MolFromSmiles("CC").HasSubstructMatch(query)
