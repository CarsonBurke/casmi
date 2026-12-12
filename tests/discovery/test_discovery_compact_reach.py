"""Only tiny synthetic molecules. Never opens a compact audience or its answers."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import metric_key
from casmi.structure.graph import drawn_graph
from scripts.discovery.compact_reach import Grammar, bridges, cached_keys, projected
from scripts.discovery.cross_source_grammar import Unit, catalog
from scripts.discovery.cross_source_index import values
from scripts.discovery.cross_source_mixed_index import expand
from scripts.discovery.cross_source_search import Policy
from scripts.discovery.far_proposer_grammar import index, sha
from scripts.discovery.generated_search import bank


def graph(name):
    return tuple(a.astype(np.int64) for a in drawn_graph(Chem.MolFromSmiles(name)))


def make_grammar(donors=("CCC", "NCCO")):
    examples = [
        Unit(kind, "synthetic", text, 0.1)
        for kind, text in [
            ("acid", "O=C(O)C"),
            ("acid", "O=C(O)CC"),
            ("base", "NC"),
            ("base", "OC"),
            ("link", "NC(C)C(=O)O"),
            ("link", "N1CCCC1C(=O)O"),
            ("link", "OCC(=O)O"),
        ]
    ]
    tables = catalog(examples, {u.parent: graph(u.parent) for u in examples})
    sites = {}
    for name in ("acid", "base"):
        off, m, w = values(tables[name]["drawing"])
        sites.update({name + "_offset": off, name + "_masses": m, name + "_weight": w})
    basis = list(tables.values())
    frozen = Policy(basis, sites)
    direct, _ = index([graph(v) for v in donors])
    extra, _, _ = expand(direct)
    return Grammar(direct, extra, frozen, basis, [graph(v + "O") for v in tables["link"]["text"]])


def test_every_small_primitive_derivation_and_precursor_endpoint():
    pure = make_grammar().pure
    p = pure.spec
    for code in range(p.capacity):
        text = p.write(code)
        g = graph(text)
        _, ends = bridges(g)
        paths, _ = pure.paths(g, ends)
        assert code in paths
        mass = ExactMolWt(Chem.MolFromSmiles(text))
        for delta in (0.0, -0.005001, -0.004999, 0.004999, 0.005001):
            centres = np.array([mass + delta])
            assert set(pure.filter(paths, centres)) == set(p.legal(centres)) & paths


@pytest.mark.parametrize(
    "smiles,family",
    [("CCCCCC", "bridge"), ("C1CCCCC1", "ring"), ("CC(=O)NCCO", "mixed"), ("CC(=O)NC(C)C(=O)NC", "pure")],
)
def test_complete_tiny_witnesses(smiles, family):
    grammar = make_grammar()
    mass = np.array([ExactMolWt(Chem.MolFromSmiles(smiles))])
    support, terms, _ = grammar.invert(graph(smiles), mass)
    assert support[family]
    assert metric_key(smiles) in map(metric_key, terms[family])
    assert not grammar.invert(graph(smiles), mass + 0.15)[1][family]


def test_mixed_both_measured_novelty_rejection():
    grammar = make_grammar(["CC(=O)O", "NCCO"])
    ref = "CC(=O)NCCO"
    _, terms, trace = grammar.invert(graph(ref), np.array([ExactMolWt(Chem.MolFromSmiles(ref))]))
    assert trace["mixed_paired"] and not terms["mixed"]


def test_projection_exactly_binds_historical_bytes(tmp_path):
    raw, _ = index([graph("CCC"), graph("COC")])
    table, flags, _ = expand(raw)
    mask = np.array([True, False])
    stage, labels = bank(table.drop("skeleton"), flags, mask)
    held, _ = bank(stage, labels, mask[mask])
    file = tmp_path / "record.arrow"
    held.write_ipc(file)
    assert projected(table, flags, mask, sha(file), tmp_path).drop("skeleton").equals(held)
    with pytest.raises(ValueError, match="dictionary"):
        projected(table, flags, ~mask, sha(file), tmp_path)


def test_distinct_new_key_bound_and_historical_hits():
    class Store:
        def held(self, names):
            assert names.to_list() == ["A", "B", "C"]
            return pl.DataFrame({"smiles": ["A"], "key": [b"abc"]})

        def keys(self, names, **kwargs):
            assert names == ["B"]
            return [b"bd"]

    signed, stats = cached_keys(["C", "B", "A", "B"], Store(), 1)
    assert signed == {"A": b"abc", "B": b"bd"} and stats == {"distinct": 3, "new": 1, "unresolved": 1}


def test_disjoint_pure_endpoints_still_need_a_legal_connector():
    grammar = make_grammar()
    expected = "CC(=O)NCCCCC(=O)NC"
    g = graph(expected)
    _, terminals = bridges(g)
    paths, status = grammar.pure.paths(g, terminals)
    assert status["nonoverlap"] and not paths
