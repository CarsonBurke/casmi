"""Attachment projection preserves exact individual roles."""

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery.cross_source_mixed_index import DIRECT, expand
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import index


def graph(name):
    return tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(name)))


def test_exact_owner_deletion_after_site_expansion():
    molecules = [graph(s) for s in ("CCO", "CCN", "NCCOc1ccccc1", "OCCNc1ccccc1", "CCC(O)CN")]
    direct, _ = index(molecules)
    table, bits, _ = expand(direct)
    assert table.filter((pl.col("partners") & DIRECT) == DIRECT)["drawing"].equals(direct["drawing"])
    assert len(table) > len(direct)
    for keep in ([2], [1, 3], [0, 2, 4], [0, 1, 3, 4]):
        reference, _ = index([molecules[i] for i in keep])
        allowed, _, _ = expand(reference)
        assert subset(table, bits, np.isin(np.arange(len(molecules)), keep)).equals(allowed)


def test_exact_role_and_novelty_restriction():
    from scripts.discovery.cross_source_mixed import affinity

    masses = np.array([30.0, 30.0, 30.0])
    empty = np.empty(0)
    args = (
        np.arange(6, dtype=np.int32),
        np.array([40.0]),
        empty,
        empty,
        np.array([10.0, 10.0]),
        masses,
        np.array([2, 0, 3]),
        np.array([True, False]),
        np.array([True, True, False]),
        1,
        np.zeros(2),
        np.zeros(2),
        np.zeros(3),
        np.zeros(3),
        np.zeros(2, bool),
    )
    scores, paths = affinity(*args)
    # Site 0 is already known with that complementary synthetic partner.
    # Site 1 accepts the new synthetic base. Site 2 is a new oxygen site.
    assert paths.tolist() == [3, 4]
    assert np.allclose(scores, [0.0, -0.55])


def test_mixed_actually_builds_new_structure():
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi.chem import PROTON
    from scripts.discovery.cross_source_grammar import Unit, catalog
    from scripts.discovery.cross_source_index import values
    from scripts.discovery.cross_source_mixed import Mixed

    specs = [Unit("acid", "chain", "O=C(O)C", 0.0), Unit("base", "amine", "NC", 0.0)]
    tables = catalog(specs, {v.parent: graph(v.parent) for v in specs})
    sites = {}
    for name in ("acid", "base"):
        off, mass, weight = values(tables[name]["drawing"])
        sites.update({name + "_offset": off, name + "_masses": mass, name + "_weight": weight})
    direct, _ = index([graph("NCCO")])
    measured, _, _ = expand(direct)
    policy = Mixed(list(tables.values()), sites, measured)
    product = "CC(=O)NCCO"
    frame = pl.DataFrame(
        {
            "adduct": ["[M+H]+"],
            "precursor_mz": [ExactMolWt(Chem.MolFromSmiles(product)) + PROTON],
            "ms2_mzs": [[43.0, 63.0]],
            "ms2_normalized_intensities": [[1.0, 0.1]],
        }
    )
    proposals, old, count = policy.propose(frame, np.array([0.5]))
    assert count >= 2 and old == proposals
    assert product in [Chem.MolToSmiles(Chem.MolFromSmiles(v)) for v in proposals]


def test_endpoint_proof_handles_seen_and_unseen_roots_after_projection():
    from rdkit.Chem.Descriptors import ExactMolWt

    from scripts.discovery.cross_source_grammar import Unit, catalog
    from scripts.discovery.cross_source_mixed_judge import Witness, projection
    from scripts.discovery.far_proposer_grammar import cuts

    heard, _ = index([graph("NCCO"), graph("CC(=O)O")])
    measured, flags, _ = expand(heard)
    cases = np.array([[True, False], [True, True], [False, False]])
    roles, where = projection(measured, flags, cases)
    specs = [Unit("acid", "chain", "O=C(O)C", 0.1), Unit("base", "amine", "NC", 0.1)]
    tables = catalog(specs, {v.parent: graph(v.parent) for v in specs})
    judge = Witness(measured, list(tables.values()))
    target = "CC(=O)NCCO"
    centre = np.array([ExactMolWt(Chem.MolFromSmiles(target))])
    bridges = list(cuts(graph(target), judge=True))
    trace, both = [judge.check(roles[where[i]], bridges, centre) for i in (0, 1)]
    assert trace[0].all() and trace[1]
    assert both[0][:4].all() and not both[1]
    assert not judge.check(roles[where[2]], bridges, centre)[1]
