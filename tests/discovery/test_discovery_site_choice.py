"""One-end policies, graph identity, and correspondence with the pinned encoder's molecular inputs."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.structure.graph import drawn_graph
from scripts.discovery.frontier_attach import expand_graph
from scripts.discovery.frontier_repair import Start
from scripts.discovery.site_choice import _bits, expand, pool, score


@pytest.mark.parametrize(
    "smiles",
    ["CCC", "CN", "Cc1cc(O)cc(O)c1", "[O-][N+](=O)c1cnccc1", "CC(=O)Oc1ccccc1C(O)=O", "ClC1CC(CCO)CCC1"],
)
def test_exact_morgan_and_one_endpoint_actions(smiles):
    mol = Chem.MolFromSmiles(smiles)
    graph = drawn_graph(mol)
    atoms, ends, feats = graph
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    expected = fp.GetFingerprintAsNumPy(mol)
    bits = _bits(atoms, ends, feats, atoms[:, 2].astype(np.int64))
    np.testing.assert_array_equal(bits, np.flatnonzero(expected))
    products = expand(smiles, graph)
    reference = expand_graph(graph)
    visited = set(products.actions) - {products.parent}
    assert visited == {k for k, pref in reference.actions.items() if k != reference.original and pref[0]}


def test_site_choice_keeps_all_starts_and_can_rebuild_shortlist():
    names = ["CCCO", "CCOC"]
    graphs = {s: drawn_graph(Chem.MolFromSmiles(s)) for s in names}
    expansions = {s: expand(s, g) for s, g in graphs.items()}
    starts = [Start(s, i + 1, s) for i, s in enumerate(names)]
    menu = pool(starts, expansions, graphs)
    raw = np.arange(2 * len(menu.ids), dtype=float).reshape(-1, 2)
    slate = score(starts, menu, expansions, raw[:, 0], diagnostics=(raw, raw))
    assert len(slate.ids) and not set(slate.ids) & set(menu.parents.values())
    for key, action in slate.shortlist("direct", 5):
        graph = graphs[action.smiles]
        ends, hs = action.apply(graph)
        fp = _bits(graph[0], ends, graph[2], hs.astype(np.int64))
        np.testing.assert_array_equal(fp, menu.fingerprints[menu.ids[key]].indices)
    one = score(starts[:1], menu, expansions, raw[:, 0], diagnostics=(raw, raw))
    assert menu.parents[names[1]] in one.ids


def test_issuance_protects_original_parents_and_merges_aliases():
    from scripts.discovery.site_choice_issue import place

    base = [("W", str(i)) for i in range(16)]
    starts = [("P", str(i)) for i in range(15, 29)]
    proposals = [("Alias", "16"), ("E", "30"), ("E", "24"), ("E", "30")]
    issued = place(base, starts, proposals)
    assert len(issued) == 25 and issued[:16] == base
    assert issued[16:19] == starts[1:4]
    assert issued[19:21] == [("E", "30"), ("E", "24")]
    assert len(set(k for _, k in issued)) == 25


def test_resolved_site_product_replays_chemical_graph():
    from scripts.discovery.site_choice import edit_queue
    from scripts.discovery.site_choice_issue import resolve

    name = "CCCO"
    graph = drawn_graph(Chem.MolFromSmiles(name))
    expansion = expand(name, graph)
    starts = [Start("k", 1, name)]
    menu = pool(starts, {name: expansion}, {name: graph})
    all_products = edit_queue(starts, menu, {name: expansion}, np.zeros(2048))
    values = all_products.shortlist("complementary", 100)
    assert values and len(values) == len(all_products.ids)
    for key, action in values:
        smiles = resolve(action, graph)
        replay = drawn_graph(Chem.MolFromSmiles(smiles))
        assert expand_graph(replay, expand=False).original == key


def test_nomination_is_invariant_to_parent_order_and_has_no_label_input():
    from scripts.discovery.site_choice_issue import nominate

    names = ["CCCOC", "CCNCO"]
    graphs = {s: drawn_graph(Chem.MolFromSmiles(s)) for s in names}
    starts = [Start(s, 1, s) for s in names]
    logits = {"q": np.zeros(2048)}
    forward, _ = nominate({"q": starts}, graphs, logits)
    reverse, _ = nominate({"q": starts[::-1]}, graphs, logits)
    assert forward == reverse
    assert forward["q"]["bits"] == sorted(forward["q"]["bits"])


def test_keep_action_and_boundary_tie():
    from scripts.discovery.site_choice import Slate
    from scripts.discovery.site_choice_eval import coverage, promotion

    slate = Slate(np.arange(26), {"direct": np.ones(26)}, [], [])
    assert coverage(slate, 5, 5)["direct"][2] == 24 / 26
    assert coverage(slate, 5, 5)["direct"][-1] == 19 / 26
    assert promotion(slate, 5, True, 1, 0)["moves"] == 0
    assert promotion(slate, 5, False, 0, 0)["gained"] == 1 / 26
