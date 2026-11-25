import numpy as np
import pytest

from casmi.absent import macro_edits
from casmi.absent.evolve import Parent, _build_wire
from casmi.absent.macro_edits import propose_macros
from casmi.chem import metric_key
from casmi.generate.delta import counts, graph_counts
from casmi.generate.switch import from_smiles


def _parents(*drawings):
    return [Parent(s, metric_key(s), 1. / rank, _build_wire(s)) for rank, s in enumerate(drawings, 1)]


def _exact(issued, formula):
    assert issued
    assert all(graph_counts(from_smiles(proposal.smiles)) == counts(formula) for proposal in issued)
    assert len({proposal.smiles for proposal in issued}) == len(issued)


def test_intact_founder_accepts_an_exact_complementary_bridge_side():
    parents = _parents("CCO", "COCC")
    peaks = [("[M+H]+", np.array([[47., .25], [29., .75]]))]
    issued = propose_macros(parents, "C4H10O", peaks, limit=10)
    _exact(issued, "C4H10O")
    match = next(item for item in issued if item.smiles == "CCOCC")
    assert match.kind == "macro_attach"
    assert match.parents == tuple(parent.key for parent in parents)


def test_single_founder_can_drop_an_arbitrary_bridge_side():
    parents = _parents("CCCCOCC")
    issued = propose_macros(parents, "C2H6O", [], limit=5)
    _exact(issued, "C2H6O")
    assert issued[0].smiles == "CCO"
    assert issued[0].kind == "macro_drop"
    assert issued[0].parents == (parents[0].key,)
    assert propose_macros(parents, "C2H6O", [], limit=5, seen=("CCO",)) == []


def test_peripheral_relocation_keeps_formula_and_connected_graph():
    parents = _parents("CCCOCC")
    issued = propose_macros(parents, "C5H12O", [], limit=12)
    _exact(issued, "C5H12O")
    assert any(item.smiles == "CCCCCO" and item.kind == "macro_move" for item in issued)
    assert all(item.parents == (parents[0].key,) and "." not in item.smiles for item in issued)


def test_empty_and_bounded_proposals():
    parents = _parents("CCCOCC")
    with pytest.raises(ValueError, match="25 nominations"):
        propose_macros(parents, "C5H12O", [], limit=26)
    assert len(propose_macros(parents, "C5H12O", [], limit=1)) == 1
    for formula in ("", "C300H20", "C5H12Si"):
        assert propose_macros(parents, formula, [], limit=3) == []
    assert propose_macros(parents, "C5H12O", [], limit=0) == []


def test_attachment_requires_distinct_guarded_owner_keys():
    first, second = _parents("CCO", "COCC")
    aliased = Parent(second.smiles, first.key, second.prior, second.wire)
    assert propose_macros([first, aliased], "C4H10O", [], limit=10) == []


def test_duplicate_products_cannot_extend_the_work_budget(monkeypatch):
    parents = _parents("CCCOCC", "CC(C)CCO", "CCCCCO")
    product = macro_edits._product
    attempts = 0

    def count(*args):
        nonlocal attempts
        attempts += 1
        return product(*args)

    monkeypatch.setattr(macro_edits, "_product", count)
    monkeypatch.setattr(macro_edits, "to_smiles", lambda _: parents[0].smiles)
    assert propose_macros(parents, "C5H12O", [], limit=1) == []
    assert 0 < attempts <= 8
