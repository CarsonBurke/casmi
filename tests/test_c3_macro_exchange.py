import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.absent.evolve import Parent, _build_wire, _certificate, _encode_formula, _members, _unpack
from casmi.absent.macro_exchange import load_bank, propose_exchanges
from casmi.chem import ELEMENT_INDEX, metric_key
from casmi.generate.delta import counts, graph_counts
from casmi.generate.switch import Graph, from_smiles


def _motif(smiles, formula):
    record = _unpack(_build_wire(smiles))
    code = _encode_formula(counts(formula))
    cut = next(c for c in record.cuts if c.formula == code and record.graph.element[c.outside] == ELEMENT_INDEX["O"])
    atoms = _members(cut.mask)
    root = atoms.index(cut.root)
    graph = Graph(record.graph.element[atoms], record.graph.hs[atoms], record.graph.bonds[np.ix_(atoms, atoms)])
    return {"formula": str(code), "host": ELEMENT_INDEX["O"], "root": root, "element": graph.element.tobytes(),
            "hydrogens": graph.hs.tobytes(), "bonds": graph.bonds.tobytes(), "support": 2,
            "certificate": _certificate(graph, root)}


def _bank(path, *rows):
    table = path / "motifs.parquet"
    pl.DataFrame(rows).write_parquet(table)
    receipt.write(path / "bank.json", {
        "config": {"format": "c3-rooted-motif-bank-v1", "max_atoms": 16, "motifs_per_group": 16, "owners": 3},
        "outputs": {table.name: receipt.file_digest(table)},
    })
    return load_bank(path)


def _parent(smiles, rank=1):
    return Parent(smiles, metric_key(smiles), 1. / rank, _build_wire(smiles))


def test_formula_exact_typed_exchange_reuses_open_port_hydrogens(tmp_path):
    bank = _bank(tmp_path, _motif("COCCC", "C3H7"))
    parent = _parent("CCOc1ccccc1")
    results = propose_exchanges([parent], "C9H12O", [], bank, limit=25)
    assert len(results) == 1
    expected = results[0]
    assert expected.smiles == "CCCOc1ccccc1"
    assert graph_counts(from_smiles(expected.smiles)) == counts("C9H12O")
    assert expected.parents == (parent.key,)
    assert expected.kind == "macro_exchange"


def test_same_formula_motif_swap_skips_the_original_and_seen_drawings(tmp_path):
    bank = _bank(tmp_path, _motif("COCCC", "C3H7"), _motif("COC(C)C", "C3H7"))
    parent = _parent("CCCOc1ccccc1")
    swapped = "CC(C)Oc1ccccc1"
    assert [p.smiles for p in propose_exchanges([parent], "C9H12O", [], bank, limit=1)] == [swapped]
    assert propose_exchanges([parent], "C9H12O", [], bank, limit=25, seen=[swapped]) == []


def test_host_and_retained_core_constraints(tmp_path):
    row = _motif("COCCC", "C3H7")
    wrong_host = _bank(tmp_path, row | {"host": ELEMENT_INDEX["C"]})
    assert propose_exchanges([_parent("CCOc1ccccc1")], "C9H12O", [], wrong_host, limit=25) == []
    bank = _bank(tmp_path, row)
    assert propose_exchanges([_parent("COCC")], "C4H10O", [], bank, limit=25) == []
    with pytest.raises(ValueError, match="25 nominations"):
        propose_exchanges([], "C9H12O", [], bank, limit=26)


def test_bank_receipt_binds_exact_arrays(tmp_path):
    row = _motif("COCCC", "C3H7")
    _bank(tmp_path, row)
    pl.DataFrame([row | {"support": 1}]).write_parquet(tmp_path / "motifs.parquet")
    with pytest.raises(ValueError, match="receipt"):
        load_bank(tmp_path)
    with pytest.raises(ValueError, match="packed formula"):
        _bank(tmp_path, row | {"formula": str(_encode_formula(counts("C3H6")))})
    with pytest.raises(ValueError, match="duplicate"):
        _bank(tmp_path, row, row)
