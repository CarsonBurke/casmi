import numpy as np
import polars as pl
import pytest

from casmi.absent.evolve import _build_wire, _encode_formula
from casmi.chem import ELEMENT_INDEX
from casmi.generate.delta import counts
from scripts.editsearch.c3_macro_bank import SCHEMA, _harvest, _sample


def test_owner_selection_vetoes_before_stable_metric_dedup():
    keys = [letter * 14 for letter in "ABBCCD"]
    owners = pl.DataFrame({
        "mol_id": [10, 11, 12, 13, 14, 15], "metric_key": keys,
        "key": [key if pos != 4 else "Z" * 14 for pos, key in enumerate(keys)], "smiles": ["C"] * 6,
    })
    blocked = pl.Series(["A" * 14, "Z" * 14])
    result, available = _sample(owners.reverse(), blocked, 2)
    assert available == 3
    assert result["mol_id"].to_list() == [11, 15]
    with pytest.raises(ValueError, match="smaller"):
        _sample(owners, blocked, 4)


def test_rooted_support_counts_each_distinct_training_owner_once():
    owners = pl.DataFrame({"smiles": ["CC", "CCC"]})
    wires = {smiles: _build_wire(smiles) for smiles in owners["smiles"]}
    motifs, stats = _harvest(owners, wires)
    assert motifs.schema == SCHEMA
    assert stats["readable_owners"] == 2
    methyl = motifs.filter(formula=str(_encode_formula(counts("CH3"))), host=ELEMENT_INDEX["C"])
    assert len(methyl) == 1 and methyl["support"].item() == 2
    row = methyl.row(0, named=True)
    assert row["root"] == 0
    assert np.frombuffer(row["element"], dtype=np.uint8).tolist() == [ELEMENT_INDEX["C"]]
    assert np.frombuffer(row["hydrogens"], dtype=np.int8).tolist() == [3]
    assert np.frombuffer(row["bonds"], dtype=np.uint8).tolist() == [0]
