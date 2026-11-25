from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import formula_vector, parse_formula
from scripts.iso_unified.switch_pack import KMINE, base_spellings, full_formula_matches, select_switch


def test_switch_fill_retries_guarded_duplicate_and_unusable_drawings():
    blocked = "B" * 14
    own = "A" * 14
    occupied = "C" * 14
    keys = {
        "parent": own,
        "blocked": blocked,
        "existing": occupied,
        "first": "D" * 14,
        "same_key": "D" * 14,
        "bad_graph": "E" * 14,
        "second": "F" * 14,
        "conflicting_source_key": "G" * 14,
        "alias": "H" * 14,
        "last": "I" * 14,
        "unneeded": "J" * 14,
    }
    products = pl.DataFrame({
        "switch_row": list(range(len(keys))),
        "smiles": list(keys),
        "bag_id": [3] * 7 + [4] * 4,
        "mol_id": [30] * 7 + [40] * 4,
        "source_key": [None] * 7 + ["K" * 14] + [None] * 3,
        "truth_key": [own] * 7 + ["Z" * 14] * 4,
        "base_row": [None] * 8 + [8, None, None],
    })
    seen = set()

    def key_for(smiles):
        seen.update(smiles)
        return pl.DataFrame({"smiles": smiles, "key": [keys[s] for s in smiles]})

    def geometry_for(valid):
        return valid.filter(pl.col("smiles") != "bad_graph")

    result, stats = select_switch(products, pl.DataFrame({"bag_id": [3], "key": [occupied]}), pl.Series([blocked]),
                                  key_for, geometry_for)
    assert result.sort("mol_id", "smiles").select("mol_id", "smiles").rows() == [
        (30, "first"), (30, "second"), (40, "alias"), (40, "last"),
    ]
    assert "unneeded" not in seen
    assert stats == {"examined": 10, "excluded_keys": 5, "unavailable_geometry": 1}


def test_exact_formula_requires_a_full_atom_fragment():
    f = formula_vector(parse_formula("C4H8"))
    g = formula_vector(parse_formula("C128H256"))
    raw = SimpleNamespace(atom_off=np.array([0, 4, 8, 12, 140, 144]), status=np.array([0, 0, 0, 1, 2]),
                          frag_off=np.array([0, 1, 2, 3, 4, 4]), formula_off=np.array([0, 1, 2, 3, 4, 4]),
                          frag_lo=np.array([15, 7, 15, 2**64 - 1], np.uint64),
                          frag_hi=np.array([0, 0, 0, 2**64 - 1], np.uint64),
                          frag_formula=np.zeros(4, np.int32), formulas=np.stack([f, f, f, g]), computed=False)
    store = type("Store", (), {"__len__": lambda _: len(raw.status)})()
    store.__dict__.update(raw.__dict__)
    assert full_formula_matches(store, np.arange(5), pl.Series(["C4H8", "C4H8", "C4H6", "C128H256", "C4H8"])).tolist() == [
        True, False, False, True, False,
    ]
    with pytest.raises(ValueError, match="out-of-range"):
        full_formula_matches(store, np.array([5]), pl.Series(["C4H8"]))


def test_base_spelling_lookup_removes_conflicting_physical_aliases(tmp_path):
    root = tmp_path / KMINE
    root.mkdir(parents=True)
    base, pool = root / "smiles.parquet", root / "pool.parquet"
    pl.DataFrame({"row": [0, 1], "smiles": ["CC", "CCC"]}).write_parquet(base)
    pl.DataFrame({"row": [0, 1, 2, 3], "smiles": ["CC", "CNC", "CNO", "CNO"]}).write_parquet(pool)
    binding = {"packed_base_spellings": receipt.file_digest(base), "kmine_pool": receipt.file_digest(pool)}
    found = base_spellings(tmp_path, binding, pl.Series("smiles", ["CC", "CCC", "CNO", "CO"]))
    assert found.sort("base_row").select("base_row", "smiles").rows() == [(0, "CC"), (2, "CNO")]
    pool.write_bytes(b"changed")
    with pytest.raises(ValueError, match="signed population"):
        base_spellings(tmp_path, binding, pl.Series("smiles", ["CC"]))
