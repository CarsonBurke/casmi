import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag.selection import inherited_veto, native_graph_inputs, partition_roster, reserve_decisions


def test_partition_keeps_transitive_formula_and_copy_components_together():
    rows = pl.DataFrame({
        "mol_id": [1, 2, 3, 4, 5, 6],
        "metric_key": ["A", "B", "C", "D", "E", "F"],
        "formula": ["X", "X", "Y", "Z", "Z", "W"],
        "spectra": [[8], [7, 4], [5, 9], [1], [2, 6], [3]],
    })
    copies = np.arange(10)
    copies[5] = 4
    frozen = partition_roster(rows, copies)
    assert frozen["lane"][:3].n_unique() == 1
    assert frozen["lane"][3:5].n_unique() == 1
    assert frozen["lane"].n_unique() == 2
    assert partition_roster(rows.reverse(), copies).equals(frozen)


def test_inherited_veto_uses_selection_truth_keys_across_groups():
    bags = pl.DataFrame({"bag_id": [1, 2, 3], "group": [21, 22, 23], "truth_key": ["A", "B", "C"]})
    candidates = pl.DataFrame({"bag_id": [1, 1, 2, 2, 3, 3], "row": [5, 6, 4, 7, 6, 9],
                               "key": ["A", "B", "A", "B", "B", "C"]})
    n, keys, crossed = inherited_veto(bags, candidates, np.array([22]))
    assert n == 1
    assert keys["metric_key"].to_list() == ["B"]
    assert crossed.rows() == [(1, 6, "B"), (3, 6, "B")]

def test_quarantine_prior_variants_and_copy_components_without_widening_fit():
    reserve = pl.DataFrame({"mol_id": [2, 2, 3, 4, 5], "spec_row": [1, 2, 3, 4, 5]})
    keys = pl.DataFrame({"mol_id": [2, 3, 4, 5], "metric_key": ["A", "B", "C", "D"],
                         "key": ["A-old", "B-old", "C-old", "D-old"]})
    tab = reserve_decisions(reserve, keys, np.arange(1, 6), np.array([6]),
                            pl.Series(["A-old"]), np.array([0, 1, 2, 2, 4, 5, 4]))
    assert tab["synthetic_only_key"].to_list() == [True, True, False, False, False]
    assert tab["synthetic_only_copy"].to_list() == [False, False, True, False, False]
    assert tab["fit_copy"].to_list() == [False, False, False, True, False]
    assert tab.filter("kept_for_lane")["spec_row"].to_list() == [5]


def test_graph_reuse_binds_the_extended_pack_and_its_verified_base(tmp_path):
    base = tmp_path / "e2s/kmine2/packed"
    ext = tmp_path / "switch-pack/packed"
    base.mkdir(parents=True)
    ext.mkdir(parents=True)
    base_meta = {"molecules": 8, "rows_id": "same-prefix"}
    ext_meta = {"molecules": 9, "rows_id": "same-prefix"}
    receipt.write(base / "packed.json", base_meta)
    receipt.write(ext / "packed.json", ext_meta)
    pool, spellings, edits = base.parent / "pool.parquet", base.parent / "smiles.parquet", ext.parent / "edits.parquet"
    for path in (pool, spellings, edits):
        path.write_text(path.name)
    stamp = receipt.file_digest
    extension = ext.parent / "manifest.json"
    stores = {"packed": str(ext), "packed_meta": ext_meta}
    receipt.write(extension, {
        "stores": stores | {"parent_packed": str(base), "parent_packed_meta": base_meta},
        "outputs": {"packed/packed.json": stamp(ext / "packed.json"), "edits.parquet": stamp(edits)},
    })
    slab = {"stores": stores, "inputs": {
        "packed_graph": stamp(ext / "packed.json"), "edit_extension": stamp(extension),
        "kmine_pool": stamp(pool), "packed_base_spellings": stamp(spellings),
    }}
    assert native_graph_inputs(tmp_path, slab) == (ext / "packed.json", [pool, spellings, edits])
    receipt.write(base / "packed.json", base_meta | {"molecules": 7})
    with pytest.raises(ValueError, match="base row space"):
        native_graph_inputs(tmp_path, slab)
