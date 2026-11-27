from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.c3_rerank.native import native_queries, panel_inputs, physical_pairs


def test_label_free_native_inputs_keep_the_issued_roster():
    pool = pl.DataFrame({
        "panel": ["w1", "w1", "np500"], "qid": [11, 11, 11], "ik14": ["b", "a", "a"],
        "key": ["B" * 14, "A" * 14, "A" * 14], "smiles": ["CC", "CO", "CO"],
        "formula": ["C2H6", "CH4O", "CH4O"], "writer_rank": [2, 1, 1], "is_true": [True, False, True],
    })
    q = pl.DataFrame({"panel": ["w1", "np500", "w1"], "qid": [11, 11, 20], "spectra": [[2, 0], [4], []]})
    rows, qry = panel_inputs(pool, q, "w1")
    assert rows["ik14"].to_list() == ["a", "b"]
    assert "is_true" not in rows.columns
    assert qry["spectra"].to_list() == [[2, 0], []]
    with pytest.raises(ValueError, match="repeats"):
        panel_inputs(pool.with_columns(pl.lit("A" * 14).alias("key")), q, "w1")


def test_native_acquisitions_and_pairs_address_physical_spectra():
    class Specs:
        adduct_id = np.array([0, -1, 0, 1])
        adducts = SimpleNamespace(charge=np.array([1, 2]))
        high_res = np.array([True, True, True, True])

        def __len__(self):
            return len(self.adduct_id)

    q = pl.DataFrame({"qid": [10, 20, 30], "spectra": [[2, 0, 3], [0, 1], []]})
    native, coverage = native_queries(q, Specs(), high_res_only=True)
    assert native["spectra"].to_list() == [[2, 0], [0], []]
    assert coverage["unsupported_spectra"].to_list() == [[3], [1], []]

    t = pl.DataFrame({"qid": [10, 10, 20, 30], "row": [0, 1, 0, 4], "ok": [True, False, True, False]})
    assert physical_pairs(t, native).tolist() == [0, 2]
    with pytest.raises(ValueError, match="physical row"):
        native_queries(q.with_columns(pl.lit([1, 1]).alias("spectra")), Specs(), high_res_only=True)
