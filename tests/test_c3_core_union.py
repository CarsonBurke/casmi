from __future__ import annotations

import polars as pl

from scripts.c3_core_search.pool import union
from scripts.c3_core_search.report import rankings


def test_union_owns_overlap_with_original_and_preserves_null_slots():
    original = pl.DataFrame({
        "qid": [1, 1], "ik14": ["A", "B"], "smiles": ["writer", "unsupported"],
        "formula": ["CH4", "CH4"], "writer": [.4, None], "writer_rank": [1, 2],
    })
    extra = pl.DataFrame({
        "qid": [1, 1], "ik14": ["A", "C"], "smiles": ["equivalent", "new"],
        "formula": ["CH4", "CH4"], "writer": [.9, .5],
    })
    rows = union(original, extra)
    assert rows.select("key", "smiles", "writer", "original_rank", "core_rank").rows() == [
        ("C", "new", .5, None, 2), ("A", "writer", .4, 1, 1), ("B", "unsupported", None, 2, None),
    ]


def test_rrf_compacts_original_ordinals_when_reading_a_subset():
    rows = pl.DataFrame({"qid": [3, 3], "writer_rank": [2, 4], "writer": [.5, .5], "omni": [.1, .2]})
    read, _ = rankings(rows, False)
    assert read["writer_omni"].to_list() == [1. / 11. + 1. / 12.] * 2


def test_precursor_formulas_use_nearest_inside_ppm_window():
    import numpy as np

    from scripts.c3_core_search.formula import nearest

    masses = np.array([138.001, 139.005, 140.012])
    assert nearest(masses, 138.002) == 0
    assert nearest(masses, 140.0115) == 2
    assert nearest(masses, 139.0) is None
    assert nearest(masses, None) is None


def test_hop2_additions_reuse_the_existing_slot_budget():
    from scripts.c3_core_search.hop2 import fixed_slots

    old = pl.DataFrame({
        "qid": [1, 1, 1, 2], "key": ["a", "b", "c", "d"],
        "omni_ll": [2.0, 1.0, 8.0, 1.0], "writer": [7.0, 8.0, None, 9.0],
    })
    new = pl.DataFrame({"qid": [1, 2], "key": ["e", "f"], "omni_ll": [2.5, 0.0]})
    output = fixed_slots(old, new).sort("qid", "writer", descending=[False, True])
    assert output.rows() == [(1, "e", 8.0), (1, "a", 7.0), (2, "d", 9.0)]
