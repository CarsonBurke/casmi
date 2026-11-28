import polars as pl
import pytest

from scripts.specworld.build_union_incumbent_plus import extend_shelf


def _inputs():
    old = pl.DataFrame({
        "qid": [1] * 6,
        "ik14": ["old", "twin", "cat-c3", "generated-c3", "no-route-c3", "old-cat"],
        "metric_key": ["paired", "paired", "c3", "c3", "c3", "old-only"],
        "formula": ["C2H4"] * 6,
        "generated": [False, False, True, False, False, False],
        "guided": [False, False, False, True, False, False],
        "in_pubchem": [False, False, True, False, False, True],
        "in_k128": [1., 0., 1., 0., 0., 1.],
        "e2e_rag": [2., 3., 4., 5., 6., 7.],
        "score": [2., 3., 4., 5., 6., 7.],
        "is_true": [False, False, True, True, True, False],
        "pc_sids": [1] * 6,
    })
    native = pl.DataFrame({
        "qid": [1] * 4,
        "metric_key": ["paired", "fresh", "old-only", "c3"],
        "isomer_row": [5, 6, 7, 8],
        "formula": ["C2H4"] * 4,
        "substructure_rank": [1, 2, 3, 4],
        "substructure_ll": [0.1, 0.2, 0.3, 0.4],
        "formula_rank": [1, 2, 3, 4],
        "formula_logp": [-1., -2., -3., -4.],
        "physics_v5": [100., 200., 300., 400.],
        "forward_v4_0": [5., 6., 7., 8.],
        "from_legacy_formula": [False, True, False, False],
    })
    witness = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["old", "twin", "generated-c3"],
                            "metric_key": ["paired", "paired", "c3"], "isomer_row": [5, 7, 8]})
    mask = pl.DataFrame({"qid": [1], "metric_key": ["c3"]})
    return old, native, witness, mask


def test_exact_drawing_projection_and_legal_generated_preservation():
    rows, counts = extend_shelf(*_inputs())
    assert rows["ik14"].to_list() == ["generated-c3", "old", "old-cat", "twin", "~isomer:6"]
    assert rows["key"].equals(rows["metric_key"])
    assert rows["physics_v5"].to_list() == [None, 100., None, None, 200.]
    assert rows["e2e_rag"].to_list() == [5., 2., 7., 3., None]
    assert rows["guided"].to_list() == [True, False, False, False, None]
    assert rows["from_v7"].to_list() == [False, True, True, True, True]
    assert rows["v7_drawing_witness"].to_list() == [False, True, False, False, True]
    assert rows.filter(~pl.col("from_incumbent"))["in_k128"].to_list() == [0.]
    assert rows["from_legacy_formula"].to_list() == [False, False, False, False, True]
    assert {"is_true", "score", "pc_sids"}.isdisjoint(rows.columns)
    assert counts["catalogue_masked_incumbent_rows"] == 2
    assert counts["retained_c3_generated_rows"] == 1
    assert counts["appended_rows"] == 1
    assert counts["coverage"]["appended"]["finite_or_true"]["e2e_rag"] == 0


def test_duplicate_native_key_rejected():
    old, native, literal, mask = _inputs()
    with pytest.raises(ValueError, match="native slate requires distinct"):
        extend_shelf(old, pl.concat([native, native]), literal, mask)
