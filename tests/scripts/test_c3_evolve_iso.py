import polars as pl
import pytest

from casmi.isoformer.eval import _select_fixed_context
from scripts.editsearch.c3_evolve_iso import _slate


def test_fixed_anchor_membership_preserves_order_with_new_tails():
    rows = pl.DataFrame({"qid": [1] * 10, "ik14": list("zyxwvutsrq"), "row": range(10), "ok": [True] * 10})
    rows = rows.with_row_index("orig_idx")
    anchors = pl.DataFrame({"qid": [1] * 3, "ik14": ["x", "y", "z"], "score": [8.0, 9.0, 10.0]})
    baseline = _select_fixed_context(rows.head(5), anchors, ctx_k=2, cands=4)
    extended = _select_fixed_context(rows, anchors, ctx_k=2, cands=4)
    for selection in (baseline, extended):
        chunks = selection.partition_by("unit_q", maintain_order=True)
        assert len(chunks) > 1
        assert all(chunk.filter("ctx_anchor")["orig_idx"].to_list() == [0, 1] for chunk in chunks)
        assert sorted(selection.filter("is_primary")["orig_idx"].to_list()) == list(
            range(5 if selection is baseline else len(rows))
        )
    # Non-finite baseline nominations and unavailable anchors cannot be replaced with offspring in K/V context.
    anchors = anchors.with_columns(score=pl.when(pl.col("ik14") == "y").then(float("nan")).otherwise(pl.col("score")))
    rows = rows.with_columns(ok=pl.col("ik14") != "z")
    selected = _select_fixed_context(rows, anchors, ctx_k=2, cands=4)
    assert selected.filter("ctx_anchor")["orig_idx"].unique().to_list() == [2]


@pytest.fixture
def slate():
    candidates = pl.DataFrame({"panel": ["np500"] * 2, "qid": [7, 7], "ik14": ["base", "offspring"],
                               "smiles": ["CCO", "COC"]})
    anchors = pl.DataFrame({"panel": ["np500"] * 2, "qid": [7, 8], "ik14": ["base", "other"], "score": [1.0, 2.0]})
    return candidates, anchors, pl.DataFrame({"qid": [7, 8]})


def test_slate_uses_subset_of_bound_queries_without_changing_anchor_membership(slate):
    rows, anchors = _slate(*slate)
    assert rows["ik14"].to_list() == ["base", "offspring"]
    assert rows["smiles"].to_list() == ["CCO", "COC"]
    assert anchors["ik14"].to_list() == ["base"]


def test_slate_refuses_other_panels_missing_anchors_and_duplicate_ids(slate):
    candidates, anchors, queries = slate
    wrong_panel = candidates.with_columns(panel=pl.lit("clean_z"))
    with pytest.raises(ValueError, match="exclusively np500"):
        _slate(wrong_panel, anchors, queries)
    with pytest.raises(ValueError, match="include the frozen baseline"):
        _slate(candidates.tail(1), anchors, queries)
    with pytest.raises(ValueError, match="duplicate physical IDs"):
        _slate(pl.concat([candidates, candidates]), anchors, queries)
