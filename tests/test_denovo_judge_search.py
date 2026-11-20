import json

import polars as pl
import pytest

from scripts.denovo.judge_search import CANDIDATE, frontier, make_drawings, next_parents, request, shortlist


def test_compare_judges_in_fixed_anchor_units():
    rows = pl.DataFrame({"qid": [1] * 5, "drawing": ["a", "b", "x", "y", "z"],
                         "anchor": [True, True, False, False, False]})
    members = [
        rows.select("qid", "drawing").with_columns(member=pl.lit(m), score=pl.Series(s))
        for m, s in [("a", [20, 40, 50, 30, 60]), ("b", [2, 4, 1, 3, 8])]
    ]
    scores = pl.concat(members)
    ranked = frontier(rows, scores)
    assert ranked["drawing"].to_list() == ["z", "y", "x"]
    assert ranked["robust"].to_list() == [1., .5, .25]
    with pytest.raises(ValueError, match="exactly"):
        frontier(rows, scores.slice(1))
    with pytest.raises(ValueError, match="Duplicate"):
        frontier(rows, pl.concat([scores, scores.head(1)]))


def test_shortlist_keeps_first_drawing_of_novel_keys_and_control_uses_prior():
    rows = pl.DataFrame(
        [(1, "C", key, "C", drawing, "seed", "parent", 1, 1., i)
         for i, (key, drawing) in enumerate([("old", "x"), ("first", "y"), ("first", "alias"),
                                              ("second", "z"), ("third", "w")])],
        schema=CANDIDATE, orient="row",
    )
    blocked = pl.DataFrame({"qid": pl.Series([1], dtype=pl.UInt32), "metric_key": ["old"]})
    hits = shortlist(rows.reverse(), blocked)
    assert hits["drawing"].to_list() == ["y", "z", "w"]
    assert shortlist(rows.reverse(), blocked, width=1)["drawing"].to_list() == ["y"]
    assert next_parents(hits)["drawing"].to_list() == ["y", "z"]
    assert next_parents(hits, hits.select("qid", "drawing").reverse())["drawing"].to_list() == ["w", "z"]


def test_drawings_use_the_generator_attachment_operation():
    operation = json.dumps(["[*]C", "[*]O"])
    assert make_drawings([operation]) == [("CO",)]


def test_request_keeps_the_issued_graph_sid_only_for_the_exact_stock_drawing():
    anchors = pl.DataFrame({"qid": [1], "formula": ["C"], "metric_key": ["old"], "smiles": ["C"],
                            "drawing": ["a"], "issued_sid": [133]}).with_columns(pl.col("qid").cast(pl.UInt32))
    novel = pl.DataFrame(
        [(1, "C", "new", "[C]", "b", "old", "a", 1, 1., 0)], schema=CANDIDATE, orient="row",
    )
    assert request(anchors, novel).select("drawing", "issued_sid", "anchor").rows() == [
        ("a", 133, True), ("b", None, False),
    ]


def test_signed_held_out_checkpoint_and_frozen_artifacts_are_checked(tmp_path):
    from casmi.cache import write_part
    from scripts.denovo.judge_search import file_hash, read_scores

    request_path = tmp_path / "judge_wave1.parquet"
    qids = pl.DataFrame({"qid": [7]})
    write_part(qids, request_path)
    scores = qids.with_columns(drawing=pl.lit("abc"), member=pl.lit("independent"), score=pl.lit(1.))
    scores_file = tmp_path / "scores.parquet"
    write_part(scores, scores_file)
    checkpoint = tmp_path / "example.pt"
    checkpoint.write_bytes(b"checkpoint contents")
    exposure = qids.with_columns(member=pl.lit("independent"), checkpoint=pl.lit(file_hash(checkpoint)),
                                 out_of_fit=pl.lit(True))
    write_part(exposure, tmp_path / "folds.parquet")
    write_part(qids, tmp_path / "queries.parquet")
    write_part(qids, tmp_path / "wave1.parquet")
    (tmp_path / "prepare.json").write_text(json.dumps({
        "inputs": {p.name: file_hash(p) for p in (request_path, tmp_path / "wave1.parquet")},
    }))
    provenance = tmp_path / "judge.json"
    provenance.write_text(json.dumps({
        "request_sha256": file_hash(request_path), "scores_sha256": file_hash(scores_file),
        "queries_sha256": file_hash(tmp_path / "queries.parquet"), "writer_independent": True,
        "checkpoints": {"independent": {file_hash(checkpoint): checkpoint.name}},
        "exposure": {"file": "folds.parquet", "sha256": file_hash(tmp_path / "folds.parquet")},
    }))
    _, read = read_scores(tmp_path, "prepare", request_path.name, scores_file, provenance)
    assert read.equals(scores)
    write_part(qids.with_columns(qid=pl.lit(8)), tmp_path / "wave1.parquet")
    with pytest.raises(ValueError, match="Changed frozen search artifact wave1"):
        read_scores(tmp_path, "prepare", request_path.name, scores_file, provenance)


def test_miss_curve_preserves_overlap_and_uses_full_native_weights():
    from scripts.denovo.edit_miss_benchmark import curve

    rows = pl.DataFrame({
        "headline": [True, True, True, False],
        "pool": ["pub", "pub", "e180", "np"],
        "formula_matches": [True, True, True, False],
        "edit_rank": [1, 17, 4, None],
        "writer_rank": [1, None, None, 1],
        "judge_weight": [.01, .04, 0., .02],
    })
    result = curve(rows)
    far = result.filter((pl.col("cohort") == "far96") & (pl.col("pool") == "all"))
    at16, at32 = far.head(2).iter_rows(named=True)
    assert (at16["edit"], at16["writer"], at16["both"], at16["edit_new"]) == (2, 1, 1, 1)
    assert at16["edit_new_mass"] == 0.
    assert at32["union"] == 3
    assert at32["edit_new_mass"] == pytest.approx(.04)
    assert at32["union_mass"] == pytest.approx(.05)


def test_wave1_reach_applies_drawing_budget_before_exact_key_cap():
    from scripts.denovo.wave1_reach import measure

    rows = pl.DataFrame({"qid": [1, 1], "metric_key": ["rival", "truth"], "proposal_order": [0, 24]})
    targets = pl.DataFrame({"qid": [1, 2], "metric_key": ["truth", "unreached"]})
    pilot = measure(rows, targets, drawing_cap=24, key_cap=16)
    wide = measure(rows, targets, drawing_cap=128, key_cap=16)
    assert (pilot["hits"], pilot["mean_pool"]) == (0, .5)
    assert (wide["hits"], wide["mean_pool"]) == (1, 1.)
