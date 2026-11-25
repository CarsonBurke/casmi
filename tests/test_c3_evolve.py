from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_evolve import (
    KEY,
    _diverse,
    _heads,
    _pointwise_score,
    _sealed_directory,
    _shard_queries,
    build_slates,
    merge_round,
)
from scripts.editsearch.c3_evolve_read import _support


def test_np500_and_clean_z_use_their_eligible_heads():
    rows = pl.DataFrame({
        "panel": ["clean_z", "clean_z", "np500", "np500"],
        "qid": [1, 1, 1, 1], "ik14": ["base", "child", "base", "child"], "anchor": [True, False, True, False],
    })
    judge = rows.select(KEY).with_columns(joint_mean=pl.Series([0.0, 1.0, 0.0, -5.0]),
                                          iso=pl.Series([None, None, 0.0, 2.0]))
    auxiliary = rows.select(KEY).with_columns(writer_pmi=pl.lit(0.0), fwd_ll=pl.lit(0.0))
    score = _heads(rows, [judge, auxiliary])
    assert score["score"].to_list() == [0.0, 1.0, 0.0, 2.0]


def test_query_without_anchor_uses_the_frozen_panel_gauge():
    table = pl.DataFrame({"panel": ["clean_z"] * 4, "qid": [1, 1, 2, 2],
                          "ik14": ["a", "b", "c", "d"], "anchor": [True, True, False, False]})
    judge = table.select(KEY).with_columns(joint_mean=pl.Series([0.0, 2.0, 3.0, 100.0]),
                                           iso=pl.lit(None, pl.Float64), writer_pmi=pl.lit(0.0), fwd_ll=pl.lit(0.0))
    score = _heads(table, [judge])
    removed = _heads(table.head(3), [judge])
    assert score.filter(ik14="c")["score"].item() == removed.filter(ik14="c")["score"].item() == 2.0


def test_support_counts_missing_queries_and_shared_membership():
    common = {"panel": "clean_z", "qid": 1, "smiles": "CCO", "formula": "C2H6O"}
    reference = pl.DataFrame([{**common, "ik14": "m", "source": "edit", "depth": 1,
                              "anchor": False, "direct": False, "incumbent": True}])
    evolved = pl.DataFrame([{**common, "ik14": "m", "source": "evolve", "depth": 2}])
    rows = build_slates(reference, evolved).with_columns(is_true=pl.lit(True))
    assert rows.height == 1
    assert rows["incumbent"].item() and rows["evolve_depth"].item() == 2
    truth_roster = pl.DataFrame({"panel": ["clean_z", "clean_z"], "qid": [1, 2], "pool": ["z_np", "z_np"]})
    witnesses = pl.DataFrame({"panel": ["clean_z", "clean_z"], "qid": [1, 2], "distance": [1, 1]})
    support, summary = _support(rows, truth_roster, [witnesses])
    assert support["n_nominated"].to_list() == [1, 0]
    assert support["evolved"].to_list() == [True, False]
    assert summary[0]["n"] == 2
    assert summary[0]["witness_nominated"] == 1


def test_shard_keeps_each_query_intact_and_balances_scans():
    rows = pl.DataFrame({"qid": [1, 1, 2, 2, 3, 4]})
    scans = pl.DataFrame({"qid": [1, 2, 3, 4], "spectra": [[3, 4, 5], [6, 7], [8], [9]]})
    assert _shard_queries(rows, scans, 2) == [[1], [2, 3, 4]]


def test_select_diverse_elite_within_quality_order():
    bits = np.asarray([[7], [7], [7], [8], [16]], dtype=np.uint64)
    assert _diverse(bits, 3) == [0, 1, 3]


def test_publish_stage_only_after_its_receipt_is_written(tmp_path):
    dest = tmp_path / "stage"
    with pytest.raises(ValueError, match="interrupted"), _sealed_directory(dest) as path:
        (path / "rows").touch()
        raise ValueError("interrupted before seal")
    assert not dest.exists()
    with _sealed_directory(dest) as path:
        (path / "rows").touch()
        (path / "manifest").touch()
    assert sorted(p.name for p in dest.iterdir()) == ["manifest", "rows"]


def test_merge_round_checks_the_shared_binding_and_each_panel(tmp_path):
    common = tmp_path / "round1.parquet"
    common.touch()
    parts = [tmp_path / f"{panel}.parquet" for panel in ("clean_z", "np500")]

    def write_part(part, panel):
        pl.DataFrame({"panel": [panel], "qid": [1], "ik14": ["same"]}).write_parquet(part)
        config = {"panel": part.stem, "depth": 2, "nomination_cap": 1, "seed_cap": 24,
                  "elites": 12, "three_parent": True, "rows": 1, "output": receipt.file_digest(part)}
        receipt.write(part.with_suffix(".json"), receipt.receipt({"files": [common, part]}, config))

    for part in parts:
        write_part(part, part.stem)
    args = SimpleNamespace(parts=parts, out=tmp_path / "round2.parquet")
    merge_round(args)
    assert pl.read_parquet(args.out)["panel"].to_list() == ["clean_z", "np500"]

    write_part(parts[1], "clean_z")
    with pytest.raises(ValueError, match="violates its sealed panel"):
        merge_round(args)


def test_pointwise_score_requires_the_prepared_rows_of_a_bound_round(tmp_path):
    queries = tmp_path / "queries.parquet"
    reference = tmp_path / "reference.json"
    round_ = tmp_path / "round1.parquet"
    ckpt = tmp_path / "weights.pt"
    stage = tmp_path / "stage1"
    (stage / "verifier").mkdir(parents=True)
    candidates = stage / "new.parquet"
    for path in (queries, reference, round_, ckpt, candidates):
        path.write_text(path.name)
    prep = stage / "verifier/prepare.json"
    receipt.write(stage / "inputs.json", receipt.receipt({"round": round_, "reference": reference},
                  {"outputs": {candidates.name: receipt.file_digest(candidates)}}))
    receipt.write(prep, receipt.receipt({"rounds": [candidates]}, {}))
    scores = stage / "writer.parquet"
    receipt.write(scores.with_suffix(".json"), receipt.receipt(
        {"queries": queries, "preparation": prep, "checkpoint": ckpt}, {}))
    args = (scores, tmp_path, receipt.file_digest(ckpt)["sha256"], "writer_pmi", [receipt.file_digest(round_)],
            receipt.file_digest(reference))
    _pointwise_score(*args)
    candidates.write_text("changed")
    with pytest.raises(ValueError, match="sealed candidate stage"):
        _pointwise_score(*args)
