from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_w1_inject import inject, summary, support
from scripts.editsearch.c3_w1_inject_score import GATED_V2, _exact_scores, admit, project_rows


def draw(*parts):
    return pl.DataFrame(parts, schema={"bag_id": pl.UInt32, "qid": pl.UInt32, "ik14": pl.String,
                                       "key": pl.String, "row": pl.Int64, "rank": pl.UInt32}, orient="row")


def test_injection_freezes_incumbent_drawing_on_metric_key_and_only_evicts_tail():
    original = draw((0, 7, "old", "key1", 1, 0), (0, 7, "keep", "key2", 2, 1),
                    (0, 7, "tail", "key3", 3, 2), (1, 9, "short", "key4", 4, 0),
                    (2, 11, "same", "key5", 5, 0))
    beam = draw((0, 7, "alias", "key1", 6, 1), (0, 7, "new", "key6", 7, 2),
                (1, 9, "spare", "key7", 8, 1))
    mixed, added, dropped = inject(original, beam, width=3)
    assert mixed.select("ik14", "rank").rows() == [
        ("old", 0), ("keep", 1), ("new", 2), ("short", 0), ("spare", 1), ("same", 0)]
    assert added["ik14"].to_list() == ["new", "spare"]
    assert dropped["ik14"].to_list() == ["tail"]
    assert mixed.filter(bag_id=2).equals(original.filter(bag_id=2))


def test_support_bounds_count_changed_reachable_bags_and_full_denominator():
    base = draw((0, 7, "a", "hit", 1, 0), (1, 9, "b", "miss", 2, 0), (2, 10, "e", "same", 5, 0))
    beam = draw((0, 7, "c", "rival", 3, 1), (1, 9, "d", "truth", 4, 1))
    mixed, extra, _ = inject(base, beam, width=1)
    bags = pl.DataFrame({"bag_id": [0, 1, 2, 3], "truth_key": ["hit", "truth", "same", "unreadable"],
                         "in_470": [True, True, False, False]}).cast({"bag_id": pl.UInt32})
    report = summary(support(bags, base, mixed, extra))
    assert report["w1"]["queries"] == 4
    assert report["w1"]["support_oracle_delta"] == 0.0
    assert report["w1"]["paired_rr_delta_bounds"] == [-.25, .25]
    assert report["w1_470"]["gained"] == report["w1_470"]["dropped"] == 1


def test_graph_projection_reuses_only_byte_equal_groups(monkeypatch):
    from scripts.iso_unified import pack_w1

    monkeypatch.setattr(pack_w1, "same_record", lambda a, i, b, j: (i, j) == (2, 7))
    base = draw((0, 7, "same", "key", 2, 0), (0, 7, "different", "key2", 3, 1)).with_columns(
        formula=pl.lit("C2H6"))
    extra = draw((1, 8, "same", "key", 7, 1), (1, 8, "different", "key2", 9, 2),
                 (2, 9, "same", "key", 7, 1)).with_columns(formula=pl.lit("C2H6"))
    projection, new = project_rows(range(100), SimpleNamespace(), base, extra)
    assert projection.sort("row").rows() == [(7, 2), (9, 100)]
    np.testing.assert_array_equal(new, [9])


def test_np500_admission_requires_corrected_gate_and_exact_weights(tmp_path, monkeypatch):
    from casmi.isoformer import checkpoints

    ckpt, approval, report = (tmp_path / name for name in ("renamed", "approval.json", "report.json"))
    actual = {"sha256": GATED_V2, "bytes": 52}
    monkeypatch.setattr(checkpoints, "checkpoint_digest", lambda path: actual)
    proof = {"job": 25812, "checkpoint": actual, "perm_mrr25": .109847,
             **dict.fromkeys(("proposal", "geometry", "perm_scores", "held", "backbone"), {"sha256": "verified"})}
    gate = {"overall": {"n": 500}, "perm_control": {"gate_passed": False, "gate_max_mrr": .11, "perm_mrr25": .1517}}
    receipt.write(report, gate)
    receipt.write(approval, proof | {"gate": receipt.file_digest(report)})
    with pytest.raises(ValueError, match="permutation admission"):
        admit(ckpt, approval, report)
    gate["perm_control"].update(gate_passed=True, perm_mrr25=.1098)
    receipt.write(report, gate)
    signed = proof | {"gate": receipt.file_digest(report)}
    receipt.write(approval, signed | {"job": 25753})
    with pytest.raises(ValueError, match="permutation admission"):
        admit(ckpt, approval, report)
    receipt.write(approval, signed)
    assert admit(ckpt, approval, report) == actual
    actual = {"sha256": "changed", "bytes": 52}
    with pytest.raises(ValueError, match="permutation admission"):
        admit(ckpt, approval, report)


def test_scores_bind_all_rows_and_only_readable_query_bags():
    rows = draw((0, 7, "a", "a", 1, 0), (1, 9, "b", "b", 2, 0))
    bags = pl.DataFrame({"bag_id": [0, 1], "spectra": [[301], []]}).cast({"bag_id": pl.UInt32})
    score = rows.select("bag_id", "qid", "ik14").with_columns(score=pl.Series([0., None]))
    assert _exact_scores(rows, score.reverse(), bags).sort("bag_id").equals(score)
    with pytest.raises(ValueError, match="cover the exact"):
        _exact_scores(rows, score.head(1), bags)
    with pytest.raises(ValueError, match="precisely the readable"):
        _exact_scores(rows, score.with_columns(pl.col("score").fill_null(0.)), bags)


def test_changed_delta_uses_full_denominator_and_expected_ties():
    from scripts.iso_unified.evaluate import expected_rr

    bags = pl.DataFrame({"bag_id": [0, 1, 2], "family": [0, 1, 2], "changed": [False, True, True],
                         "in_470": [False, True, True], "control_hit": [True, False, False],
                         "injected_hit": [True, True, False], "gained": [False, True, False],
                         "dropped": [False, False, False]})
    scored = pl.DataFrame({"bag_id": [1, 1, 2], "ik14": ["A", "B", "C"], "key": ["A", "B", "C"],
                           "is_true": [True, False, False], "rr_delta": [1., 1., .5]})
    per = expected_rr(bags, scored, ("rr_delta",))
    np.testing.assert_array_equal(per["rr_delta"], [0., .75, 0.])
    result = summary(per, scored=True)
    assert result["w1"]["paired_mrr25"]["delta"] == .25
    assert result["w1_470"]["paired_mrr25"]["delta"] == .375
    assert "control_mrr25" not in result["w1"]
