import json

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.c2_next import mine
from scripts.specworld.fragment_reader_roster import FoldRoster

A, B, C, D, E = (letter * 14 for letter in "ABCDE")
NO_UNSUPPORTED = pl.DataFrame(schema={
    "qid": pl.Int64, "metric_key": pl.String, "formula": pl.String, "smiles": pl.String,
    "reason": pl.String, "is_truth": pl.Boolean, "canonical": pl.Boolean, "formula_supported": pl.Boolean,
})


def slate():
    owners = pl.DataFrame({
        "qid": [1, 2, 3], "truth_key": [A, B, C], "formula": ["C2H6O"] * 3, "fold": [0] * 3,
    })
    truths = owners.select("qid", metric_key="truth_key", formula="formula").with_columns(
        smiles=pl.Series(["CCO", "COC", "[CH3]CO"]))
    negatives = pl.DataFrame({
        "qid": [1, 1, 2, 3], "metric_key": [B, D, A, E], "formula": ["C2H6O"] * 4,
        "smiles": ["COC", "[CH3][O]C", "CCO", "C(C)O"], "source_flags": [1, 2, 3, 4],
    })
    roster = FoldRoster(owners, negatives, np.array([0, 2, 3, 4]), {})
    shortlist = pl.concat([truths, negatives.select(mine.DRAWING)])
    scores = shortlist.select(mine.KEYS).with_columns(score=pl.Series([1., 0., 2., 2., 0., 2., 0.]))
    return roster, truths, shortlist, {name: scores for name in mine.ROLES}


def rejected_drawings(shortlist, rows):
    markers = pl.DataFrame(rows, schema={"qid": pl.Int64, "metric_key": pl.String, "is_truth": pl.Boolean}, orient="row")
    return shortlist.join(markers, on=mine.KEYS).with_columns(
        reason=pl.lit("canonical_spelling"), canonical=pl.lit(False), formula_supported=pl.lit(True))


def test_exact_teacher_slate_and_stable_mining_with_empty_owner():
    roster, truths, shortlist, scores = slate()
    owners, rivals = mine.rank_rivals(roster, truths, shortlist, scores, unsupported=NO_UNSUPPORTED)
    assert owners.select("qid", "truth_rank", "rival_count").rows() == [(1, 2, 1), (2, 2, 1), (3, 1, 0)]
    assert rivals.select("qid", "metric_key", "incumbent_rank", "above_truth").rows() == [
        (1, B, 1, True), (2, A, 1, True),
    ]
    assert (rivals["margin"] > 0).all()
    assert owners["truth_score"].to_list() == [0., -4., 4.]
    tied = {role: rows.with_columns(score=pl.lit(0.)) for role, rows in scores.items()}
    _, tied_rivals = mine.rank_rivals(roster, truths, shortlist.reverse(), tied, unsupported=NO_UNSUPPORTED, max_rivals=1)
    assert tied_rivals.select("qid", "metric_key", "incumbent_rank", "above_truth", "margin").rows() == [
        (1, B, 2, False, 0.), (2, A, 1, True, 0.), (3, E, 2, False, 0.),
    ]


@pytest.mark.parametrize("problem", ["missing", "substitute", "duplicate", "nonfinite"])
def test_fails_closed_on_incomplete_or_wrong_teacher_roles(problem):
    roster, truths, shortlist, scores = slate()
    teacher = scores["c2"]
    match problem:
        case "missing":
            del scores["c2"]
        case "substitute":
            scores["c2"] = teacher.with_columns(
                pl.when(pl.col("metric_key") == E).then(pl.lit("F" * 14)).otherwise("metric_key").alias("metric_key"))
        case "duplicate":
            scores["c2"] = pl.concat([teacher.head(1), teacher.head(-1)])
        case "nonfinite":
            scores["c2"] = teacher.with_columns(score=pl.lit(float("inf")))
    with pytest.raises(ValueError, match="teacher roles|exact declared shortlist|repeated|finite scalar"):
        mine.rank_rivals(roster, truths, shortlist, scores, unsupported=NO_UNSUPPORTED)


def test_exact_drawing_and_truth_required_before_scoring():
    roster, truths, shortlist, scores = slate()
    with pytest.raises(ValueError, match="signed exact truth"):
        mine.rank_rivals(roster, truths, shortlist.filter(pl.col("metric_key") != C), scores, unsupported=NO_UNSUPPORTED)
    redraw = shortlist.with_columns(
        pl.when(pl.col("metric_key") == D).then(pl.lit("CCO")).otherwise("smiles").alias("smiles"))
    with pytest.raises(ValueError, match="outside the signed"):
        mine.rank_rivals(roster, truths, redraw, scores, unsupported=NO_UNSUPPORTED)


def test_writer_support_excludes_rivals_and_preserves_the_complete_owner_roster():
    roster, truths, shortlist, scores = slate()
    unsupported = rejected_drawings(shortlist, [(1, B, False), (2, B, True)])
    scores["c2"] = scores["c2"].join(unsupported, on=mine.KEYS, how="anti")
    owners, rivals = mine.rank_rivals(roster, truths, shortlist, scores, unsupported=unsupported)
    assert owners.select("qid", "truth_q_supported", "truth_rank", "truth_score", "rival_count",
                         "q_unsupported_rivals").rows() == [
        (1, True, 1, 4., 0, 1), (2, False, None, None, 0, 0), (3, True, 1, 4., 0, 0),
    ]
    assert rivals.is_empty()
    # Full role validation also covers rows outside the common supported slate.
    scores["forward"] = scores["forward"].slice(1)
    with pytest.raises(ValueError, match="finite scalar"):
        mine.rank_rivals(roster, truths, shortlist, scores, unsupported=unsupported)


@pytest.mark.parametrize("failure", ["duplicate", "foreign", "wrong truth", "wrong drawing", "wrong reason", "overlap", "hole"])
def test_writer_exclusions_must_be_an_exact_complement(failure):
    roster, truths, shortlist, scores = slate()
    unsupported = rejected_drawings(shortlist, [(1, B, False)])
    supported = scores["c2"].join(unsupported, on=mine.KEYS, how="anti")
    match failure:
        case "duplicate":
            unsupported = pl.concat([unsupported, unsupported])
        case "foreign":
            unsupported = unsupported.with_columns(metric_key=pl.lit("F" * 14))
        case "wrong truth":
            unsupported = unsupported.with_columns(is_truth=pl.lit(True))
        case "wrong drawing":
            unsupported = unsupported.with_columns(smiles=pl.lit("CCO"))
        case "wrong reason":
            unsupported = unsupported.with_columns(reason=pl.lit("nonfinite_score"))
        case "overlap":
            supported = scores["c2"].slice(1)
        case "hole":
            supported = supported.slice(1)
    scores["c2"] = supported
    with pytest.raises(ValueError, match="repeated|exclusions|exact declared shortlist|finite scalar"):
        mine.rank_rivals(roster, truths, shortlist, scores, unsupported=unsupported)


def test_reciprocal_pairs_use_real_donor_scans_and_require_shared_ce():
    roster, truths, shortlist, scores = slate()
    owners, rivals = mine.rank_rivals(roster, truths, shortlist, scores, unsupported=NO_UNSUPPORTED)
    owners = owners.with_columns(component_key=pl.Series(["x", "y", "z"]))
    physical = pl.DataFrame({"qid": [1, 1, 2, 2, 3], "scan": [10, 11, 20, 21, 30]})
    conditions = pl.DataFrame({
        "qid": [1, 2], "adduct": ["[M+H]+"] * 2, "domain": ["qtof"] * 2,
        "high_res": [True] * 2, "mode": ["positive"] * 2, "ce_0": [15., 15.],
        **{name: [None] * 2 for name in mine.CE_COLUMNS[1:]},
    })
    broad = pl.DataFrame({"qid": [1, 2], "swap_qid": [2, 1]})
    combined, scans = mine.bind_donors(owners, rivals, physical, conditions, broad)
    assert combined.select("qid", "reciprocal_qid", "donor_key").rows() == [(1, 2, B), (2, 1, A), (3, None, None)]
    assert scans.filter(pl.col("qid") == 1).rows() == [
        (1, 1, 10, "right"), (1, 1, 11, "right"), (1, 2, 20, "wrong"), (1, 2, 21, "wrong"),
    ]
    mismatched = conditions.with_columns(ce_0=pl.Series([15., 25.]))
    result, _ = mine.bind_donors(owners, rivals, physical, mismatched, broad)
    assert result["reciprocal_qid"].null_count() == 3
    assert result["donor_qid"].to_list() == [2, 1, None]
    same_component = owners.with_columns(component_key=pl.lit("x"))
    assert mine.reciprocal_partners(same_component, rivals, conditions).is_empty()


def test_teacher_receipt_must_bind_each_role_and_its_bytes(tmp_path):
    roster, _, shortlist, scores = slate()
    producer_paths = {}
    output_digests = {}
    for name, table in {"shortlist": shortlist, "unsupported": NO_UNSUPPORTED, **scores}.items():
        table_path = tmp_path / f"{name}.parquet"
        table.write_parquet(table_path)
        output_digests[table_path.name] = receipt.file_digest(table_path)
        if name in mine.ROLES:
            producer_path = tmp_path / f"{name}.json"
            producer_path.write_text("{}")
            producer_paths[name] = {"name": f"qualified {name}", "role": name, "zero_exposure": True,
                                    "receipt": str(producer_path), "digest": receipt.file_digest(producer_path)}
    seal = {
        "format": mine.TEACHER_FORMAT, "fold": 0, "roster": {},
        "producers": producer_paths, "outputs": output_digests,
        "paths": {name: str(tmp_path / name) for name in output_digests},
        "q_scored": len(scores["c2"]), "q_unsupported": 0,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(seal))
    sha = receipt.file_digest(manifest)["sha256"]
    declared, _, unsupported, _, _ = mine.open_teachers(tmp_path, sha, 0, roster, {})
    assert declared.equals(shortlist)
    assert unsupported.is_empty()
    (tmp_path / "c2.parquet").write_text("changed")
    with pytest.raises(ValueError, match="Content differs"):
        mine.open_teachers(tmp_path, sha, 0, roster, {})


def test_bundle_joins_three_exact_producers_without_copying_scores(tmp_path, monkeypatch):
    roster, truths, shortlist, scores = slate()
    unsupported_table = rejected_drawings(shortlist, [(1, D, False)])
    scores["c2"] = scores["c2"].join(unsupported_table, on=mine.KEYS, how="anti")
    role_root = tmp_path / mine.ROOT
    roster_manifest = role_root / "specreader-hard-negatives/packed/manifest.json"
    roster_manifest.parent.mkdir(parents=True)
    v4_manifest = tmp_path / mine.V4 / "manifest.json"
    v4_manifest.parent.mkdir(parents=True)
    v4_manifest.write_text("{}")
    route_manifest = role_root / "family-routes/manifest.json"
    route_manifest.parent.mkdir()
    route = {"bytes": 7, "sha256": "raw routes"}
    route_manifest.write_text(json.dumps({"outputs": {"routes.parquet": route}}))
    fold = {"bytes": 7, "sha256": "fold roster"}
    roster_manifest.write_text(json.dumps({"parts": [{"manifest": fold}]}))
    root = receipt.file_digest(roster_manifest)
    monkeypatch.setattr(mine, "ROSTER_SHA256", root["sha256"])
    roster_digest = {"manifest": fold, "route": receipt.file_digest(route_manifest), "v4": receipt.file_digest(v4_manifest)}
    roster = FoldRoster(roster.owners, roster.negatives, roster.owner_offsets, roster_digest)
    stage1, q, forward = (tmp_path / name for name in ("slate", "writer", "forward"))
    for path in (stage1, q, forward):
        path.mkdir()
    shortlist_path = stage1 / "slate.parquet"
    shortlist.write_parquet(shortlist_path)
    shortlist_digest = receipt.file_digest(shortlist_path)
    tape_digests = {}
    for name, path in (("c2", q), ("forward", forward), ("stage1", stage1)):
        tape = path / f"{name}.parquet"
        scores[name].write_parquet(tape)
        tape_digests[name] = receipt.file_digest(tape)
    unsupported = q / "unsupported.parquet"
    unsupported_table.write_parquet(unsupported)
    (stage1 / "manifest.json").write_text(json.dumps({
        "format": "casmi-c2-next-teacher-slate-v1", "fold": 0, "roster": roster_digest, "stage1": mine.V7_SCOPE,
        "outputs": {"slate.parquet": shortlist_digest, "stage1.parquet": tape_digests["stage1"]}, "owners": 3, "rivals": 4,
    }))
    (q / "manifest.json").write_text(json.dumps({
        "format": "casmi-c2-next-writer-v5-q-v1", "fold": 0, "checkpoint": {"sha256": mine.WRITER_CHECKPOINT},
        "inputs": {str(shortlist_path): shortlist_digest}, "owners": 3, "candidates": 7,
        "scored": 6, "unsupported": 1,
        "outputs": {"c2.parquet": tape_digests["c2"], "unsupported.parquet": receipt.file_digest(unsupported)},
    }))
    fwd_manifest = {
        "format": "casmi-c2-next-forward-teacher-v1", "fold": 0, "checkpoint": {"sha256": mine.FORWARD_CHECKPOINT},
        "slate": shortlist_digest, "roles": {"root": root, "fold": fold}, "fit": {"corpus": roster_digest["v4"]},
        "owners": 3, "cells": 7, "output": tape_digests["forward"],
    }
    (forward / "manifest.json").write_text(json.dumps(fwd_manifest))
    bundle = tmp_path / "teachers"
    mine.seal_teachers(tmp_path, stage1, q, forward, 0, bundle)
    assert [p.name for p in bundle.iterdir()] == ["manifest.json"]
    sha = receipt.file_digest(bundle / "manifest.json")["sha256"]
    declared, actual, unsupported, _, _ = mine.open_teachers(bundle, sha, 0, roster, {"full_scan_routes": route})
    assert declared.equals(shortlist)
    assert unsupported.equals(unsupported_table)
    assert all(actual[name].equals(scores[name]) for name in mine.ROLES)
    owners, _ = mine.rank_rivals(roster, truths, declared, actual, unsupported=unsupported)
    assert owners["rival_count"].to_list() == [1, 1, 0]
    (forward / "manifest.json").write_text(json.dumps({**fwd_manifest, "slate": {"sha256": "different"}}))
    with pytest.raises(ValueError, match="Forward does not bind"):
        mine.seal_teachers(tmp_path, stage1, q, forward, 0, tmp_path / "inconsistent")
