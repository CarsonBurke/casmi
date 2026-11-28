"""Read the clean Writer formula-centred ranker on signed external fixed shelves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import SCORE_SHA
from scripts.specworld.fit_clean_writer_incumbent import CAP, EVIDENCE, ISSUE, ISSUE_SHA, ISSUED, append_clean
from scripts.specworld.fit_union_incumbent_plus import ARCHIVE, ARCHIVE_SHA, RECIPE
from scripts.specworld.read_union_incumbent import DRAW, KEY, ROOT, _artifact, _read
from scripts.specworld.read_union_incumbent_transfer import PANEL_COUNTS, SHELF_FORMAT
from scripts.specworld.score_clean_writer_incumbent import FORMAT as CANONICAL_FORMAT
from scripts.specworld.score_clean_writer_incumbent import issued_prefix

SHELVES = {
    "h1": "1ba5a282ffde3d8b7378a00db3b2b663efeec937b93ce7741b7247c5c662fd6b",
    "np500": "7d6600e6abf22a038d0a07e8b2c5361a23e01737ebf6e759f14f86304e753b62",
}
TRANSFERS = {
    "h1": "66217170ed37efcbf85e7fcf046e3b4141067f0a1c2f8639a049082134be9b10",
    "np500": "4440c0d3fc041392c5a21d7afc24bd87a69113db85ecbe6cb7630acde1c1a2e5",
}
FORMULA_SCOPE = {"h1-k128": "archived_h1_k128", "np500-table": "archived_known_truth_formula"}
FORMAT = "casmi-clean-writer-formula-held-read-v1"
OWNER = ("qid", "bag_id")
PREFLIGHT_SHA = "4949e11d113d9d00962b8c99d0be40d1eba5abb203870fbb4803bd39cd3e34fc"


def _receipt_binding(inputs: Inputs, source: Path, manifest: dict) -> None:
    if manifest["inputs"].get(str(source.resolve())) != inputs.digests[str(source.resolve())]:
        raise ValueError(f"receipt does not bind {source}")


def _physical(queries: pl.DataFrame, bridge: pl.DataFrame, signed: pl.DataFrame, issue: pl.DataFrame) -> pl.DataFrame:
    physical = bridge.select("qid", bag_id="blind_bag_id", spectra="spectra").sort("qid")
    signed = signed.cast(physical.schema).sort("qid")
    if (not physical.equals(signed)
            or not physical.select(OWNER).equals(issue.select(OWNER).cast(physical.select(OWNER).schema).sort("qid"))
            or not physical.select("qid").equals(queries.select("qid"))
            or physical.select(OWNER).is_duplicated().any() or physical["qid"].n_unique() != len(physical)):
        raise ValueError("external rankings and clean Writer must share original query and ordered acquisition identity")
    # The scorer receives historical bag ordinals on both sources after proving the acquisition bridge.
    return bridge.select("qid", bag_id="incumbent_bag_id").sort("qid")


def _load_clean(data: Path, canonical: Path, blind_panel: str, inputs: Inputs):
    score_root = data / ROOT / "formula-picker-panels/score"
    score_path = score_root / "manifest.json"
    score = _read(inputs, score_path, SCORE_SHA)
    raw = score_root / blind_panel
    physical = _artifact(inputs, raw, score["panels"][blind_panel], "queries.parquet")
    scans = _artifact(inputs, raw, score["panels"][blind_panel], "scans.parquet")

    issue_root = data / ISSUE
    issue_path = issue_root / "issue.json"
    issue = _read(inputs, issue_path, ISSUE_SHA)
    offer_path = _artifact(inputs, issue_root, issue, f"{blind_panel}/offers.parquet")
    roster_path = _artifact(inputs, issue_root, issue, f"{blind_panel}/queries.parquet")
    offered = pl.read_parquet(offer_path)
    roster = pl.read_parquet(roster_path)
    expected = issued_prefix(offered, roster)

    seal = _read(inputs, canonical / "manifest.json")
    if ((seal["format"], seal["budget"], seal["panel"], seal["checkpoint"], seal["issue_sha"])
            != (CANONICAL_FORMAT, CAP, blind_panel, issue["checkpoint"], ISSUE_SHA)
            or seal["candidates"] != len(expected) or seal["owners"] != len(roster) or seal["precision"] != "bfloat16"):
        raise ValueError("canonical scores must use this signed clean Writer issue, panel and training precision")
    for path in (issue_path, offer_path, roster_path, score_path, physical, scans):
        _receipt_binding(inputs, path, seal)
    evidence = pl.read_parquet(_artifact(inputs, canonical, seal, "scores.parquet"))
    if not evidence.select(expected.columns).sort(KEY).equals(expected.sort(KEY)):
        raise ValueError("canonical scorer changed or omitted issued Writer drawings")
    if any(evidence.select(pl.col(name).is_infinite().any()).item() for name in EVIDENCE):
        raise ValueError("infinite scored evidence is not an admissible missing channel")
    return evidence.select(*ISSUED, *EVIDENCE), roster, pl.read_parquet(physical)


def _key_scores(rows: pl.DataFrame, raw_scores: np.ndarray) -> pl.DataFrame:
    if raw_scores.shape != (len(rows),) or not np.isfinite(raw_scores).all():
        raise ValueError("held scores must be finite and aligned with every physical drawing")
    return rows.select(*KEY).with_columns(score=pl.Series(raw_scores)).group_by(KEY).agg(pl.col("score").max()).sort(KEY)


def _predictor(path: Path, inputs: Inputs, kind: str):
    if kind == "formula":
        from scripts.specworld.fit_clean_writer_formula import load_predictor

        return load_predictor(path, inputs)
    from casmi.stage2_v5.clean_writer_features import FEATURE_VERSION
    from casmi.stage2_v5.serve import Stage2V5Ranker

    manifest = _read(inputs, path / "preflight.json", PREFLIGHT_SHA)
    for name in ("ranker/stage2_v5.json", "ranker/model.txt"):
        _artifact(inputs, path, manifest, name)
    ranker = Stage2V5Ranker(path / "ranker")
    if (manifest["format"] != "casmi-clean-writer-fixed-np500-preflight-v1"
            or manifest["recipe"] != RECIPE or len(ranker.spec.names) != 123
            or list(ranker.spec.names) != manifest["features"] or ranker.feature_extension != FEATURE_VERSION):
        raise ValueError("expected the exact query-centered release-recipe diagnostic export")
    return ranker.score_frame


def run(data: Path, panel: str, canonical: Path, predictor: Path, out: Path, predictor_kind: str = "formula") -> dict:

    data, canonical, predictor, out = map(check_unsealed, (data, canonical, predictor, out))
    inputs = Inputs()
    scope_root = data / ROOT / "incumbent-plus"
    shelf = scope_root / f"{panel}-shelf"
    control = scope_root / f"{panel}-read"
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        shelf_path = shelf / "manifest.json"
        spec = _read(inputs, shelf_path, SHELVES[panel])
        reference = _read(inputs, control / "manifest.json", TRANSFERS[panel])
        held_panel, blind_panel = spec["panel"], spec["blind_panel"]
        if (spec["format"] != SHELF_FORMAT or spec["incumbent_formula_scope"] != FORMULA_SCOPE[held_panel]
                or reference["panel"] != held_panel or reference["incumbent_formula_scope"] != FORMULA_SCOPE[held_panel]):
            raise ValueError("expected the authenticated historical H1 proxy or NP500 supplied-truth-formula shelf")

        query_path = _artifact(inputs, shelf, spec, "queries.parquet")
        row_path = _artifact(inputs, shelf, spec, "features.parquet")
        queries = pl.read_parquet(query_path).sort("qid")
        parent = pl.scan_parquet(row_path).filter("from_incumbent").collect().sort(DRAW)
        if ((len(queries), len(parent)) != PANEL_COUNTS[held_panel]
                or parent["qid"].n_unique() != len(queries) or not parent["from_incumbent"].all()
                or {"is_true", "truth_key", "target"}.intersection(parent.columns)):
            raise ValueError("the held parent must preserve the original target-free historical drawings")
        for path in (shelf_path, query_path, row_path):
            _receipt_binding(inputs, path, reference)
        archive_scores = pl.read_parquet(_artifact(inputs, control, reference, "control-keys.parquet")).sort(KEY)
        if not archive_scores.select(KEY).equals(parent.select(KEY).unique().sort(KEY)):
            raise ValueError("the paired control does not score precisely the historical parent keys")

        evidence, issued_roster, signed_physical = _load_clean(data, canonical, blind_panel, inputs)
        bridge = pl.read_parquet(_artifact(inputs, shelf, spec, "physical.parquet"))
        owners = _physical(queries, bridge, signed_physical, issued_roster)
        if parent.join(owners, on=OWNER, how="anti").height:
            raise ValueError("historical candidate bags disagree with the physical acquisition bridge")
        evidence = evidence.cast({"qid": parent.schema["qid"]})
        rows, added = append_clean(parent, evidence, owners, parent.select(KEY).clear())
        if (len(rows) != len(parent) + added
                or not rows.filter(~pl.col("from_clean_writer")).select(parent.columns).equals(parent)):
            raise ValueError("clean Writer append changed archived parent drawings or their feature values")

        training = data / ROOT / ARCHIVE
        train_spec = _read(inputs, training / "manifest.json", ARCHIVE_SHA)
        train_queries = pl.read_parquet(_artifact(inputs, training, train_spec, "queries.parquet"),
                                        columns=["truth_key", "family"])
        if queries["truth_key"].is_in(train_queries["truth_key"].implode()).any():
            raise ValueError("held transfer truth overlaps the W1 evaluation-ranker training keys")
        queries = queries.with_columns(w1_family_seen=pl.col("family").is_in(train_queries["family"].implode()))
        evaluate = _predictor(predictor, inputs, predictor_kind)
        context = queries.select("qid", *ACQ_CONTEXT_COLS)
        candidate = _key_scores(rows, evaluate(rows, context))
        controls = {"all_w1_incumbent": archive_scores}
        report = paired_report(queries, candidate, controls, draws=5000)
        unseen = queries.filter(~pl.col("w1_family_seen"))
        family_overlap = len(queries) - len(unseen)
        unseen_report = None
        if 0 < family_overlap < len(queries):
            subset = unseen.select("qid")
            unseen_report = paired_report(unseen, candidate.join(subset, on="qid", how="semi"),
                                          {k: v.join(subset, on="qid", how="semi") for k, v in controls.items()},
                                          draws=5000)

        archive_scores.write_parquet(stage / "control-keys.parquet")
        candidate.write_parquet(stage / "extended-keys.parquet")
        outcomes = queries.select("qid", "family", "w1_family_seen", "truth_key")
        for label, scores in (("control", archive_scores), ("extended", candidate)):
            values = query_outcomes(queries, scores)
            outcomes = outcomes.with_columns(values["rr"].alias(f"{label}_rr"), values["found"].alias(f"{label}_found"))
        outcomes.write_parquet(stage / "paired-queries.parquet")
        result = {
            "format": FORMAT, "panel": held_panel, "blind_writer_panel": blind_panel,
            "incumbent_formula_scope": FORMULA_SCOPE[held_panel], "diagnostic_only": True,
            "predictor_kind": predictor_kind,
            "description": "Blind clean Writer append to original historical candidate geometry.",
            "rows": {"parent": len(parent), "issued_clean_k16": len(evidence), "new_clean_keys": added,
                     "shared_clean_keys": len(evidence) - added, "scored": len(rows)},
            "w1_family_overlap": family_overlap, "w1_family_disjoint_report": unseen_report,
            "report": report, "inputs": inputs.digests, "usage": scope.report(),
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {path.name: receipt.file_digest(path) for path in sorted(stage.iterdir())},
        }
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--panel", choices=tuple(SHELVES), required=True)
    parser.add_argument("--predictor-kind", choices=("formula", "query-centered-preflight"), default="formula")
    for name in ("canonical", "predictor", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("panel", "rows", "report", "usage")}), flush=True)


if __name__ == "__main__":
    main()
