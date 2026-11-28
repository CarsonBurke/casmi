"""Run historical NP500 SwapGuard on the exact K16-appended Stage2 replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.clean_writer_features import FEATURE_VERSION
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS
from casmi.stage2_v5.serve import Stage2V5Ranker
from kaggle.writer.clean_v5_canonical import FORMAT as CANONICAL_FORMAT
from kaggle.writer.clean_v5_canonical import _issue_inputs
from kaggle.writer.clean_v5_issuance import SPECTRUM_FILES, _queries
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.frontier_autopsy.ranking import Layout
from scripts.kaggle.stage_clean_v5 import CHECKPOINT_SHA256
from scripts.specworld.clean_writer_guard_preflight import ARCHIVE_SHA, _fixed_views
from scripts.specworld.clean_writer_guard_right import BUNDLE_SHA, archive_inputs, validate_routes
from scripts.specworld.clean_writer_guard_right import FORMAT as RIGHT_CANONICAL_FORMAT
from scripts.specworld.fit_clean_writer_incumbent import CAP, EVIDENCE, ISSUED, append_clean
from scripts.specworld.fit_union_incumbent_plus import RECIPE
from scripts.specworld.read_union_incumbent import DRAW, KEY, REPORT, _artifact, _read
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_spectrum_views import open_np500_archive
from scripts.subspec.panels import NP_SPECTRA

ARMS = ("right", "perm")
SCORE = ("qid", "ik14", "key", "score")
ROUTES_FORMAT = "casmi-clean-v5-swapguard-physical-routes-v1"


def _inputs(data: Path, root: Path, inputs: Inputs) -> tuple[dict, dict]:
    routes = _read(inputs, root / "guard-inputs/manifest.json")
    _, raw = open_np500_archive(data / NP500_ARCHIVE)
    raw_root = check_unsealed(data / NP_SPECTRA)
    expected_routes = {"right.parquet": raw["inputs"]["right"], "perm.parquet": raw["inputs"]["wrong"]}
    if (routes["format"] != ROUTES_FORMAT or routes["queries"] != 500 or routes["archive"] != raw
            or routes["outputs"] != expected_routes or Path(routes["raw_store"]).resolve() != raw_root):
        raise ValueError("replay routes must bind the archived NP500 spectra and official raw donor assignment")
    spectra = {name: receipt.file_digest(inputs.bind(check_unsealed(raw_root / name))) for name in SPECTRUM_FILES}
    return routes, spectra


def _offers(
    data: Path, root: Path, arm: str, routes: dict, spectra: dict, queries: pl.DataFrame, inputs: Inputs,
) -> pl.DataFrame:
    tape = _artifact(inputs, root / "guard-inputs", routes, f"{arm}.parquet")
    roster = _queries(tape)
    physical = roster.select("qid", "spectra")
    if (not physical.equals(queries.select(physical.columns).cast(physical.schema))
            or roster["spectra"].list.len().sum() != routes["scans"][arm]):
        raise ValueError(f"{arm}: Writer cannot substitute query or acquisition rows in the historical lane")
    canonical_dir = check_unsealed(root / f"guard-canonical-{arm}")
    canonical = _read(inputs, canonical_dir / "manifest.json")
    if arm == "right":
        prefix, _, archive_roster, _, bound = archive_inputs(data, root, inputs)
        if not archive_roster.equals(roster) or bound["spectra_store"] != spectra:
            raise ValueError("right: archived canonical input must match the official right bags")
        expected_format = RIGHT_CANONICAL_FORMAT
    else:
        bundle = inputs.bind(check_unsealed(root / "bundle/bundle.json"), BUNDLE_SHA)
        issue_dir = check_unsealed(root / "guard-issue-perm")
        issue = _read(inputs, issue_dir / "writer-inference.json")
        config = issue["config"]
        if config["query_batch"] != 32 or config["force_fp16"] or config["dtype"] != "torch.bfloat16":
            raise ValueError("perm: Writer issuance requires the native BF16 Q32 decode")
        bound = {
            "bundle": inputs.digests[str(bundle)], "checkpoint": json.loads(bundle.read_text())["checkpoint"],
            "queries": inputs.digests[str(tape)], "spectra_store": spectra,
        }
        prefix, _, proof, outputs = _issue_inputs(issue_dir, None, inputs=bound, roster=roster)
        for name in outputs:
            _artifact(inputs, issue_dir, issue, name)
        prompts = pl.read_parquet(_artifact(inputs, issue_dir, issue, "prompts.parquet"))
        validate_routes(prompts, prefix)
        bound = dict(bound, issue=proof, issue_outputs=outputs)
        expected_format = CANONICAL_FORMAT

    if (bound["checkpoint"]["sha256"] != CHECKPOINT_SHA256 or canonical["format"] != expected_format
            or canonical["inputs"] != bound or canonical["queries"] != len(roster)
            or canonical["rows"] != len(prefix) or canonical["cap"] != CAP
            or canonical["dtype"] != "torch.bfloat16"):
        raise ValueError(f"{arm}: canonical evidence must bind this exact complete BF16 K16 issue")

    rows = pl.read_parquet(_artifact(inputs, canonical_dir, canonical, "scores.parquet"))
    if (not rows.select(prefix.columns).sort("qid", "source_rank").equals(prefix)
            or rows["writer_canon"].is_finite().sum() != canonical["scored"]):
        raise ValueError(f"{arm}: canonical evidence changed the exact issued literal drawing roster")
    return rows.select(*ISSUED, *EVIDENCE)


def _score_views(
    ranker: Stage2V5Ranker, historical: pl.DataFrame, queries: pl.DataFrame, offers: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    parent = historical.drop("is_true").with_columns(metric_key=pl.col("key"), guided=pl.lit(False))
    owner = queries.select("qid", "bag_id").cast({"qid": parent.schema["qid"], "bag_id": parent.schema["bag_id"]})
    offers = offers.cast({"qid": parent.schema["qid"]})
    no_mask = parent.select(KEY).head(0)
    rows, count = append_clean(parent, offers, owner, no_mask)
    retained = rows.filter(~pl.col("from_clean_writer"))
    if count != rows.height - parent.height or not retained.select(DRAW).equals(parent.select(DRAW)):
        raise ValueError("the extended guard shelf must preserve historic literal coordinates")
    scores = ranker.score_frame(rows, queries.select("qid", *ACQ_CONTEXT_COLS))
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite score on the exact extended guard shelf")
    # Ground truth is consumed only by the held metric after producing scores.
    ranked = rows.select(*SCORE[:-1], "from_clean_writer").with_columns(score=pl.Series(scores))
    scored = ranked.join(queries.select("qid", "truth_key"), on="qid", validate="m:1", maintain_order="left")
    scored = scored.with_columns(is_true=pl.col("key") == pl.col("truth_key"))
    rr = Layout.from_rows(scored, queries).rr(scores)
    return ranked, {
        "drawings": len(rows), "clean_offers": len(offers), "clean_appended": count,
        "clean_added_truths": scored.filter(pl.col("from_clean_writer") & pl.col("is_true"))["qid"].n_unique(),
        "mrr25": float(rr.mean()), "queries": len(rr),
    }


def run(data: Path, root: Path, out: Path) -> dict:
    data, root, out = map(check_unsealed, (data, root, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as work:
        archive = _read(inputs, data / REPORT, ARCHIVE_SHA)
        preflight = root / "guard-preflight"
        fit = _read(inputs, preflight / "preflight.json")
        for name in ("ranker/stage2_v5.json", "ranker/model.txt"):
            _artifact(inputs, preflight, fit, name)
        ranker = Stage2V5Ranker(preflight / "ranker")
        if (fit["format"] != "casmi-clean-writer-fixed-np500-preflight-v1" or fit["recipe"] != RECIPE
                or len(ranker.spec.names) != 123 or list(ranker.spec.names) != fit["features"]
                or ranker.feature_extension != FEATURE_VERSION):
            raise ValueError("the frozen clean Writer refit must match its signed preflight")
        routes, spectra = _inputs(data, root, inputs)
        metrics, ranked = {}, {}
        for arm, (rows, queries) in zip(ARMS, _fixed_views(data, inputs, archive["provenance"]), strict=True):
            offers = _offers(data, root, arm, routes, spectra, queries, inputs)
            ranked[arm], metrics[arm] = _score_views(ranker, rows, queries, offers)
        rho_stats, _ = _rhos(ranked["right"], ranked["perm"], ("score",), queries)
        rho = rho_stats["score"]["median_rho"]
        perm_mrr = metrics["perm"]["mrr25"]
        for arm in ARMS:
            ranked[arm].write_parquet(work / f"{arm}-scores.parquet")
        report = {
            "format": "casmi-clean-writer-extended-np500-swapguard-v1",
            "scope": "Historical fixed Stage2-v5.3 candidate lanes plus independent clean Writer K16 from each physical view",
            "right_mrr25": metrics["right"]["mrr25"], "perm_mrr25": perm_mrr, "rho": rho_stats["score"],
            "gates": {
                "perm_mrr_le_0p100": perm_mrr <= .100, "median_rho_le_0p25": rho is not None and rho <= .25,
            },
            "passed": perm_mrr <= .100 and rho is not None and rho <= .25,
            "lanes": metrics, "inputs": inputs.digests, "source": receipt.file_digest(Path(__file__)),
            "outputs": {f"{arm}-scores.parquet": receipt.file_digest(work / f"{arm}-scores.parquet") for arm in ARMS},
            "usage": scope.report(),
        }
        receipt.write(work / "swapguard.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({name: result[name] for name in ("right_mrr25", "perm_mrr25", "rho", "passed")}), flush=True)


if __name__ == "__main__":
    main()
