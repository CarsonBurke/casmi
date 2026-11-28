"""Teacher-force the archived clean Writer K16 issue on official NP500 right bags."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_formula
from casmi.specworld.data import check_unsealed
from kaggle.writer.clean_v5_canonical import _read_scores
from kaggle.writer.clean_v5_issuance import OFFER_CAP, SPECTRUM_FILES, _bundle, _queries
from scripts.aligned.writer_v5_v4_analogs import OUTPUTS
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.stage_clean_v5 import CHECKPOINT_SHA256, DECODE_SHA256
from scripts.specworld.evaluate_clean_writer import DECODE_FORMAT, ISSUE_FORMAT, ROLES, ROUTE_DRAWS, SCORE_SHA
from scripts.specworld.formula_picker_panels import open_score_panel
from scripts.specworld.read_union_incumbent import _artifact, _read
from scripts.specworld.score_clean_writer_incumbent import ISSUE_SHA, issued_prefix
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_spectrum_views import NP500_RIGHT_SHA
from scripts.subspec.panels import NP_SPECTRA

FORMAT = "casmi-clean-v5-archived-right-canonical-v1"
BUNDLE_SHA = "6042680f71ecdfdca8e4ee1304cd77044c4c91b33425117de3d7cb4604129899"
PANEL = "np500-k128"
ARCHIVE = Path("tmp/writer_v5_v4_20261128")


def validate_routes(prompts: pl.DataFrame, offers: pl.DataFrame) -> None:
    if prompts.select("qid", "route").is_duplicated().any():
        raise ValueError("duplicate blind Writer formula route")
    offered_routes = np.searchsorted(np.cumsum(ROUTE_DRAWS), offers["draw"].to_numpy(), side="right")
    menu = {(qid, route): formula for qid, route, formula in prompts.select("qid", "route", "formula").iter_rows()}
    formulas = {formula: parse_formula(formula) for formula in set(offers["formula"]) | set(prompts["formula"])}
    if any(formulas[formula] != formulas.get(menu.get((qid, route)))
           for qid, route, formula in zip(offers["qid"], offered_routes, offers["formula"], strict=True)):
        raise ValueError("a clean offer is outside its signed physical formula menu")


def archive_inputs(data: Path, root: Path, inputs: Inputs):
    issue_home, decode_home = (data / ARCHIVE / name for name in ("outer-issue", "outer-decode"))
    issue_path = inputs.bind(check_unsealed(issue_home / "issue.json"), ISSUE_SHA)
    decode_path = inputs.bind(check_unsealed(decode_home / "decode.json"), DECODE_SHA256)
    issue, decode = (json.loads(path.read_text()) for path in (issue_path, decode_path))
    bundle_path = inputs.bind(check_unsealed(root / "bundle/bundle.json"), BUNDLE_SHA)
    bundle = json.loads(bundle_path.read_text())
    issue_proof, decode_proof = (inputs.digests[str(path)] for path in (issue_path, decode_path))
    if (issue["format"] != ISSUE_FORMAT or decode["format"] != DECODE_FORMAT or issue["decode"] != decode_proof
            or decode["checkpoint"] != issue["checkpoint"] or issue["checkpoint"] != bundle["checkpoint"]
            or issue["checkpoint"]["sha256"] != CHECKPOINT_SHA256 or not issue["fit"] == decode["fit"] == bundle["fit"]
            or tuple(decode["route_draws"]) != ROUTE_DRAWS or decode["width"] != 64):
        raise ValueError("archive issue, decode and portable clean Writer disagree")
    if [(stage["draws"], stage["q_batch"], stage["queries"]) for stage in decode["panels"][PANEL]["stages"]] != [
        (draws, 32, 500) for draws in ROUTE_DRAWS
    ]:
        raise ValueError("the archived right view needs all 500 bags in the original Q32 routes")

    right_path = inputs.bind(check_unsealed(root / "guard-inputs/right.parquet"), NP500_RIGHT_SHA)
    inputs.bind(check_unsealed(data / NP500_ARCHIVE / "table/queries.parquet"), NP500_RIGHT_SHA)
    right = _queries(right_path)
    score_home = data / ROLES.relative_to("data") / "score"
    physical = _read(inputs, score_home / "manifest.json", SCORE_SHA)["panels"][PANEL]
    query_tape, raw = open_score_panel(score_home, PANEL)
    raw = check_unsealed(raw)
    query_tape = _artifact(inputs, query_tape.parent, physical, "queries.parquet")
    scans_tape = _artifact(inputs, query_tape.parent, physical, "scans.parquet")
    if any(inputs.digests[str(path)] != decode["inputs"][str(path)] for path in (query_tape, scans_tape)):
        raise ValueError("the archived decode and seal cite different physical tables")
    owners = pl.read_parquet(query_tape, columns=["qid", "bag_id"]).sort("qid")
    scans = pl.read_parquet(scans_tape, columns=["qid", "bag_id", "spectrum_row"])
    ordered = (scans.group_by("qid", "bag_id", maintain_order=True)
               .agg(spectra=pl.col("spectrum_row")).sort("qid"))
    if (raw != check_unsealed(data / NP_SPECTRA) or len(scans) != physical["counts"]["scans"]
            or not ordered.select("qid", "bag_id").equals(owners)
            or not ordered.select("qid", "spectra").equals(right.select("qid", "spectra"))):
        raise ValueError("the archived issue and official right view do not bind identical ordered raw bags")
    spectra = {}
    for name in SPECTRUM_FILES:
        path = check_unsealed(raw / name)
        inputs.bind(path, decode["inputs"].get(str(path)))
        spectra[name] = inputs.digests[str(path)]

    def read_table(home: Path, stamp: dict, name: str) -> pl.DataFrame:
        return pl.read_parquet(_artifact(inputs, home, stamp, f"{PANEL}/{name}.parquet"))

    issued_owners = read_table(issue_home, issue, "queries")
    decoded_owners = read_table(decode_home, decode, "queries")
    donors = read_table(decode_home, decode, "donors")
    if (not owners.equals(issued_owners.select("qid", "bag_id")) or not owners.equals(decoded_owners)
            or not owners["qid"].equals(donors["qid"])):
        raise ValueError("archived prefixes and donors must retain the original physical row order")
    offers = issued_prefix(read_table(issue_home, issue, "offers"), issued_owners)
    validate_routes(read_table(decode_home, decode, "prompts"), offers)
    return offers, donors, right, raw, {
        "bundle": inputs.digests[str(bundle_path)], "checkpoint": issue["checkpoint"],
        "queries": inputs.digests[str(right_path)], "spectra_store": spectra,
        "archive_issue": issue_proof, "archive_decode": decode_proof,
        "archive_bag_aliases": receipt.frame_digest(owners),
    }


def score(data: Path, root: Path, out: Path, workers: int, allocator_gib: float) -> dict:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("archive-right canonical reads require mlq and gpuscope admission")
    if workers < 1 or not np.isfinite(allocator_gib) or allocator_gib <= 0:
        raise ValueError("workers and allocator size must be positive")
    data, root, out = map(check_unsealed, (data, root, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = check_unsealed(root / "bundle")
    inputs = Inputs()
    started = perf_counter()
    with usage.Scope() as scope, TemporaryDirectory(prefix=".np500-archive-right-", dir=out.parent) as temporary:
        work = Path(temporary)
        offers, donors, roster, raw, bindings = archive_inputs(data, root, inputs)
        bundle_proof, checkpoint = _bundle(bundle, BUNDLE_SHA, tuple(name for name in OUTPUTS if name.endswith(".npy")))
        if (bundle_proof, checkpoint) != (bindings["bundle"], bindings["checkpoint"]):
            raise ValueError("archive right cannot be scored under a different checkpoint or context")
        rows, profile = _read_scores(offers, donors, roster, bundle, raw, work / "spellings",
                                     workers, False, allocator_gib)
        if profile["dtype"] != "torch.bfloat16":
            raise ValueError("archive-right canonical evidence requires native BF16")
        stage = work / "result"
        stage.mkdir()
        tape = stage / "scores.parquet"
        rows.write_parquet(tape)
        result = {
            "format": FORMAT, "queries": len(roster), "rows": len(rows), "cap": OFFER_CAP,
            "inputs": bindings, "archive_files": inputs.digests,
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {tape.name: receipt.file_digest(tape)}, **profile,
            "wall_s": perf_counter() - started, "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allocator-gib", type=float, default=13)
    result = score(**vars(parser.parse_args()))
    print(json.dumps({name: result[name] for name in ("rows", "scored", "dtype", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
