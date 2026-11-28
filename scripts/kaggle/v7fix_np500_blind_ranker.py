"""Run the frozen v7-fix prewriter once and project its scores to signed NP500 perm owners."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

BLIND_SHA = "76be53004ae64ad0df59ad483999d2f30e828cb0a3c616906f0d8355200ad981"
RELEASE_SHA = "3306df7d1c43ea1878bef3204af0be31fa0bf1a0ba6efe7883cad91dc81f2558"
ASSETS_SHA = "185c70f5a69bc9b3ccf0f582c4afba4b6aa03a764fe666f2b98e8c57cdfc86bd"
FORMAT = "casmi-v7fix-np500-blind-ranker-v1"
STAGES = ("prior", "stage1", "guided", "stage2")
RANKING = ("qid", "ik14", "smiles", "formula", "score", "in_pubchem", "in_coconut", "in_lotus", "generated")
RAW = ("stage1", "short", "stage2")
ROSTER_SIZE = 500
PERM_SOURCES = 376


def digest(path: Path) -> dict:
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": sha, "bytes": path.stat().st_size}


def checked(path: Path, expected: str | dict) -> Path:
    actual = digest(path)
    if (actual["sha256"] if isinstance(expected, str) else actual) != expected:
        raise ValueError(f"artifact changed: {path}")
    return path


def blind_inputs(root: Path) -> tuple[pl.DataFrame, pl.DataFrame, Path]:
    seal = json.loads(checked(root / "manifest.json", BLIND_SHA).read_text())
    if seal["format"] != "casmi-v7fix-slotfill-np500-blind-v1" or seal["queries"] != ROSTER_SIZE:
        raise ValueError("expected the NP500 blind input seal")
    tables = []
    store = Path(seal["spectrum_store"]).resolve(strict=True)
    for lane in ("right", "perm"):
        relative = f"{lane}/queries.parquet"
        path = checked(root / relative, seal["outputs"][relative])
        if set(pl.read_parquet_schema(path)) != {"qid", "spectra", "mol_id", "molecule_id"}:
            raise ValueError(f"unexpected columns in blind query table: {path}")
        table = pl.read_parquet(path, columns=["qid", "spectra"])
        if (table.height != ROSTER_SIZE or table["qid"].n_unique() != ROSTER_SIZE
                or table["qid"].null_count() or table["spectra"].explode().null_count()):
            raise ValueError(f"incomplete physical queries: {path}")
        if not (root / lane / "spectra_store").samefile(store):
            raise ValueError(f"spectrum store differs for {lane}")
        tables.append(table)
    for name, expected in seal["store_files"].items():
        checked(store / name, expected)
    right, perm = tables
    return right, perm, store


def owner_map(right: pl.DataFrame, perm: pl.DataFrame) -> pl.DataFrame:
    """Join on physical scan lists, leaving owner IDs and donor IDs in distinct columns."""
    linked = (perm.join(right.rename({"qid": "source_qid"}), on="spectra", how="left", validate="m:1")
              .select("qid", "source_qid").sort("qid"))
    if (not right["qid"].sort().equals(perm["qid"].sort()) or linked["source_qid"].null_count()
            or linked["source_qid"].n_unique() != PERM_SOURCES
            or linked.filter(pl.col("qid") == pl.col("source_qid")).height):
        raise ValueError("NP500 perm owners no longer bind to the signed physical right bags")
    return linked


def release_inputs(tree: Path, release: Path, assets: Path) -> None:
    overlay_files = json.loads(checked(release / "casmi-release.json", RELEASE_SHA).read_text())["files"]
    asset_files = json.loads(checked(assets / "casmi-release.json", ASSETS_SHA).read_text())["files"]
    for name, expected in overlay_files.items():
        if name.endswith(".py") and name.startswith("src/"):
            checked(tree / name, expected)
        elif name.startswith("data/cache/") and Path(name).name == "lock":
            checked(release / name, expected)
            if (tree / name).is_symlink():
                raise ValueError(f"the replay cache must own its lock: {name}")
        elif name.startswith("data/"):
            bound_asset(tree, release, name, expected)
    for name, expected in asset_files.items():
        if name.startswith(("data/corpus/", "data/db/")) and name not in overlay_files:
            bound_asset(tree, assets, name, expected)
    if any((tree / "data/models" / name).exists() for name in ("critic.pt", "combined.pt")):
        raise ValueError("frozen v7-fix does not serve a critic or combined readout")


def bound_asset(tree: Path, bundle: Path, name: str, expected: dict) -> None:
    path = tree / name
    if path.stat().st_size != expected["bytes"] or not path.samefile(bundle / name):
        raise ValueError(f"frozen tree does not mount the release asset: {name}")
    if name.endswith((".txt", ".json")):
        checked(path, expected)


def coverage(by_query: pl.DataFrame, limits: dict) -> dict:
    read = by_query.filter(pl.col("omni_scored") > 0)
    unscored = 1 - read["omni_scored"].sum() / max(read["shortlisted"].sum(), 1)
    unread = 1 - read.height / max(by_query.height, 1)
    if unscored > limits["unscored_share"] or unread > limits["unread_share"]:
        raise ValueError(f"frozen Omni coverage gate failed: unscored={unscored:.6f}, unread={unread:.6f}")
    return {"queries": by_query.height, "shortlisted": by_query["shortlisted"].sum(),
            "read_queries": read.height, "scored": read["omni_scored"].sum(),
            "unscored_share": unscored, "unread_share": unread}


def save_receipt(out: Path, details: dict, names: tuple[str, ...]) -> None:
    report = {"format": FORMAT, "blind_sha256": BLIND_SHA, "release_sha256": RELEASE_SHA,
              "source": digest(Path(__file__)), **details, "outputs": {name: digest(out / name) for name in names}}
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def rank(blind: Path, tree: Path, release: Path, assets: Path, out: Path, workers: int) -> None:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("run the frozen prewriter through mlq and gpuscope")
    if Path(os.environ.get("CASMI_SRC", "")).resolve() != tree / "src" or Path.cwd() != tree:
        raise ValueError("run frozen Python with cwd set to --tree and CASMI_SRC set to its src")
    if any(os.environ.get(name) for name in ("CASMI_INVERSE_DOMAIN", "CASMI_INVERSE_CATALOGUE",
                                             "CASMI_OMNI_DOMAIN", "CASMI_FAULT", "CASMI_LEDGER")):
        raise ValueError("release replay requires the production defaults without probes or faults")
    release_inputs(tree, release, assets)
    from casmi import submit

    if Path(submit.__file__).resolve() != tree / "src/casmi/submit.py":
        raise ValueError("casmi.submit did not import the frozen release")
    right, perm, _ = blind_inputs(blind)
    owner_map(right, perm)
    stages: list[str] = []
    started = time.monotonic()
    timing = {}
    scores = None
    omni_queries = None
    ranked = None
    lift = submit.above_shortlist
    omni = submit.omni_channels
    limits = {"unscored_share": submit.OMNI_MAX_UNSCORED, "unread_share": submit.OMNI_MAX_UNREAD_QUERIES}

    def capture_lift(stage1: np.ndarray, short: np.ndarray, stage2: np.ndarray) -> np.ndarray:
        nonlocal scores
        if scores is not None or not np.isfinite(stage1).all() or not np.isfinite(stage2).all():
            raise ValueError("invalid or repeated frozen Stage 2 lift")
        packed = np.full(stage1.size, np.nan)
        packed[short] = stage2
        scores = pl.DataFrame(dict(zip(RAW, (stage1, short, packed), strict=True)))
        return lift(stage1, short, stage2)

    def capture_omni(*args, **kwargs) -> pl.DataFrame:
        nonlocal omni_queries
        channels = omni(*args, **kwargs)
        if omni_queries is not None:
            raise ValueError("repeated frozen Omni channel pass")
        omni_queries = channels.group_by("qid").agg(shortlisted=pl.len(), omni_scored=pl.col("omni_total").count())
        return channels

    def capture_stage(frame, level, *_args) -> None:
        nonlocal ranked
        stages.append(level)
        timing[level] = time.monotonic() - started
        if level == "stage2":
            ranked = frame.select(RANKING)

    def fail_on_fallback(level: str, error: Exception) -> None:
        raise RuntimeError(f"frozen prewriter fell back in {level}") from error

    def check_final(frame, *_args) -> None:
        if ranked is None or not frame.select(RANKING).equals(ranked):
            raise ValueError("frozen prewriter final ranking differs from the captured Stage 2 result")

    def need_entropy_index(*_args) -> None:
        raise ValueError("mounted release entropy index does not match the frozen reference mask")

    submit.above_shortlist = capture_lift
    submit.omni_channels = capture_omni
    submit.fell_back = fail_on_fallback
    submit.interim = capture_stage
    submit.top_answers = check_final
    submit.write_submission = lambda *_args: None
    submit.read_queries = lambda _path: right
    submit.build_index = need_entropy_index

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".np500-rank-", dir=out.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        work = Path(tmp) / "work"
        work.mkdir()
        (work / "analog_index").symlink_to(tree / "data/analog_reference", target_is_directory=True)
        # Interim and final CSV hooks above keep this process on the prewriter boundary.
        sys.argv = [sys.argv[0], "--mode", "ranker", "--test", str(blind / "right"), "--workers", str(workers),
                    "--work", str(work), "--out", str(Path(tmp) / "unused.csv")]
        submit.main()
        if tuple(stages) != STAGES or ranked is None or scores is None or omni_queries is None:
            raise ValueError(f"expected all frozen stages through Stage 2, reached {stages}")
        if (ranked.height != scores.height or not ranked["qid"].is_sorted()
                or not ranked["qid"].unique().sort().equals(right["qid"].sort())):
            raise ValueError("frozen Stage 2 did not preserve complete NP500 query blocks")
        short = scores["short"].to_numpy()
        if not np.array_equal(lift(scores["stage1"].to_numpy(), short, scores["stage2"].to_numpy()[short]),
                              ranked["score"].to_numpy()):
            raise ValueError("captured raw scores do not reconstruct the frozen ranking")
        omni_queries = omni_queries.sort("qid")
        if not omni_queries["qid"].equals(right["qid"].sort()) or omni_queries["shortlisted"].sum() != int(short.sum()):
            raise ValueError("frozen Omni coverage does not match the Stage 2 shortlist")
        ranked.write_parquet(stage / "ranked.parquet")
        scores.write_parquet(stage / "raw-scores.parquet")
        omni_queries.write_parquet(stage / "omni-coverage.parquet")
        save_receipt(stage, {"lane": "right", "rows": ranked.height, "queries": right.height, "stages": stages,
                             "elapsed_stage_seconds": timing, "omni_limits": limits,
                             "omni_coverage": coverage(omni_queries, limits), "assets_sha256": ASSETS_SHA},
                     ("ranked.parquet", "raw-scores.parquet", "omni-coverage.parquet"))
        stage.rename(out)


def lifted(scores: pl.DataFrame) -> np.ndarray:
    """Frozen v7-fix above_shortlist, including both shifts and the lane-wide bound."""
    first = scores["stage1"].to_numpy()
    short = scores["short"].to_numpy()
    second = scores["stage2"].to_numpy()[short]
    shift = 2 * max(float(np.abs(first).max()), float(np.abs(second).max())) + 1
    out = first - shift
    out[short] = second + shift
    return out


def rekey(blind: Path, replay: Path, out: Path) -> None:
    right, perm, _ = blind_inputs(blind)
    owners = owner_map(right, perm)
    stamp = replay / "manifest.json"
    report = json.loads(stamp.read_text())
    if (report["format"] != FORMAT or report["lane"] != "right" or tuple(report["stages"]) != STAGES
            or report["blind_sha256"] != BLIND_SHA or report["release_sha256"] != RELEASE_SHA
            or report["source"] != digest(Path(__file__))):
        raise ValueError("expected the completed frozen prewriter replay on NP500 right")
    paths = {name: checked(replay / name, expected) for name, expected in report["outputs"].items()}
    ranked = pl.read_parquet(paths["ranked.parquet"])
    raw = pl.read_parquet(paths["raw-scores.parquet"])
    if not np.array_equal(lifted(raw), ranked["score"].to_numpy()):
        raise ValueError("sealed raw scores do not reproduce frozen right scores exactly")
    blocks = ranked.drop("score").hstack(raw).rename({"qid": "source_qid"})
    expanded = owners.join(blocks, on="source_qid", maintain_order="left_right")
    del blocks, ranked, raw
    if not expanded["qid"].is_sorted() or not expanded["qid"].unique().sort().equals(owners["qid"]):
        raise ValueError("permuted owner coverage or candidate block order changed")
    channels = pl.read_parquet(paths["omni-coverage.parquet"]).rename({"qid": "source_qid"})
    omni = owners.join(channels, on="source_qid", how="left", validate="m:1", maintain_order="left")
    if omni["shortlisted"].null_count() or omni["shortlisted"].sum() != expanded["short"].sum():
        raise ValueError("permuted Omni coverage does not match the expanded shortlist")
    perm_coverage = coverage(omni, report["omni_limits"])
    ranked = expanded.with_columns(score=pl.Series(lifted(expanded))).select(RANKING)
    del expanded
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".np500-perm-", dir=out.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        ranked.write_parquet(stage / "ranked.parquet")
        owners.write_parquet(stage / "source-owners.parquet")
        omni.write_parquet(stage / "omni-coverage.parquet")
        save_receipt(stage, {"lane": "perm", "rows": ranked.height, "queries": owners.height,
                             "physical_right_sources": owners["source_qid"].n_unique(), "right_replay": digest(stamp),
                             "omni_coverage": perm_coverage},
                     ("ranked.parquet", "source-owners.parquet", "omni-coverage.parquet"))
        stage.rename(out)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    rank_cli = modes.add_parser("rank", help="run the frozen prewriter on NP500 right")
    rank_cli.add_argument("--tree", type=Path, required=True, help="writable isolated frozen tree; also the cwd")
    rank_cli.add_argument("--release", type=Path, required=True)
    rank_cli.add_argument("--assets", type=Path, required=True)
    rank_cli.add_argument("--workers", type=int, required=True)
    rekey_cli = modes.add_parser("rekey", help="bind right scores to the official perm owners")
    rekey_cli.add_argument("--replay", type=Path, required=True)
    for mode in (rank_cli, rekey_cli):
        mode.add_argument("--blind", type=Path, required=True)
        mode.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out, blind = args.out.resolve(), args.blind.resolve(strict=True)
    if out.exists():
        raise FileExistsError(out)
    if args.command == "rank":
        rank(blind, args.tree.resolve(strict=True), args.release.resolve(strict=True), args.assets.resolve(strict=True),
             out, args.workers)
    else:
        rekey(blind, args.replay.resolve(strict=True), out)


if __name__ == "__main__":
    main()
