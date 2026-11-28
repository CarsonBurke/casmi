"""Read one matched development panel or the archived NP500 SwapGuard controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import (
    PERM_CAP,
    fixed_score_blend,
    paired_report,
    query_outcomes,
    swapguard_report,
)

PANELS = ("w1-disj", "np500", "h1", "z_np")


def raw_np500_permutation(archive: Path, right_bags: pl.DataFrame,
                          candidate: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Reuse scores only when the official raw permutation repeats exact served bags."""
    from scripts.specworld.union_spectrum_views import open_np500_archive

    archive = check_unsealed(archive)
    _, official = open_np500_archive(archive)
    columns = ["qid", "spectra"]
    raw = check_unsealed(archive / "table/queries.parquet")
    perm = check_unsealed(archive / "perm.parquet")
    if any(receipt.file_digest(path) != official["inputs"][role]
           for path, role in ((raw, "right"), (perm, "partners"))):
        raise ValueError("NP500 physical roles changed during permutation replay")
    right_bags = right_bags.select(columns).sort("qid")
    if not pl.read_parquet(raw, columns=columns).cast(right_bags.schema).sort("qid").equals(right_bags):
        raise ValueError("served right bags are not the exact raw NP500 acquisitions")
    pairs = pl.read_parquet(perm, columns=["qid", "partner"]).cast({col: right_bags.schema["qid"]
                                                                   for col in ("qid", "partner")})
    received = candidate.select(pl.col("qid").cast(right_bags.schema["qid"]).alias("partner"), "metric_key", "score")
    permuted = pairs.join(received,
                          on="partner", how="inner").drop("partner").sort("qid", "metric_key")
    if permuted["qid"].n_unique() != len(pairs):
        raise ValueError("raw NP500 permutation has one or more unscored exact donor bags")
    return permuted, official


def shuffled_bag_control(queries: pl.DataFrame, candidate: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Move complete outputs along a single label-free cycle of whole measured bags."""
    qid = queries["qid"].sort()
    if len(qid) < 2 or qid.null_count() or qid.is_duplicated().any():
        raise ValueError("the shuffled control needs distinct physical query bags")
    if candidate.join(qid.to_frame(), on="qid", how="anti").height:
        raise ValueError("an emitted score belongs to an unknown measured query")
    order = np.random.default_rng(0).permutation(len(qid))
    schedule = pl.DataFrame({"qid": qid.gather(order), "donor": qid.gather(np.roll(order, 1)).alias("donor")})
    shuffled = schedule.join(candidate.rename({"qid": "donor"}), on="donor", how="inner").drop("donor")
    outcome = query_outcomes(queries, shuffled)
    mrr = float(outcome["rr"].mean())
    return shuffled, {"queries": len(qid), "mrr25": mrr, "recall": float(outcome["found"].mean()),
                      "max_mrr25": PERM_CAP, "pass": mrr <= PERM_CAP,
                      "schedule": receipt.frame_digest(schedule.sort("qid"))}


def read(args):
    bound = {}

    def table(name: str, path: Path | None = None) -> pl.DataFrame:
        path = check_unsealed(path if path is not None else getattr(args, name))
        before = receipt.raw_file_identity(path)
        digest = receipt.file_digest(path)
        frame = pl.read_parquet(path)
        if receipt.raw_file_identity(path) != before:
            raise ValueError(f"development tape changed during read: {name}")
        bound[name] = {"path": str(path), **digest}
        return frame

    roster = table("queries")
    if args.panel == "components":
        keys = ["qid", "metric_key", "isomer_row"]
        slate = table("slate").select(keys).sort(keys)
        names = [name for name, _, _ in args.score]
        if (len(set(names)) != len(names) or len(names) < 2 or "physics" not in names
                or {"blend", "candidate"}.intersection(names)):
            raise ValueError("component read needs a Physics tape and at least one distinct comparator")
        controls = {}
        for arm, path, column in args.score:
            rows = table(f"score:{arm}", Path(path)).select(
                *keys, score=pl.col(column).cast(pl.Float64),
            ).sort(keys)
            if not rows.select(keys).equals(slate):
                raise ValueError(f"{arm}: component tape changed the exact fixed drawing slate")
            controls[arm] = rows.select("qid", "metric_key", "score")
        if "e2e" in controls:
            candidate = fixed_score_blend(controls["physics"], controls["e2e"])
            component = "equal-weight query-z Physics and E2E"
        else:
            candidate = controls.pop("physics")
            component = "physics"
        report = paired_report(roster, candidate, controls, cohort=args.cohort, draws=5000)
    elif args.panel == "np500-swapguard":
        candidate = table("candidate")
        if args.raw_archive is None:
            perm = table("perm")
        else:
            perm, bound["raw_np500_permutation"] = raw_np500_permutation(args.raw_archive, table("right_bags"), candidate)
        report = swapguard_report(roster, candidate, perm, table("matched_wrong"))
        _, report["shuffled_bags"] = shuffled_bag_control(roster, candidate)
    else:
        candidate = table("candidate")
        if args.chemistry is not None and args.panel != "w1-disj":
            raise ValueError("the W1 chemistry reference applies only to the W1 development panel")
        report = paired_report(
            roster, candidate, {"active-v7": table("active_v7"), "v7-fix": table("v7_fix")},
            cohort=args.panel, rank_columns={"active-v7": "rank", "v7-fix": "rank"},
            chemistry_weights=table("chemistry") if args.chemistry is not None else None,
            board_class_mix=args.board_class_mix,
        )
    output = {"panel": args.panel, "inputs": bound, "report": report}
    if args.panel == "components":
        output.update(cohort=args.cohort, candidate=component)
    receipt.write(check_unsealed(args.out), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panels = parser.add_subparsers(dest="panel", required=True)
    for name in (*PANELS, "np500-swapguard"):
        command = panels.add_parser(name)
        command.add_argument("--queries", type=Path, required=True)
        command.add_argument("--candidate", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "np500-swapguard":
            modes = command.add_mutually_exclusive_group(required=True)
            modes.add_argument("--perm", type=Path)
            modes.add_argument("--raw-archive", type=Path)
            command.add_argument("--right-bags", type=Path)
            command.add_argument("--matched-wrong", type=Path, required=True)
        else:
            command.add_argument("--active-v7", type=Path, required=True)
            command.add_argument("--v7-fix", type=Path, required=True)
            command.add_argument("--chemistry", type=Path)
            command.add_argument("--board-class-mix", action="store_true")
    components = panels.add_parser("components")
    components.add_argument("--cohort", required=True, choices=PANELS)
    components.add_argument("--queries", required=True, type=Path)
    components.add_argument("--slate", required=True, type=Path)
    components.add_argument("--score", action="append", required=True, nargs=3, metavar=("ARM", "TAPE", "COLUMN"))
    components.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if (args.panel == "np500-swapguard" and (args.raw_archive is None) != (args.right_bags is None)):
        parser.error("the raw NP500 archive requires the exact served right bags")
    read(args)


if __name__ == "__main__":
    main()
