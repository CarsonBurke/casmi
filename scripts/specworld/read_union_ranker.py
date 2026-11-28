"""Read one matched development panel or the archived NP500 SwapGuard controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, swapguard_report

PANELS = ("w1-disj", "np500", "h1", "z_np")


def read(args):
    bound = {}

    def table(name: str) -> pl.DataFrame:
        path = check_unsealed(getattr(args, name))
        before = receipt.raw_file_identity(path)
        digest = receipt.file_digest(path)
        frame = pl.read_parquet(path)
        if receipt.raw_file_identity(path) != before:
            raise ValueError(f"development tape changed during read: {name}")
        bound[name] = {"path": str(path), **digest}
        return frame

    roster, candidate = table("queries"), table("candidate")
    if args.panel == "np500-swapguard":
        report = swapguard_report(roster, candidate, table("perm"), table("matched_wrong"))
    else:
        if args.chemistry is not None and args.panel != "w1-disj":
            raise ValueError("the W1 chemistry reference applies only to the W1 development panel")
        report = paired_report(
            roster, candidate, {"active-v7": table("active_v7"), "v7-fix": table("v7_fix")},
            cohort=args.panel, rank_columns={"active-v7": "rank", "v7-fix": "rank"},
            chemistry_weights=table("chemistry") if args.chemistry is not None else None,
            board_class_mix=args.board_class_mix,
        )
    receipt.write(check_unsealed(args.out), {"panel": args.panel, "inputs": bound, "report": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panels = parser.add_subparsers(dest="panel", required=True)
    for name in (*PANELS, "np500-swapguard"):
        command = panels.add_parser(name)
        command.add_argument("--queries", type=Path, required=True)
        command.add_argument("--candidate", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "np500-swapguard":
            command.add_argument("--perm", type=Path, required=True)
            command.add_argument("--matched-wrong", type=Path, required=True)
        else:
            command.add_argument("--active-v7", type=Path, required=True)
            command.add_argument("--v7-fix", type=Path, required=True)
            command.add_argument("--chemistry", type=Path)
            command.add_argument("--board-class-mix", action="store_true")
    read(parser.parse_args())


if __name__ == "__main__":
    main()
