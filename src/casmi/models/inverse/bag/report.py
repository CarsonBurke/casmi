"""Judge runs of one held-out fold together: per cell and mixed RR@25 with paired cluster-bootstrap contrasts against a
base run, formula not supplied (`rr_j`) and supplied (`rr_jf`), and each run's stage 1 alone (`rr_s1`, `rr_s1f`).

    uv run python -m casmi.models.inverse.bag.report --held 0 --base control_a-f0 full-f0 no_bits-f0 ...
"""

from __future__ import annotations

import argparse
import json

import polars as pl

from casmi.pipeline.crossfit import judge, roster

from .train import RUNS

COLUMNS = {"formula not supplied": "rr_j", "formula supplied": "rr_jf", "stage 1, not supplied": "rr_s1",
           "stage 1, supplied": "rr_s1f"}


def report(held: int, base: str, runs: list[str]) -> dict:
    t = roster.judged(roster.load()).filter(pl.col("fold") == held)
    t = t.with_columns(roster.cell(t)).sort("bag")
    names = [base, *[r for r in runs if r != base]]
    judged = {r: pl.read_parquet(RUNS / r / f"judged_f{held}.parquet").sort("bag") for r in names}
    for r, j in judged.items():
        assert j["bag"].to_list() == t["bag"].to_list(), f"{r} judged other bags"
    cells = t["cell"].to_numpy()
    present = set(cells.tolist())
    raw_mixtures = {"np80_abs25": judge.mixture(0.25, 0.8), "np50_abs25": judge.mixture(0.25, 0.5)}
    declared = {"absent|np|timstof": {r: 0.0 for r in names}} if "absent|np|timstof" not in present else {}
    known = present | set(declared)
    mixtures = {k: w for k, w in raw_mixtures.items() if set(w) <= known}
    out = {"held": held, "base": base, "bags": t.height}
    for label, col in COLUMNS.items():
        rr = {r: judged[r][col].to_numpy() for r in names}
        out[label] = judge.headline(t["cluster"].to_numpy(), cells, rr, mixtures, declared=declared,
                                    contrasts=tuple((r, base) for r in names[1:]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    rep = report(a.held, a.base, a.runs)
    path = RUNS / (a.out or f"report_f{a.held}.json")
    path.write_text(json.dumps(rep, indent=2) + "\n")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=400, fmt_str_lengths=200):
        for label in COLUMNS:
            print(f"## {label}")
            print(judge.table(rep[label]))
            for name, rec in rep[label]["contrasts"].items():
                print(name, {c: [round(x, 4) for x in v] for c, v in rec.items()})
    print(path)


if __name__ == "__main__":
    main()
