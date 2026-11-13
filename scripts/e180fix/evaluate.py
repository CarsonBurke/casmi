"""Fix-1 arms against W1 / W1E / A3 on the same OOF strata (expected-tie MRR@25, every arm on W1's guided pool).

Arms: data/tmp/e180fix_20261109/ranked_<arm>.parquet (Stage 2 refit with e180 in training). References (W1, W1E, A3,
RFX2) are the strata table's columns. Truth attributes from the held-out rehearsal strata table
(`data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet`): real DB membership, RDKit NP-likeness tertile.

Cells: pool x class; e180 x C2; truth PubChem-only (in PubChem, not COCONUT/LOTUS); C2 x low NP-likeness tertile;
NP members (np/pub C1/C2); np pool by class; C3 by pool. Paired differences to W1 with 90 % query-bootstrap
intervals (2000 draws). Also writes per_query.parquet (qid + each system's RR) for the judge.

    python scripts/e180fix/evaluate.py ARM [ARM ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import reciprocal_ranks

M = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(M / "scripts/heldout_rehearsal"))
from strata import tertiles  # noqa: E402  (the rehearsal's own stratum definition)
O = M / "data/tmp/e180fix_20261109"
STRATA = M / "data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet"
REF = ("W1", "W1E", "A3", "RFX2")  # the strata table's own RR columns, so references are exactly the rehearsal's


def rr(path: Path, name: str) -> pl.DataFrame:
    t = pl.read_parquet(path, columns=["qid", "is_true", "rank_score"])
    return (reciprocal_ranks(t.select("qid", "is_true", pl.col("rank_score").alias("s")), "s", ties="expected")
            .select(pl.col("qid").cast(pl.Int64), pl.col("rr").alias(name)))


def main() -> None:
    arms = sys.argv[1:]
    q = pl.read_parquet(STRATA, columns=["qid", "pool", "cls", "in_pubchem", "in_coconut", "in_lotus", "np_score", *REF])
    q = q.with_columns(pl.col("qid").cast(pl.Int64), tertiles("np_score", "np_t"),
                       member=pl.col("in_coconut") | pl.col("in_lotus"))
    for a in arms:  # absent truth (not shortlisted) scores 0, as in the strata table
        q = q.join(rr(O / f"ranked_{a}.parquet", a), on="qid", how="left").with_columns(pl.col(a).fill_null(0.0))
    q.write_parquet(O / "per_query.parquet")
    # C3 by how the truth entered the candidate list: an attach route has a seed the truth contains (a congener the
    # one-directional C3 exclusion keeps, `casmi.generate.pipeline.c3_seed_exclusions`); move/redox seeds share its
    # skeleton; "guided only" truths came from the spectrum-guided pass alone; "absent" ones are not candidates.
    truth = (pl.scan_parquet(M / "data/eval_v2g/pool.parquet").filter(pl.col("is_true"))
             .select(pl.col("qid").cast(pl.Int64), "edit_kind", "guided", "n_routes").collect(engine="streaming")
             .group_by("qid").agg(pl.col("edit_kind").drop_nulls().first(), pl.col("guided").any(), pl.col("n_routes").max()))
    q = q.join(truth, on="qid", how="left").with_columns(
        route=pl.when(pl.col("guided").is_null()).then(pl.lit("absent"))
        .when(pl.col("edit_kind").is_not_null()).then(pl.col("edit_kind"))
        .when(pl.col("guided")).then(pl.lit("guided only")).otherwise(pl.lit("database")))
    cells = {f"{p} {c}": (pl.col("pool") == p) & (pl.col("cls") == c)
             for p in ("e180", "np", "pub") for c in ("C1", "C2", "C3") if not (p == "e180" and c == "C1")}
    cells |= {"e180 x C2": (pl.col("pool") == "e180") & (pl.col("cls") == "C2"),
              "truth PubChem-only": pl.col("in_pubchem") & ~pl.col("member"),
              "C2 x PubChem-only": (pl.col("cls") == "C2") & pl.col("in_pubchem") & ~pl.col("member"),
              "C2 x low NP-likeness": (pl.col("cls") == "C2") & (pl.col("np_t") == "low"),
              "NP members np/pub C1+C2": pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C1", "C2"]) & pl.col("member"),
              "np pool (all)": pl.col("pool") == "np",
              "C3 np+pub": pl.col("pool").is_in(["np", "pub"]) & (pl.col("cls") == "C3"),
              "all": pl.lit(True)}
    # Stage 2 alone: the same cells with the truth among the candidates (every arm shares W1's pool and shortlist,
    # so the absent share is a common cap, reported in the n column's complement)
    cells |= {f"{p} {c} | truth a candidate": (pl.col("pool") == p) & (pl.col("cls") == c) & (pl.col("route") != "absent")
              for p, c in (("e180", "C2"), ("e180", "C3"), ("np", "C3"), ("pub", "C3"))}
    names = [*REF, *arms]
    out = table(q, cells, names)
    c3 = {f"C3 {p} via {r}": (pl.col("cls") == "C3") & (pl.col("pool") == p) & (pl.col("route") == r)
          for p in ("e180", "np", "pub") for r in ("absent", "database", "attach", "move", "redox", "detach", "guided only")}
    c3 = {k: f for k, f in c3.items() if q.filter(f).height >= 10}
    out += "\n\nC3 by the truth's route (cells of at least 10 queries):\n\n" + table(q, c3, names)
    (O / "cells.md").write_text(out + "\n")
    print(out)


def table(q: pl.DataFrame, cells: dict[str, pl.Expr], names: list[str]) -> str:
    """Mean RR per cell and system, and each system's paired difference to W1 with a 90 % query bootstrap."""
    rng = np.random.default_rng(0)
    lines = ["| cell | n | " + " | ".join(names) + " | " + " | ".join(f"{a} - W1 [90%]" for a in names if a != "W1") + " |",
             "|---|---|" + "---|" * (2 * len(names) - 1)]
    for label, f in cells.items():
        s = q.filter(f)
        n = s.height
        base = s["W1"].to_numpy()
        idx = rng.integers(n, size=(2000, n))
        diffs = []
        for a in names:
            if a == "W1":
                continue
            d = s[a].to_numpy() - base
            lo, hi = np.percentile(d[idx].mean(1), [5, 95])
            diffs.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {label} | {n} | " + " | ".join(f"{s[a].mean():.3f}" for a in names) + " | " + " | ".join(diffs) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
