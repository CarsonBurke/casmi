"""Spectrum-consistent edit admission (P7): drop generated candidates whose attached group the spectrum never loses.

A generated candidate is a database seed with a group attached, detached, moved or a bond oxidised/reduced
(`casmi.generate.edits`). Glycosides, esters, sulfates and prenyl ethers lose the attached group in MS/MS
(hexose 162.05, SO3 79.96, ketene 42.01, ...), so a candidate made by attaching such a group predicts that
neutral loss. Admission: a candidate stays if it is in a structure database, or if at least one of its
generation routes (`data/eval_v2/generated.parquet`, `data/eval_v2g/guided.parquet`) is not an attach of a
LOSSY group, or if that group's loss is observed in one of its query's spectra (from the precursor, or between
two peaks; within TOL Da). Peaks are the cached query peak descriptors of A3's forward dump.

Readout on A3's frozen shortlist and out-of-fold stage-2 scores (no refit, so features computed relative to
the list do not re-equilibrate): rejected rows rank below every admitted row; a query whose truths are all
rejected scores 0. Headline RR and a paired, cell-stratified bootstrap against A3 (`casmi.studies.poe`),
plus what is rejected.

A soft form, the share of a generated-only row's lossy-attach routes whose loss is seen (null for other rows),
is written for `casmi.studies.poe --extra`.

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.p7 [--tol 0.01] [--no-pairs]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.poe import FOLDS, QUERIES, SHORT, Lists, a3_rr, readout

ROOT = Path(__file__).resolve().parents[3]
PEAKS = ROOT / "data/tmp/w2_p1_20261022/peaks/fwd_v2_union"
ROUTES = [ROOT / "data/eval_v2/generated.parquet", ROOT / "data/eval_v2g/guided.parquet"]
DB = ["in_pubchem", "in_coconut", "in_lotus"]
MONO = {"C": 12.0, "H": 1.00782503207, "O": 15.99491461956, "S": 31.97207100}
# Neutral losses an attached group predicts (its delta formula; prenyl also as isobutene).
LOSSY = {"acetyl": ["C2H2O"], "malonyl": ["C3H2O3"], "prenyl": ["C5H8", "C4H8"], "hexose": ["C6H10O5"],
         "deoxyhexose": ["C6H10O4"], "pentose": ["C5H8O4"], "glucuronide": ["C6H8O6"], "sulfate": ["SO3"],
         "galloyl": ["C7H4O4"], "coumaroyl": ["C9H6O2"], "caffeoyl": ["C9H6O3"]}


def mass(formula: str) -> float:
    return sum(MONO[e] * int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


def observed_losses(tol: float, pairs: bool) -> pl.DataFrame:
    """(qid, group) for every LOSSY group whose loss some spectrum of the query shows."""
    q = pl.read_parquet(PEAKS / "queries.parquet")
    desc, w = np.load(PEAKS / "desc.npy"), np.load(PEAKS / "w.npy")
    losses = {g: np.array([mass(f) for f in fs]) for g, fs in LOSSY.items()}
    rows = []
    for qid, off, n in q.select("qid", "peak_off", "n_peaks").iter_rows():
        nl = desc[off:off + n, 1].astype(np.float64) * 100.0  # precursor - m/z
        # Spectrum ends: the weights of each spectrum sum to one.
        k = np.floor(np.cumsum(w[off:off + n], dtype=np.float64) + 1e-6)
        ends = np.flatnonzero(np.diff(np.r_[0.0, k]) > 0) + 1
        assert len(ends) == round(k[-1]) and ends[-1] == n
        found = set()
        for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
            x = nl[a:b]
            # Losses from the precursor and between two peaks of the same spectrum.
            diffs = np.concatenate([x, np.abs(x[:, None] - x[None, :])[np.triu_indices(b - a, 1)]]) if pairs else x
            found |= {g for g, m in losses.items() if (np.abs(diffs[:, None] - m[None, :]) <= tol).any()}
        rows += [(qid, g) for g in found]
    return pl.DataFrame(rows, schema={"qid": pl.UInt32, "group": pl.Utf8}, orient="row")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--pairs", action=argparse.BooleanOptionalAction, default=True,
                    help="also count losses between two peaks, not only from the precursor")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/p7_20261106")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t = pl.read_parquet(SHORT).sort("qid", "ik14")
    q = (pl.read_parquet(QUERIES).with_columns(pl.col("wh").fill_null(0.0))
         .join(pl.read_parquet(FOLDS), on="qid", how="inner").sort("qid"))
    keys = t.select("qid", "ik14").lazy()
    routes = pl.concat([pl.scan_parquet(p).select(pl.col("qid").cast(pl.UInt32), "ik14", "edit_name")
                        .join(keys, on=["qid", "ik14"], how="semi") for p in ROUTES]).collect()
    seen = observed_losses(args.tol, args.pairs)
    parts = routes["edit_name"].str.split_exact(":", 1).struct.rename_fields(["op", "group"]).struct.unnest()
    routes = pl.concat([routes, parts], how="horizontal").join(seen.with_columns(seen_loss=pl.lit(True)),
                                                                on=["qid", "group"], how="left")
    lossy = (pl.col("op") == "attach") & pl.col("group").is_in(list(LOSSY))
    route_ok = ~lossy | pl.col("seen_loss").fill_null(False)
    by_row = routes.group_by("qid", "ik14").agg(admitted=route_ok.any(), groups=pl.col("group").filter(lossy).unique())
    t = (t.join(by_row, on=["qid", "ik14"], how="left")
         .with_columns(in_db=pl.any_horizontal(pl.col(c).fill_null(False) for c in DB))
         .with_columns(reject=~pl.col("in_db") & pl.col("admitted").is_not_null() & ~pl.col("admitted")))

    full = Lists(t["qid"].to_numpy(), t["is_true"].to_numpy(), q["qid"].to_numpy())
    ref = a3_rr(t, full)
    low = -1e30
    f = t.with_columns(pl.when("reject").then(low).otherwise(c).alias(c) for c in ("rank_score", "rank_score_non_np"))
    rr = a3_rr(f, full)
    lost = t.group_by("qid").agg(gone=(pl.col("is_true") & ~pl.col("reject")).sum() == 0, has=pl.col("is_true").any())
    lost = q.select("qid").join(lost, on="qid", how="left")
    rr[(lost["gone"] & lost["has"]).fill_null(False).to_numpy()] = 0.0
    res = readout(q, rr, ref)

    rej = t.filter("reject")
    # Discrimination: among candidates whose every route is a lossy attach, how often is the loss seen?
    la = (routes.filter(lossy).group_by("qid", "ik14").agg(seen=pl.col("seen_loss").fill_null(False).any())
          .join(t.filter(~pl.col("in_db")).select("qid", "ik14", "is_true", "reject"), on=["qid", "ik14"]))
    disc = la.group_by("is_true").agg(n=pl.len(), seen=pl.col("seen").mean()).sort("is_true")
    summary = {
        "tol": args.tol,
        "rows": t.height, "generated_or_guided_rows": int(t["admitted"].is_not_null().sum()),
        "rejected_rows": rej.height, "rejected_truth_rows": int(rej["is_true"].sum()),
        "queries_losing_all_truths": int((lost["gone"] & lost["has"]).fill_null(False).sum()),
        "rejected_by_group": dict(rej.explode("groups").group_by("groups").len().sort("len", descending=True).iter_rows()),
        "observed_loss_queries": dict(seen.group_by("group").len().iter_rows()),
        "lossy_attach_seen_rate": {str(k): {"n": n, "seen": v} for k, n, v in disc.iter_rows()},
        "headline": res["headline"], "a3": res["ref_headline"], "delta": res["delta"], "delta_ci90": res["delta_ci90"],
        "p_gt0": res["p_gt0"], "cells": res["cells"],
    }
    tag = f"tol{args.tol:g}{'' if args.pairs else '_prec'}"
    # The soft form for the ranker: the share of a generated-only row's lossy-attach routes whose loss is seen.
    soft = f"p7_seen_{'pair' if args.pairs else 'prec'}"
    (routes.filter(lossy).group_by("qid", "ik14").agg(pl.col("seen_loss").fill_null(False).mean().alias(soft))
     .join(t.filter(~pl.col("in_db")).select("qid", "ik14"), on=["qid", "ik14"])
     .write_parquet(args.out / f"p7_{tag}.parquet"))
    (args.out / f"p7_{tag}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=1, default=str))
    for c, v in res["cells"].items():
        print(f"   {c:8s} mass {v['mass']:.3f} P7 {v['arm']:.4f} A3 {v['ref']:.4f} {v['delta']:+.4f}")


if __name__ == "__main__":
    main()
