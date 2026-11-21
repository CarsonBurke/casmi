"""Size novelty probes: .510's answers only where a runtime novelty gate g is low, or only its far answers.

g, as the notebook can compute it without new models: the median, over a query's first 10 issued .510 answers, of
each answer's Tanimoto to its nearest training-corpus structure with a different key. That is
`casmi.eval.coverage.library_coverage`, the same function as the truth's band `nn_lib`, against the corpus the
assets already ship (`corpus/structures.parquet`, 274,194 structures). The served stack's own issued list stands in
for judge's kin2 + 2 * inverse top 10.

On eval (2,749 queries, the exact .510 lists from Astra's roster) this reports how g tracks the truth's band
(Spearman with nn_lib, by pool), the gate's size and the .510 credit inside it per band, and the probe's prediction,
SD and separation when the board's far-truth share (nn_lib < .4) is eval-like, .10, .20 or .30. Eval's pub mix stands
in for everything else, reweighted between the far and near strata.

Beside the query mask it sizes the row mask on the same function: every answer whose own coverage is at or above the
threshold becomes a placeholder. A matching answer is the truth, so its coverage is the truth's nn_lib and the probe
reads the board's far-truth credit exactly (f * RR_far), with no leak from near truths.

    python scripts/kaggle/novelty_probe.py [--workers 6] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi.eval.coverage import library_coverage

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ROSTER = DATA / "tmp/toys_20261119/astra/challenge_native_sim/binding"
N_BOARD = 133
TOP = 10
FAR = 0.4
GATES = (0.4, 0.5)
FAR_SHARES = (None, 0.10, 0.20, 0.30)  # None: eval's pub share


def gate_values(workers: int) -> pl.DataFrame:
    keys = ["qid", "source", "ik14", "metric_key"]
    roster = pl.read_parquet(ROSTER / "roster_base.parquet", columns=[*keys, "old_rank"])
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet", columns=[*keys, "issued_smiles"])
    top = (roster.filter(pl.col("old_rank") <= TOP)
           .join(rows, on=keys, how="left", validate="1:1"))
    assert top["issued_smiles"].null_count() == 0
    unique = top.select("ik14", "issued_smiles").unique("ik14")
    nn = library_coverage(unique["issued_smiles"].to_list(), unique["ik14"].to_list(), workers)
    return (top.join(unique.select("ik14", nn=pl.Series(nn)), on="ik14")
            .group_by("qid").agg(g=pl.col("nn").median(), answers=pl.len()))


def gate_column(kind: str) -> str:
    """A query mask gates on g; a row mask keeps the truth exactly when its own coverage is below the threshold."""
    return "g" if kind == "query" else "nn_lib"


def board(x: pl.DataFrame, f: float | None, gate: float, kind: str) -> dict:
    """The probe on a board with far-truth share f (pub mix within each stratum): mean, per-query SD / sqrt(133).
    kind: "query" gates on g, "row" on the truth's own coverage."""
    far = x["nn_lib"].to_numpy() < FAR
    kept = x[gate_column(kind)].to_numpy() < gate
    v = x["rr510"].to_numpy() * kept
    share = far.mean() if f is None else f
    w = np.where(far, share / far.sum(), (1 - share) / (~far).sum())
    mean = float(w @ v)
    return {"far_share": float(share), "probe": mean, "sd": float(np.sqrt(w @ v**2 - mean**2) / np.sqrt(N_BOARD)),
            "gated_share": float(w @ kept), "rr510": float(w @ x["rr510"].to_numpy())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/population/novelty_probe.json")
    args = ap.parse_args()
    queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls", "nn_lib"])
    rr = pl.read_parquet(ROSTER / "joint_incumbents_2750/queried.parquet", columns=["qid", "rr510"])
    df = (gate_values(args.workers).join(queries, on="qid", validate="1:1")
          .join(rr.with_columns(pl.col("qid").cast(queries["qid"].dtype)), on="qid", validate="1:1"))
    tracking = {pool: float(spearmanr(x["g"], x["nn_lib"]).statistic)
                for pool, x in [("all", df), *((p, df.filter(pl.col("pool") == p)) for p in ("pub", "np", "e180"))]}
    bands = (df.with_columns(band=pl.col("nn_lib").cut([0.4, 0.5, 0.6, 0.7]))
             .group_by("band").agg(n=pl.len(), rr510=pl.col("rr510").mean(),
                                   **{f"gated_{t}": (pl.col("g") < t).mean() for t in GATES})
             .sort("band"))
    pub = df.filter(pl.col("pool") == "pub")
    probes = {}
    for kind, gate in ((k, t) for k in ("query", "row") for t in GATES):
        hyps = [board(pub, f, gate, kind) for f in FAR_SHARES]
        sep = {f"{a['far_share']:.3f}-{b['far_share']:.3f}": abs(a["probe"] - b["probe"]) / np.hypot(a["sd"], b["sd"])
               for a, b in combinations(hyps, 2)}
        far, near = pub.filter(pl.col("nn_lib") < FAR), pub.filter(pl.col("nn_lib") >= FAR)
        probes[f"{kind}_{gate}"] = {"hypotheses": hyps, "separation_z": sep,
                             "far_truths_gated": float((far[gate_column(kind)] < gate).mean()),
                             "near_truths_gated": float((near[gate_column(kind)] < gate).mean())}
    out = {"tracking_spearman_g_vs_nn_lib": tracking,
           "bands": bands.with_columns(pl.col("band").cast(pl.String)).to_dicts(),
           "probes_pub_mix": probes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    df.write_parquet(args.out.with_suffix(".parquet"))
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
