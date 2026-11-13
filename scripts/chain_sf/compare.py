"""sf_lists_a through W1's chain: paired readouts (pre-registration A, ABLATIONS.md 2026-11-09).

Per query expected-tie RR@25 mixed with the NP-cleared list (share NON_NP_SHARE), read exactly as
`scripts/weight_space/domain_e2e/compare.py` does: per pool unweighted with a within-pool query bootstrap (90 %),
headline (`wh`), LB mix, weighted and unweighted (pool, cls) cells.

    python -m scripts.chain_sf.compare repro
        W1's stored Stage 1 / Stage 2 through this reader, against the numbers W1's own validation printed
        (data/tmp/v10_g/val.log: midrank ties, the historical definition). Both tie definitions are printed.
    python -m scripts.chain_sf.compare pairs NAME=ARM:CTL [NAME=ARM:CTL ...] --out compare.json
        (main src; CPU, ~10 GB)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import NON_NP_SHARE
from casmi.metric import MAX_RANK
from casmi.studies import poe
from scripts.weight_space.domain_e2e.compare import pooled, query_rr, reads

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/tmp/chain_sf_20261109"
E = ROOT / "data/eval_v2g"
W1_S1, W1_S2 = E / "ranked_v3_frag_hn_nosid.parquet", E / "ranked_v3frag_g_s2.parquet"
# data/tmp/v10_g/val.log, "cells (rank_score)" column mrr and the obscurity-1 headline of W1's production fit.
W1_VAL = {"np/C1": 0.917219, "np/C2": 0.811763, "np/C3": 0.44909, "pub/C1": 0.75978, "pub/C2": 0.724954,
          "pub/C3": 0.317424, "headline": 0.541477}


def queries() -> pl.DataFrame:
    return (pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
            .join(pl.read_parquet(poe.FOLDS), on="qid", how="inner").sort("qid"))


def midrank_rr(path: Path, qids: np.ndarray) -> np.ndarray:
    """`casmi.eval.report.reciprocal_ranks` per query (ties count half; 0 beyond rank 25 or without a truth row)."""
    t = pl.scan_parquet(path).select("qid", "is_true", "rank_score", "rank_score_non_np")
    out = {}
    for col in ("rank_score", "rank_score_non_np"):
        best = t.filter("is_true").group_by("qid").agg(b=pl.col(col).max())
        rank = (t.filter(~pl.col("is_true")).join(best, on="qid").group_by("qid")
                .agg(rank=1 + (pl.col(col) > pl.col("b")).sum() + 0.5 * (pl.col(col) == pl.col("b")).sum()))
        j = (pl.DataFrame({"qid": qids}).join(best.collect(), on="qid", how="left")
             .join(rank.collect(), on="qid", how="left"))
        r = j["rank"].fill_null(1.0).to_numpy()  # a truth without any negative is rank 1
        out[col] = np.where(j["b"].is_not_null().to_numpy() & (r <= MAX_RANK), 1.0 / r, 0.0)
    return (1 - NON_NP_SHARE) * out["rank_score"] + NON_NP_SHARE * out["rank_score_non_np"]


def cells(q: pl.DataFrame, rr: np.ndarray) -> dict:
    g = (q.with_columns(rr=rr, cell=pl.col("pool") + "/" + pl.col("cls")).group_by("cell")
         .agg(n=pl.len(), mrr=pl.col("rr").mean()).sort("cell"))
    return {c: {"n": n, "mrr": m} for c, n, m in g.iter_rows()}


def repro() -> None:
    q = queries()
    qids, wh = q["qid"].to_numpy(), q["wh"].to_numpy()
    res = {}
    for name, path in (("stage1", W1_S1), ("stage2", W1_S2)):
        exp, mid = query_rr(path, qids), midrank_rr(path, qids)
        res[name] = {"expected_tie": {"headline": float(wh @ exp), "cells": cells(q, exp)},
                     "midrank": {"headline": float(wh @ mid), "cells": cells(q, mid)},
                     "pools_expected_tie": {p: float(exp[(q["pool"] == p).to_numpy()].mean()) for p in ("np", "pub", "e180")}}
        np.save(D / f"rr_w1_{name}.npy", exp)
    mid = res["stage2"]["midrank"]
    # val.log's pub/C2 has 779 queries: one has no pool rows (absent from the fold map; it scores 0 there).
    n_val = {"pub/C2": 779}
    dev = {k: (mid["headline"] if k == "headline" else mid["cells"][k]["mrr"] * mid["cells"][k]["n"] / n_val.get(k, mid["cells"][k]["n"])) - v
           for k, v in W1_VAL.items()}
    res["stage2_midrank_minus_val_log"] = dev
    (D / "checks").mkdir(parents=True, exist_ok=True)
    (D / "checks/eval_repro.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    worst = max(abs(v) for v in dev.values())
    print(f"max |this reader (midrank) - W1 val.log| over 6 cells and the headline: {worst:.2e}")
    assert worst < 5e-6, "this reader does not reproduce W1's validation numbers"


def pairs(specs: list[str], out: Path) -> None:
    q = queries()
    qids = q["qid"].to_numpy()
    rng = np.random.default_rng(0)
    res, cache = {}, {}

    def rr(path: str) -> np.ndarray:
        if path not in cache:
            cache[path] = query_rr(Path(path), qids)
        return cache[path]

    for spec in specs:
        name, files = spec.split("=", 1)
        a, c = files.split(":")
        arm, ctl = rr(a), rr(c)
        res[name] = {"arm_file": a, "ctl_file": c, "pools_unweighted": pooled(q, arm, ctl, rng)} | reads(q, arm, ctl)
        np.save(out.with_name(f"rr_{name}_arm.npy"), arm)
        np.save(out.with_name(f"rr_{name}_ctl.npy"), ctl)
    out.write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        print(name, "headline", round(r["headline"]["ref_headline"], 4), "->", round(r["headline"]["headline"], 4),
              [round(x, 4) for x in r["headline"]["delta_ci90"]],
              "| LB-mix d", round(r["lb_mix"]["delta"], 4), [round(x, 4) for x in r["lb_mix"]["delta_ci90"]],
              "|", {p: (round(v["delta"], 4), [round(x, 4) for x in v["ci90"]]) for p, v in r["pools_unweighted"].items()})
        print("  cells (unweighted):", {k: round(v["delta"], 4) for k, v in r["cells_unweighted"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("repro")
    p = sub.add_parser("pairs")
    p.add_argument("specs", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repro() if a.cmd == "repro" else pairs(a.specs, a.out)
