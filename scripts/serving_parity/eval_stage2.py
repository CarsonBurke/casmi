"""CPU: OOF rule vs serving rule for a Stage-2 LightGBM on its eval shortlist (run with W1TREE=1).

Rebuilds the Stage-2 rows exactly as `casmi.rank --rerank` did for the fit (same pool, Stage-1 table, score
tables, shortlist and query folds), then scores every shortlisted row with each fold booster under two
`fwd_readout` inputs: the stored OOF one (each query's held-out readout head; what the boosters trained on)
and the five-head mean (`mean5` from eval_readout_heads.py; what serving computes). Rows of member-truth
queries are also scored with their truths' NP annotations cleared (`rank_score_non_np`, as in the fit).
Checks the OOF reconstruction against the fit's saved `rank_score`/`rank_score_non_np`.

Writes <out>.parquet: per row qid, ik14, is_true, fold, member, then for readout r in {oof, mean5} and
booster b in {0..4}: `{r}_b{b}` (as is) and `{r}_b{b}_clr` (cleared; equal where clearing changes nothing).
Writes <out>.json: reconstruction check and the fwd_readout feature-shift statistics (oof vs mean5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.rank import (KEYS, aligned, clear_np, feature_blocks, load_scores, member_truth_queries,
                        np_features, query_folds, read_pool, read_rows, stage2_shortlist)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--rerank", type=Path, required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--readout-heads", type=Path, required=True, help="eval_readout_heads.py output")
    ap.add_argument("--boosters", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True, help="the fit's ranked table (rank_score, rank_score_non_np)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    t0 = time.monotonic()


    def log(msg):
        print(f"[{time.monotonic() - t0:6.0f}s] {msg}", flush=True)


    full, short = stage2_shortlist(args.pool, args.rerank, 500)
    rows = np.flatnonzero(short)
    cands = read_pool(args.pool, rows=rows)
    for spec in args.scores:
        cands = aligned(cands, load_scores(spec, full.select(KEYS), rows))
    log(f"shortlist {cands.height} rows, {cands['qid'].n_unique()} queries")
    heads = pl.read_parquet(args.readout_heads, columns=[*KEYS, "mean5", "oof_re"])
    cands = cands.join(heads, on=KEYS, how="left", maintain_order="left")
    assert cands["qid"].is_sorted()
    # The stored OOF readout (in cands as fwd_readout) and the recomputed held-out head must agree.
    d = (cands["fwd_readout"] - cands["oof_re"]).abs()
    report = {"rows": cands.height, "readout_oof_re_maxabs": float(d.max() or 0.0),
              "readout_null_mismatch": int((cands["fwd_readout"].is_null() != cands["oof_re"].is_null()).sum())}

    boosters = [lgb.Booster(model_file=str(f)) for f in sorted(args.boosters.glob("fold*.txt"))]
    assert len(boosters) == 5
    names = boosters[0].feature_name()
    uq, qi = np.unique(cands["qid"].to_numpy(), return_inverse=True)
    fold = query_folds(len(uq), 5)[qi]
    member = np.isin(uq, member_truth_queries(cands))
    cleared = [n for n in np_features(cands) if n in names]
    ro_feats = [n for n in names if n.startswith("fwd_readout")]
    out = cands.select(*KEYS, "is_true").with_columns(fold=pl.Series(fold), member=pl.Series(member[qi]))
    shift = {}
    for variant in ("oof", "mean5"):
        src = cands if variant == "oof" else cands.with_columns(pl.col("mean5").cast(pl.Float32).alias("fwd_readout"))
        src = src.drop("mean5", "oof_re")
        x = np.empty((src.height, len(names)), np.float32)
        clr_rows, clr_x = [], []
        for r, block, m in feature_blocks(src, names):
            x[r] = m
            mc = m.copy()
            changed = clear_np(block, mc, member[qi[r]], names, cleared)
            if len(changed):
                clr_rows.append(r[changed])
                clr_x.append(mc[changed])
        clr_rows = np.concatenate(clr_rows)
        clr_x = np.concatenate(clr_x)
        log(f"{variant}: features built; {len(clr_rows)} rows change when cleared")
        if variant == "oof":
            x_oof = x[:, [names.index(n) for n in ro_feats]].copy()
        else:
            x_m = x[:, [names.index(n) for n in ro_feats]]
            truth = cands["is_true"].to_numpy()
            for j, n in enumerate(ro_feats):
                a, b = x_oof[:, j], x_m[:, j]
                ok = np.isfinite(a) & np.isfinite(b)
                dd = b[ok] - a[ok]
                shift[n] = {"n": int(ok.sum()), "median_abs_diff": float(np.median(np.abs(dd))),
                            "p90_abs_diff": float(np.quantile(np.abs(dd), .9)), "max_abs_diff": float(np.abs(dd).max()),
                            "mean_diff": float(dd.mean()),
                            "oof_q": [float(v) for v in np.quantile(a[ok], [.05, .25, .5, .75, .95])],
                            "mean5_q": [float(v) for v in np.quantile(b[ok], [.05, .25, .5, .75, .95])],
                            "truth_oof_q": [float(v) for v in np.quantile(a[ok & truth], [.05, .25, .5, .75, .95])],
                            "truth_mean5_q": [float(v) for v in np.quantile(b[ok & truth], [.05, .25, .5, .75, .95])],
                            "nonzero_oof": float((a[ok] != 0).mean()), "nonzero_mean5": float((b[ok] != 0).mean())}
        for f, b in enumerate(boosters):
            s = b.predict(x, num_threads=args.threads)
            sc = s.copy()
            sc[clr_rows] = b.predict(clr_x, num_threads=args.threads)
            out = out.with_columns(pl.Series(f"{variant}_b{f}", s), pl.Series(f"{variant}_b{f}_clr", sc))
            log(f"{variant} booster {f} scored")
        del x

    # Reconstruction check: held-out booster on OOF readout vs the fit's saved scores (lifted by a constant).
    fit = read_rows(args.fit, ["rank_score", "rank_score_non_np"], rows)
    oof = np.choose(fold, [out[f"oof_b{f}"].to_numpy() for f in range(5)])
    oof_clr = np.choose(fold, [out[f"oof_b{f}_clr"].to_numpy() for f in range(5)])
    for name, mine, saved in (("rank_score", oof, fit["rank_score"].to_numpy()),
                              ("rank_score_non_np", oof_clr, fit["rank_score_non_np"].to_numpy())):
        lift = saved - mine
        report[f"{name}_lift_range"] = float(lift.max() - lift.min())
        report[f"{name}_lift_relative"] = float((lift.max() - lift.min()) / max(1.0, abs(float(lift.mean()))))
    report["fwd_readout_feature_shift"] = shift
    report["seconds"] = time.monotonic() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out.with_suffix(".parquet"))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    log(json.dumps({k: v for k, v in report.items() if k != "fwd_readout_feature_shift"}))


if __name__ == "__main__":
    main()
