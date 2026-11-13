"""CPU: fold-mean (serving) vs single-member (OOF-style) Stage-2 scoring on the visible panels (A3 overlay tree).

On the served Stage-2 rows of `panel` and `panel_masked`, scores the A3 Stage-2 LightGBM as
  serving      served readout (5-head mean) and the 5-booster mean (reproduces panel.json's a3_lgbm),
  b{f}         served readout, booster f alone,
  h{f}b{f}     readout head f alone (centered per query, visible_neural.py bf16 readout_heads) and booster f:
               the held-out-member rule the boosters were trained and evaluated with,
  h{f}mean     readout head f, the 5-booster mean,
  hmean_rerun  the rerun's own 5-head mean with the 5-booster mean (rerun consistency).
Reports visible MRR@25 (no tautomer dedupe, as panel.json), top-1 changes vs serving, and the
fwd_readout feature shift (served vs single head) on the same rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.chem import metric_key
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import KEYS, above_shortlist, features

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--boosters", type=Path, required=True)
    args = ap.parse_args()
    D, W = args.diag, args.work
    boosters = [lgb.Booster(model_file=str(f)) for f in sorted(args.boosters.glob("fold*.txt"))]
    names = boosters[0].feature_name()
    queries = read_queries(D / "phases/prepare/queries.parquet")
    truth = pl.read_parquet(D / "visible_truth.parquet").filter(pl.col("n_ik") == 1)
    qt = queries.select("qid", "molecule_id").join(truth.select("molecule_id", "normalized_smiles"), on="molecule_id")
    tkey = {q: metric_key(s) for q, _, s in qt.iter_rows()}
    heads = pl.read_parquet(W / "visible_bf16/readout_heads.parquet")
    keycache: dict = {}


    def rr(pool: pl.DataFrame, member: np.ndarray, s2: np.ndarray) -> tuple[dict, dict]:
        ranked = pool.with_columns(pl.Series("score", above_shortlist(pool["score"].to_numpy(), member, s2)))
        top = (ranked.sort("qid", "score", "ik14", descending=[False, True, False])
               .group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK)))
        lists = dict(top.iter_rows())
        out = {}
        for q, t in tkey.items():
            r = 0.0
            for i, s in enumerate(lists.get(q, []), 1):
                if s not in keycache:
                    keycache[s] = metric_key(s)
                if keycache[s] == t:
                    r = 1.0 / i
                    break
            out[q] = r
        return out, {q: v[0] for q, v in lists.items()}


    report = {}
    for panel in ("panel", "panel_masked"):
        rows = pl.read_parquet(D / panel / "stage2_rows.parquet")
        pool = pl.read_parquet(D / panel / "pool.parquet")
        member = pool.select(KEYS).join(rows.select(KEYS).with_columns(m=pl.lit(True)), on=KEYS, how="left",
                                        maintain_order="left")["m"].fill_null(False).to_numpy()
        h = rows.select(KEYS).join(heads, on=KEYS, how="left", maintain_order="left")
        d = (h["mean_centered"] - rows["fwd_readout"].cast(pl.Float64)).abs()
        report[f"{panel}/rerun_mean_vs_served_readout"] = {"median_abs": float(d.median()), "max_abs": float(d.max())}

        def matrix(readout: pl.Series | None) -> np.ndarray:
            r = rows if readout is None else rows.with_columns(readout.cast(pl.Float32).alias("fwd_readout"))
            return features(r)[0].select(names).to_numpy()

        X = {"served": matrix(None)}
        for f in range(5):
            X[f"h{f}"] = matrix(h[f"head{f}"])
        X["hmean"] = matrix(h["mean_centered"])
        ro = [n for n in names if n.startswith("fwd_readout")]
        idx = [names.index(n) for n in ro]
        shift = {}
        for j, n in zip(idx, ro, strict=True):
            a = X["served"][:, j]
            diffs = [X[f"h{f}"][:, j] - a for f in range(5)]
            dd = np.concatenate([x[np.isfinite(x)] for x in diffs])
            shift[n] = {"median_abs_diff": float(np.median(np.abs(dd))), "p90_abs_diff": float(np.quantile(np.abs(dd), .9)),
                        "mean_diff": float(dd.mean()),
                        "served_q": [float(v) for v in np.nanquantile(a, [.05, .25, .5, .75, .95])],
                        "head_q": [float(v) for v in np.nanquantile(np.concatenate([X[f'h{f}'][:, j] for f in range(5)]),
                                                                     [.05, .25, .5, .75, .95])]}
        report[f"{panel}/fwd_readout_feature_shift_served_vs_single_head"] = shift
        P = {k: np.stack([b.predict(x) for b in boosters]) for k, x in X.items()}
        variants = {"serving": P["served"].mean(0), "hmean_rerun": P["hmean"].mean(0)}
        for f in range(5):
            variants[f"b{f}"] = P["served"][f]
            variants[f"h{f}b{f}"] = P[f"h{f}"][f]
            variants[f"h{f}mean"] = P[f"h{f}"].mean(0)
        base_rr, base_top = rr(pool, member, variants["serving"])
        out = {}
        for k, s in variants.items():
            r, t1 = rr(pool, member, s)
            dv = np.array([r[q] - base_rr[q] for q in tkey])
            out[k] = {"mrr": float(np.mean(list(r.values()))), "top1": float(np.mean([v == 1 for v in r.values()])),
                      "delta_vs_serving": float(dv.mean()),
                      "se_delta": float(dv.std(ddof=1) / np.sqrt(len(dv))),
                      "top1_answer_changed": float(np.mean([t1.get(q) != base_top.get(q) for q in tkey])),
                      "queries_rr_changed": int((np.abs(dv) > 1e-12).sum())}
            print(f"{panel} {k:12s} " + " ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}"
                                                for a, b in out[k].items()), flush=True)
        single = [out[f"h{f}b{f}"]["mrr"] for f in range(5)]
        boost = [out[f"b{f}"]["mrr"] for f in range(5)]
        out["summary"] = {"oof_style_mean_mrr": float(np.mean(single)), "oof_style_spread": [min(single), max(single)],
                          "single_booster_mean_mrr": float(np.mean(boost)), "single_booster_spread": [min(boost), max(boost)],
                          "serving_mrr": out["serving"]["mrr"]}
        print(f"{panel} summary {out['summary']}", flush=True)
        report[f"{panel}/variants"] = out
    (W / "visible_folds.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
