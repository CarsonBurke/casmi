"""Per-query token routing, priced from existing outputs (the structure-or-calibration record, casmi-ce's addition):
serve native timstof for queries a spectrum-only detector calls e180-like, qtof for the rest.

Detector: per query, the mean of its spectra's unit timstof embeddings (W1's v3_frag; token_shift's embeddings.npz)
and the medians of log clipped peaks, entropy and log precursor m/z; a ridge logistic regression of e180 against np
(both timsTOF), cross-fitted over FOLDS family folds. Board: a mixture of e180 (share s) and np queries, each routed
query gaining its own measured own - qtof RR@25 (the token rescore). The threshold is chosen on the other folds and
applied to the held one, and its total is resampled over families. The best threshold in hindsight and the perfect
detector are reported beside it.
usage: token_route.py SHIFT_DIR OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_trained import TOKEN, rr  # noqa: E402

D = Path("/home/marvin/Documents/repositories/casmi/data")
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
SHARES, FOLDS, BOOT, C = (0.08, 0.14, 0.23), 5, 1000, 1.0
rng = np.random.default_rng(0)


def gain(p: np.ndarray, d: np.ndarray, e: np.ndarray, t: float, s: float) -> float:
    route = p >= t
    return s * float((d * route)[e].mean()) + (1 - s) * float((d * route)[~e].mean())


def best_threshold(p: np.ndarray, d: np.ndarray, e: np.ndarray, s: float) -> float:
    grid = np.r_[np.unique(np.quantile(p, np.linspace(0, 1, 201))), np.inf]
    return float(grid[int(np.argmax([gain(p, d, e, t, s) for t in grid]))])


if __name__ == "__main__":
    shift_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    z = np.load(shift_dir / "embeddings.npz")
    qid = z["qid"].astype(np.int64)
    st = z["stats"]
    feats = np.column_stack([z["timstof"], np.log(st[:, 0]), st[:, 1], np.log(st[:, 2])])
    uq, inv = np.unique(qid, return_inverse=True)
    X = np.stack([np.bincount(inv, feats[:, j]) for j in range(feats.shape[1])], 1) / np.bincount(inv)[:, None]
    q = (pl.DataFrame({"qid": uq.astype(np.uint32), "row": np.arange(len(uq))})
         .join(pl.read_parquet(QUERIES, columns=["qid", "pool", "cls", "family"]).with_columns(pl.col("qid").cast(pl.UInt32)),
               on="qid").filter(pl.col("pool").is_in(["e180", "np"])))
    tok = pl.read_parquet(TOKEN, columns=["qid", "ik14", "inv_mean_own", "inv_mean_qtof"])
    pool = pl.read_parquet(POOL, columns=["ik14", "is_true"])[np.load(POOL_ROW)]
    assert (pool["ik14"] == tok["ik14"]).all()
    t = tok.with_columns(pool["is_true"]).filter(pl.col("qid").is_in(q["qid"].implode()))
    q = q.join(rr(t, "inv_mean_own").join(rr(t, "inv_mean_qtof"), on="qid"), on="qid")
    q = q.with_columns(d=pl.col("inv_mean_own") - pl.col("inv_mean_qtof"), fold=pl.col("family") % FOLDS)
    Xq = X[q["row"].to_numpy()]
    Xq = (Xq - Xq.mean(0)) / np.maximum(Xq.std(0), 1e-9)
    e = (q["pool"] == "e180").to_numpy()
    d, fold, fam = q["d"].to_numpy(), q["fold"].to_numpy(), q["family"].to_numpy()
    p = np.zeros(len(e))
    for k in range(FOLDS):
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xq[fold != k], e[fold != k])
        p[fold == k] = m.predict_proba(Xq[fold == k])[:, 1]
    report = {"queries": {"e180": int(e.sum()), "np": int((~e).sum())},
              "detector_auc": round(float(roc_auc_score(e, p)), 4),
              "mean_own_minus_qtof": {"e180": round(float(d[e].mean()), 4), "np": round(float(d[~e].mean()), 4)},
              "by_share": {}}
    for s in SHARES:
        routed = np.zeros(len(e), bool)
        for k in range(FOLDS):
            routed[fold == k] = p[fold == k] >= best_threshold(p[fold != k], d[fold != k], e[fold != k], s)
        # per query contribution to the board mixture, resampled over families
        w = np.where(e, s / e.sum(), (1 - s) / (~e).sum())
        contrib = w * d * routed
        _, g = np.unique(fam, return_inverse=True)
        sums, wsum = np.bincount(g, contrib), np.bincount(g, w)
        boot = [sums[b].sum() / wsum[b].sum() for b in (rng.integers(0, len(sums), len(sums)) for _ in range(BOOT))]
        hind = best_threshold(p, d, e, s)
        report["by_share"][str(s)] = {
            "crossfit_gain": round(float(contrib.sum()), 4), "ci90": [round(float(v), 4) for v in np.quantile(boot, [.05, .95])],
            "routed_share": {"e180": round(float(routed[e].mean()), 4), "np": round(float(routed[~e].mean()), 4)},
            "hindsight_gain": round(gain(p, d, e, hind, s), 4),
            "perfect_detector": round(s * float(d[e].mean()), 4),
            "per_query_oracle": round(s * float(np.maximum(d[e], 0).mean()) + (1 - s) * float(np.maximum(d[~e], 0).mean()), 4)}
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
