"""Redundancy and complementarity of A3's ranking signals on its stage-2 shortlist (2,749 queries x 500 rows).

- Within-query correlations: each signal ranked within its query (average ties, nulls left out pairwise), demeaned
  per query, pooled Pearson (a query-pooled Spearman); on all shortlist rows and on the decision set (stage-2 top 25
  plus the truth).
- Per-signal truth ranks (midrank, within the shortlist; truth outside the shortlist or absent: RR 0), "oracle wins"
  (the truth is top-1 by this signal and by no other evidence signal), the per-query best-single-signal oracle.
- Reference combiners on the same as-is lists, folds = A3's stage-2 fold map: two pre-specified conditional logits
  (within-query softmax, wh-weighted, np/pub training queries, ridge 1e-3, no tuning): L-ev on within-query z-scores
  of the evidence signals, L-prov = L-ev + provenance flags. Also the served PoE (poe_v2) OOF for comparison.
Outputs OUT/signals/: corr.parquet, signal_rr.parquet (per query), summary.json.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy.optimize import minimize

from scripts.weight_space.p2_ranker_common import OUT, SHORT, STAGE1, STAGE2, rr_mid

POE = OUT.parents[2] / "lb_diag_20261108/oof_scores.parquet"
EVIDENCE = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "fwd_ll", "fwd_explained", "fwd_readout",
            "env_ratio", "env_np", "lib_sim_max", "ana_max", "ana_wmean", "prior"]
COMBINERS = ["stage1", "stage2", "poe_v2"]
FLAGS = ["in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided"]


def load() -> pl.DataFrame:
    t = pl.read_parquet(SHORT).sort("qid", "ik14")
    t = t.with_columns(prior=pl.col("pc_literature").fill_null(0).log1p() + pl.col("pc_patents").fill_null(0).log1p()
                       + 0.5 * pl.col("pc_synonyms").cast(pl.Float64).fill_null(0).log1p())
    keys = t.select("qid", "ik14").lazy()
    s1 = pl.scan_parquet(STAGE1).select("qid", "ik14", stage1="rank_score").join(keys, on=["qid", "ik14"], how="semi").collect()
    s2 = pl.scan_parquet(STAGE2).select("qid", "ik14", stage2="rank_score").join(keys, on=["qid", "ik14"], how="semi").collect()
    poe = pl.read_parquet(POE).select("qid", "ik14", poe_v2="s_full")
    for x in (s1, s2, poe):
        t = t.join(x, on=["qid", "ik14"], how="left", maintain_order="left")
    return t


def truth_rr(t: pl.DataFrame, cols: list[str], qids: np.ndarray) -> pl.DataFrame:
    """Midrank RR of the best true row per query and signal (null scores rank last); 0 where no truth is listed."""
    out = pl.DataFrame({"qid": qids})
    for c in cols:
        s = pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(-np.inf)
        st = t.select("qid", "is_true", s.alias("s"))
        best = st.filter(pl.col("is_true")).group_by("qid").agg(st=pl.col("s").max())
        r = (st.filter(~pl.col("is_true")).join(best, on="qid").group_by("qid")
             .agg(b=(pl.col("s") > pl.col("st")).sum(), tt=(pl.col("s") == pl.col("st")).sum()))
        r = r.with_columns(pl.Series(c, rr_mid(r["b"].to_numpy(), r["tt"].to_numpy())), pl.Series(f"top1.{c}", (r["b"] == 0).to_numpy() & (r["tt"] == 0).to_numpy()))
        out = out.join(r.select("qid", c, f"top1.{c}"), on="qid", how="left")
    return out.with_columns(pl.exclude("qid").fill_null(0))


def corr(t: pl.DataFrame, cols: list[str]) -> np.ndarray:
    r = t.select("qid", *[pl.col(c).cast(pl.Float64).fill_nan(None).rank("average").over("qid").alias(c) for c in cols])
    d = r.select([(pl.col(c) - pl.col(c).mean().over("qid")) for c in cols]).to_numpy()
    k = len(cols)
    m = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            ok = ~np.isnan(d[:, i]) & ~np.isnan(d[:, j])
            a, b = d[ok, i], d[ok, j]
            m[i, j] = m[j, i] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) if ok.sum() > 10 else np.nan
    return m


def clogit(x: np.ndarray, true: np.ndarray, starts: np.ndarray, wq: np.ndarray, train: np.ndarray, ridge: float = 1e-3):
    """Within-query softmax regression on the training queries (`train`, by query); returns the weights."""
    nq = len(starts) - 1
    qrow = np.repeat(np.arange(nq), np.diff(starts))
    sel = train[qrow]
    xs, ts, qs = x[sel], true[sel], qrow[sel]
    _, qs = np.unique(qs, return_inverse=True)
    w = wq[train]
    w = w / w.sum()

    def f(beta):
        s = xs @ beta
        mx = np.full(len(w), -np.inf)
        np.maximum.at(mx, qs, s)
        e = np.exp(s - mx[qs])
        z = np.bincount(qs, e)
        # NLL of the true rows' total probability (several true rows: tautomer forms).
        pt = np.bincount(qs, e * ts) / z
        loss = -(w * np.log(np.maximum(pt, 1e-300))).sum() + ridge * beta @ beta
        p = e / z[qs]
        pt_row = (e * ts) / (np.bincount(qs, e * ts)[qs] + 1e-300)
        g = xs.T @ (w[qs] * (p - pt_row)) + 2 * ridge * beta
        return loss, g

    res = minimize(f, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x


def main() -> None:
    out = OUT / "signals"
    out.mkdir(parents=True, exist_ok=True)
    t = load()
    # Query 910 (pub/C2) has no candidates at all: it is not in the shortlist and adds RR 0 (its wh is kept out of
    # every sum below, so totals equal the headline's, whose weights include it).
    q = pl.read_parquet(OUT / "queries.parquet").filter(pl.col("qid").is_in(t["qid"].unique().implode()))
    qids = q["qid"].to_numpy()
    assert (np.unique(t["qid"].to_numpy()) == qids).all()
    cols = EVIDENCE + COMBINERS
    res = {}
    # Correlations: all rows, and the decision set (stage-2 top 25 + truth).
    m_all = corr(t, cols)
    dec = t.filter(pl.col("is_true") | (pl.col("stage2").rank("ordinal", descending=True).over("qid") <= 25))
    m_dec = corr(dec, cols)
    pl.DataFrame({"a": np.repeat(cols, len(cols)), "b": np.tile(cols, len(cols)),
                  "r_all": m_all.ravel(), "r_decision": m_dec.ravel()}).write_parquet(out / "corr.parquet")

    # Reference combiners.
    tq = t["qid"].to_numpy()
    starts = np.r_[np.flatnonzero(np.r_[True, tq[1:] != tq[:-1]]), len(tq)]
    true = t["is_true"].to_numpy()

    def zq(c: str) -> pl.Expr:
        x = pl.col(c).cast(pl.Float64).fill_nan(None)
        return ((x - x.mean().over("qid")) / x.std().over("qid")).fill_nan(0).fill_null(0).clip(-5, 5).alias(f"z.{c}")

    def fgap(c: str) -> pl.Expr:
        x = pl.col(c).cast(pl.Float64).fill_nan(None)
        return ((x - x.max().over("qid", "formula")) / x.std().over("qid")).fill_nan(0).fill_null(0).clip(-5, 5).alias(f"f.{c}")

    ev = EVIDENCE
    design = t.select(*[zq(c) for c in ev], *[fgap(c) for c in ("inv_mean", "xe_mean", "fwd_ll", "fwd_readout")],
                      *[pl.col(c).is_null().cast(pl.Float64).alias(f"miss.{c}") for c in ("lib_sim_max", "env_ratio")],
                      ppm=((pl.col("mono") - pl.col("query_mass")).abs() / pl.col("query_mass") * 1e6).clip(0, 20) / 5)
    prov = t.select(*[pl.col(c).fill_null(False).cast(pl.Float64) for c in FLAGS],
                    routes=pl.col("guided_routes").fill_null(0).cast(pl.Float64).log1p(),
                    nr=pl.col("n_routes").fill_null(0).cast(pl.Float64).log1p())
    designs = {"L_ev": design.to_numpy(), "L_prov": np.hstack([design.to_numpy(), prov.to_numpy()])}
    fold = q["fold"].to_numpy()
    wq = q["wh"].to_numpy()
    has_truth = np.bincount(np.repeat(np.arange(len(qids)), np.diff(starts)), true.astype(float)) > 0
    coef = {}
    for name, x in designs.items():
        s = np.zeros(len(tq))
        coef[name] = []
        for k in range(5):
            tr = (fold != k) & (wq > 0) & has_truth
            beta = clogit(x, true, starts, wq, tr)
            coef[name].append(beta.tolist())
            rows = np.repeat(fold == k, np.diff(starts))
            s[rows] = x[rows] @ beta
        t = t.with_columns(pl.Series(name, s))
    res["clogit_columns"] = {"L_ev": design.columns, "L_prov": design.columns + prov.columns}
    res["clogit_coef_fold_mean"] = {k: np.mean(v, 0).tolist() for k, v in coef.items()}

    allc = cols + list(designs)
    rr = truth_rr(t, allc, qids)
    rr = q.select("qid", "pool", "cls", "nbin", "wh", "lbw", "in_short", "rr_s2", "s2_rank").join(rr, on="qid", how="left")
    rr.write_parquet(out / "signal_rr.parquet")
    w, lbw = rr["wh"].to_numpy(), rr["lbw"].to_numpy()
    R = rr.select(allc).to_numpy()
    top1 = rr.select([f"top1.{c}" for c in allc]).to_numpy()
    res["mrr_asis_wh"] = {c: float(w @ R[:, i]) for i, c in enumerate(allc)}
    res["mrr_asis_lb"] = {c: float(lbw @ R[:, i]) for i, c in enumerate(allc)}
    res["top1_wh"] = {c: float(w @ top1[:, i]) for i, c in enumerate(allc)}
    ei = [allc.index(c) for c in EVIDENCE]
    n_ev_top = top1[:, ei].sum(1)
    s2 = allc.index("stage2")
    res["oracle_wins_wh"] = {c: {"only_this_top1": float(w @ (top1[:, i] & (n_ev_top == 1))),
                                 "top1_and_stage2_not": float(w @ (top1[:, i] & ~top1[:, s2]))}
                             for c, i in zip(EVIDENCE, ei)}
    res["any_evidence_top1_wh"] = float(w @ (n_ev_top > 0))
    res["no_evidence_top1_but_stage2_top1_wh"] = float(w @ ((n_ev_top == 0) & top1[:, s2]))
    res["best_single_signal_oracle_wh"] = float(w @ R[:, ei].max(1))
    res["best_single_signal_oracle_lb"] = float(lbw @ R[:, ei].max(1))
    res["oracle_stage2_or_poe_wh"] = float(w @ np.maximum(R[:, s2], R[:, allc.index("poe_v2")]))
    res["oracle_stage2_or_any_signal_wh"] = float(w @ np.maximum(R[:, s2], R[:, ei].max(1)))
    res["in_shortlist_wh"] = float(w @ rr["in_short"].to_numpy())
    # Per class.
    for c in ("C1", "C2", "C3"):
        m = (rr["cls"] == c).to_numpy()
        ww = w * m / (w * m).sum()
        res[f"by_class_{c}"] = {"mrr": {k: float(ww @ R[:, i]) for i, k in enumerate(allc)},
                                "best_single_oracle": float(ww @ R[:, ei].max(1)),
                                "in_shortlist": float(ww @ rr["in_short"].to_numpy())}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("clogit")}, indent=1))
    print(pl.DataFrame(m_dec, schema=cols).with_columns(sig=pl.Series(cols)).select("sig", *cols))


if __name__ == "__main__":
    main()
