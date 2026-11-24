"""F1 read: depositor sources as a selection prior beyond popularity (cross-fitted conditional logit).

Inputs from f1_depositors.py: data/tmp/ideate_20261123/f1_rows.parquet, f1_dep.parquet.
"""

import json

import numpy as np
import polars as pl
from scipy.optimize import minimize

OUT = "/home/marvin/Documents/repositories/casmi/data/tmp/ideate_20261123"
LEAK = (r"(?i)massbank|mona|gnps|hmdb|human metabolome|nist|golm|mzcloud|metabolights|norman|spectr|metabolomics"
        r"|mass spec|ms/ms|lcms|riken|respect|metlin|drugbank")
NPV = (r"(?i)chemfaces|biocrick|biopurify|targetmol|medchem ?express|selleck|cayman|timtec|analyticon|phytolab"
       r"|extrasynth|chromadex|npdepo|natural products depository|indofine|baoji|shanghai tauto")
NSRC = 150


def rr(score, qid, true):
    order = np.lexsort((-score, qid))
    q, t = qid[order], true[order]
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    rank = np.arange(len(q)) - np.repeat(starts, np.diff(np.r_[starts, len(q)]))
    return {int(a): (1.0 / (b + 1) if b < 25 else 0.0) for a, b in zip(q[t], rank[t])}


def fit(x, qid, true, l2):
    """Conditional logit: softmax over each query's rows, truth as the label; queries without a truth are dropped."""
    starts = np.r_[0, np.flatnonzero(np.diff(qid)) + 1]
    tidx = np.flatnonzero(true)
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(qid)]))
    has = np.zeros(len(starts), bool)
    has[seg[tidx]] = True
    keep = has[seg]
    x, seg = x[keep], np.unique(seg[keep], return_inverse=True)[1]
    tq = np.flatnonzero(true[keep])
    nq = seg.max() + 1

    def f(w):
        s = x @ w
        m = np.full(nq, -np.inf)
        np.maximum.at(m, seg, s)
        e = np.exp(s - m[seg])
        z = np.bincount(seg, e, nq)
        p = e / z[seg]
        loss = -(s[tq] - m[seg[tq]] - np.log(z[seg[tq]])).sum() + l2 * (w[1:] ** 2).sum()
        g = -(x[tq].sum(0) - (p[:, None] * x).sum(0)) + 2 * l2 * np.r_[0, w[1:]]
        return loss, g

    return minimize(f, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def main() -> None:
    rows = pl.read_parquet(f"{OUT}/f1_rows.parquet")
    dep = pl.read_parquet(f"{OUT}/f1_dep.parquet").filter(~pl.col("source").str.contains(LEAK))
    nsrc = dep.group_by("ik14").agg(pl.len().alias("n_src"),
                                    pl.col("source").str.contains(NPV).any().alias("npv"))
    rows = rows.join(nsrc, on="ik14", how="left").with_columns(pl.col("n_src").fill_null(0),
                                                               pl.col("npv").fill_null(False))
    rep = {}
    lit = pl.col("pc_literature").fill_null(0)
    rows = rows.with_columns(pl.when(lit == 0).then(pl.lit("0")).when(lit <= 10).then(pl.lit("1-10"))
                             .when(lit <= 100).then(pl.lit("11-100")).otherwise(pl.lit(">100")).alias("litbin"))
    rep["npv_rate"] = (rows.group_by("pool", "cls", "litbin", "is_true")
                       .agg(pl.col("npv").mean().round(3), pl.len()).sort("pool", "cls", "litbin", "is_true")
                       .to_dicts())
    # Single-source coverage of truths against rivals (np: does one library hold the truths?).
    d2 = rows.select("qid", "pool", "ik14", "is_true").join(dep, on="ik14")
    cov = (d2.group_by("pool", "source").agg(pl.col("is_true").sum().alias("t"), (~pl.col("is_true")).sum().alias("r")))
    tot = rows.group_by("pool").agg(pl.col("is_true").sum().alias("T"), (~pl.col("is_true")).sum().alias("R"))
    cov = cov.join(tot, on="pool").with_columns((pl.col("t") / pl.col("T")).alias("t_rate"),
                                                (pl.col("r") / pl.col("R")).alias("r_rate"))
    rep["top_sources"] = {p: cov.filter(pl.col("pool") == p).sort("t_rate", descending=True).head(15)
                          .select("source", pl.col("t_rate").round(3), pl.col("r_rate").round(4)).to_dicts()
                          for p in ["np", "pub"]}
    # Features.
    top = dep.join(rows.select("ik14").unique(), on="ik14")["source"].value_counts().sort("count", descending=True)
    srcs = top["source"].head(NSRC).to_list()
    ind = (dep.filter(pl.col("source").is_in(srcs)).with_columns(pl.lit(1.0).alias("v"))
           .pivot(on="source", index="ik14", values="v", aggregate_function="first"))
    rows = rows.join(ind, on="ik14", how="left").sort("qid", "r")
    base_cols = [pl.col("weight2_score"), lit.log1p(), pl.col("pc_patents").fill_null(0).log1p(),
                 pl.col("pc_synonyms").fill_null(0).log1p(), pl.col("in_pubchem").fill_null(False).cast(float),
                 pl.col("in_coconut").fill_null(False).cast(float), pl.col("in_lotus").fill_null(False).cast(float),
                 pl.col("in_library").fill_null(False).cast(float), pl.col("n_src").log1p()]
    xb = rows.select(base_cols).to_numpy().astype(float)
    xs = rows.select([pl.col(s).fill_null(0.0) for s in srcs if s in rows.columns]).to_numpy().astype(float)
    mu, sd = xb.mean(0), xb.std(0) + 1e-9
    xb = (xb - mu) / sd
    xc = np.hstack([xb, xs])
    qid, true = rows["qid"].to_numpy(), rows["is_true"].to_numpy()
    rng = np.random.default_rng(0)
    uq = np.unique(qid)
    fold = dict(zip(rng.permutation(uq), np.arange(len(uq)) % 5))
    fq = np.array([fold[q] for q in qid])
    out = {k: {} for k in ["w2", "B", "C"]}
    for f in range(5):
        tr, te = fq != f, fq == f
        out["w2"].update(rr(rows["weight2_score"].to_numpy()[te], qid[te], true[te]))
        for name, x, l2 in [("B", xb, 1.0), ("C", xc, 3.0)]:
            w = fit(x[tr], qid[tr], true[tr], l2)
            out[name].update(rr(x[te] @ w, qid[te], true[te]))
    wall = fit(xc, qid, true, 3.0)
    names = ["w2", "lit", "pat", "syn", "pubchem", "coconut", "lotus", "library", "n_src"] + srcs
    rep["C_weights_top"] = sorted([(n, round(float(v), 3)) for n, v in zip(names, wall)], key=lambda t: -abs(t[1]))[:25]
    meta = rows.group_by("qid").agg(pl.col("pool").first(), pl.col("cls").first())
    res = {}
    for (pool, cls), g in meta.group_by("pool", "cls"):
        qs = g["qid"].to_numpy()
        v = {k: np.array([out[k].get(int(q), 0.0) for q in qs]) for k in out}
        d = v["C"] - v["B"]
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[f"{pool}/{cls}"] = {"n": len(qs), **{k: round(float(x.mean()), 4) for k, x in v.items()},
                                "C-B": round(float(d.mean()), 4),
                                "ci90": [round(float(np.quantile(boot, .05)), 4), round(float(np.quantile(boot, .95)), 4)],
                                "B-w2": round(float((v["B"] - v["w2"]).mean()), 4)}
    rep["rr"] = res
    json.dump(rep, open(f"{OUT}/f1_report.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=0))
    for r in rep["npv_rate"]:
        print(r)
    for p, l in rep["top_sources"].items():
        print(p, l[:8])
    print(rep["C_weights_top"][:15])


if __name__ == "__main__":
    main()
