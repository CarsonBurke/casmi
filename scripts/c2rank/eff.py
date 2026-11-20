import sys, numpy as np, polars as pl
def boot(df, col, w=None, B=2000, seed=0):
    """mean of col (optionally weighted), 95% CI by resampling truth formulas."""
    f = df["formula"].to_numpy(); u, inv = np.unique(f, return_inverse=True)
    x = df[col].to_numpy(); ww = np.ones(len(x)) if w is None else df[w].fill_null(0).to_numpy()
    sx = np.bincount(inv, ww * x, len(u)); sw = np.bincount(inv, ww, len(u))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(u), (B, len(u)))
    bs = sx[idx].sum(1) / sw[idx].sum(1)
    return float(sx.sum() / sw.sum()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
def neff(w):
    w = np.asarray(w, float); return float(w.sum() ** 2 / (w ** 2).sum())
if __name__ == "__main__":
    d = "data/tmp/c2rank_20261119/headroom/"
    a = pl.read_parquet(d + "arbiter.parquet").filter(pl.col("cls") == "C2")
    o = pl.read_parquet(d + "arbiter_ranked_flags.parquet").select("qid", o_W1="rr_W1", o_c2="rr_c2", o_canon2="rr_canon2")
    j = a.join(o, on="qid", how="full", coalesce=True)
    print("C2 queries whose RR changed (W1/c2/canon2):", [int(((j[f"rr_{c}"] - j[f"o_{c}"]).abs() > 1e-9).sum()) for c in ("W1", "c2", "canon2")],
          "listed old/new", j["o_W1"].is_not_null().sum(), j["rr_W1"].is_not_null().sum())
    a = a.with_columns(d_canon2=pl.col("rr_canon2") - pl.col("rr_W1"), d_arb=pl.col("rr_arb") - pl.col("rr_W1"))
    for pool in ("np", "pub", "e180", None):
        g = a if pool is None else a.filter(pl.col("pool") == pool)
        r = dict(n=g.height, d_canon2=boot(g, "d_canon2"), d_arb=boot(g, "d_arb"))
        gw = g.filter(pl.col("w").is_not_null() & (pl.col("w") > 0))
        if gw.height:
            r.update(n_w=gw.height, neff=round(neff(gw["w"]), 1), w_canon2=boot(gw, "d_canon2", "w"), w_arb=boot(gw, "d_arb", "w"))
        print(pool or "all", {k: (tuple(round(x, 4) for x in v) if isinstance(v, tuple) else v) for k, v in r.items()})
