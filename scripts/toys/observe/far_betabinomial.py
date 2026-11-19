"""Beta-binomial fit of per-query far-rival (Tanimoto < .3) confusion counts; extrapolate to np-ex far window sizes."""

import numpy as np
import polars as pl
from ceiling import WITHIN, classify
from scipy.optimize import minimize
from scipy.special import betaln

D = "data/tmp/toys_20261119/observe/"


def fit(n, k):
    def nll(t):
        a, b = np.exp(t)
        return -(betaln(k + a, n - k + b) - betaln(a, b)).sum()

    r = minimize(nll, [np.log(0.1), np.log(100)], method="Nelder-Mead", options={"maxiter": 4000})
    return np.exp(r.x)


def p0(a, b, N):  # P(no far confusion among N far rivals)
    return np.exp(betaln(a, b + N) - betaln(a, b))


R = pl.read_parquet(D + "npex_rivals.parquet")
Nfar = R.filter(pl.col("band") == "<.3").group_by("qid").len()["len"].to_numpy()
print("np-ex far rivals per truth: median", np.median(Nfar), "mean", Nfar.mean())
m = classify(pl.read_parquet(D + "measured.parquet"))
for lg in WITHIN:
    f = (
        m.filter((pl.col("lg") == lg) & (pl.col("tan") < 0.3))
        .group_by("q")
        .agg(n=pl.len(), k=pl.col("L_pairwise").sum().round())
    )
    a, b = fit(f["n"].to_numpy().astype(float), f["k"].to_numpy().astype(float))
    print(
        lg,
        "beta a,b",
        round(a, 4),
        round(b, 1),
        "mean rate",
        a / (a + b),
        "E P(no far conf) over np-ex windows",
        np.mean([p0(a, b, N) for N in Nfar]),
    )
X = pl.read_parquet(D + "npex_cross.parquet").filter(pl.col("band") == "<.3")
f = X.group_by("qkey").agg(n=pl.len(), k=pl.col("L_me").sum().round())
a, b = fit(f["n"].to_numpy().astype(float), f["k"].to_numpy().astype(float))
print(
    "cross per truth beta a,b",
    round(a, 4),
    round(b, 2),
    "mean",
    a / (a + b),
    "E P(no far conf)",
    np.mean([p0(a, b, N) for N in Nfar]),
    "vs homogeneous",
    np.mean([(1 - a / (a + b)) ** N for N in Nfar]),
)
