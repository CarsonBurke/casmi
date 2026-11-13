"""Profile the calibrated judge: chi2 and predictions with one stratum weight fixed (identifiability), plus a
parametric LB-noise bootstrap (133 public molecules drawn from the fitted mixture; shared across systems)."""
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from judge import BASES, LB, PROBES, RR, fit, moments, strata  # noqa: E402

basis = sys.argv[1] if len(sys.argv) > 1 else "Kc"
df = pl.read_parquet(RR).with_columns(pl.col("A3bag").alias("A3"), pl.col("A3bag_clr").alias("A3_clr"))
systems = list(LB)
y = np.array([LB[s] for s in systems])
isp = np.array([s in PROBES for s in systems])
st = strata(df, basis, systems)
mu, m2 = moments(st)
names = [*BASES[basis], "Z"]
tau, taup, n = 0.02, 0.005, 133


def chi2(w):
    p = mu @ w
    var = np.maximum(m2 @ w - p ** 2, 1e-6) / n + np.where(isp, taup, tau) ** 2
    return float(((y - p) ** 2 / var).sum())


def fit_fixed(k, val):
    K = mu.shape[1]
    w0 = np.full(K, (1 - val) / (K - 1)); w0[k] = val
    cons = [{"type": "eq", "fun": lambda v: v.sum() - 1}, {"type": "eq", "fun": lambda v: v[k] - val}]
    r = minimize(chi2, w0, method="SLSQP", bounds=[(0, 1)] * K, constraints=cons, options={"maxiter": 500})
    return r.x


w = fit(mu, m2, y, isp, tau, taup, n)
print(basis, "best chi2 %.1f" % chi2(w), dict(zip(names, w.round(3), strict=True)))
iA, iW, iP = systems.index("A3"), systems.index("W1"), systems.index("P6")
for k, nm in enumerate(names):
    rows = []
    for val in (0.0, 0.1, 0.2, 0.3, 0.45):
        wf = fit_fixed(k, val)
        p = mu @ wf
        rows.append(f"{val:.2f}: chi2 {chi2(wf):5.1f} A3-W1 {p[iA]-p[iW]:+.3f} P6-W1 {p[iP]-p[iW]:+.3f}")
    print(f"  {nm:>5} | " + " | ".join(rows))

# Parametric LB-noise bootstrap: redraw the 133 public molecules from the fitted mixture, refit.
rng = np.random.default_rng(1)
ws, preds = [], []
xs = [x for _, x in st]
for b in range(200):
    comp = rng.choice(len(names), n, p=w)
    tot = np.zeros(len(systems))
    for k in range(len(names) - 1):
        m = (comp == k).sum()
        if m:
            tot += xs[k][rng.integers(0, len(xs[k]), m)].sum(0)
    e = tot / n - mu @ w
    wb = fit(mu, m2, y + e, isp, tau, taup, n)
    ws.append(wb)
    preds.append(mu @ wb)
ws = np.array(ws)
np.save(Path(RR).parent / f"weights_lbnoise_{basis}.npy", ws)
np.save(Path(RR).parent / f"weights_fit_{basis}.npy", w)
print("LB-noise bootstrap weight sd:", dict(zip(names, ws.std(0).round(3), strict=True)))
print("LB-noise bootstrap weight 5/95%:", dict(zip(names, [f"{a:.2f}-{b:.2f}" for a, b in zip(*np.quantile(ws, [.05, .95], 0))], strict=True)))
# paired public-LB sampling SE of system differences under the fitted mixture
def paired_se(i, j):
    d = [x[:, i] - x[:, j] for x in xs] + [np.zeros(1)]
    m1 = np.array([v.mean() for v in d]); s2 = np.array([(v ** 2).mean() for v in d])
    return float(np.sqrt((w @ s2 - (w @ m1) ** 2) / n))
p = mu @ w
for a, b in (("A3", "W1"), ("P6", "W1"), ("P6", "A3"), ("W1", "v3_frag_s2"), ("s2_readout", "v3_frag_s2"),
             ("npv_s2", "v3_frag_s2"), ("v3_jepa_s2", "v3_frag_s2")):
    i, j = systems.index(a), systems.index(b)
    se = paired_se(i, j)
    obs = LB[a] - LB[b]
    print(f"{a}-{b}: judge {p[i]-p[j]:+.3f}, LB {obs:+.3f}, paired sampling SE {se:.4f}, z {(obs-(p[i]-p[j]))/se:+.1f}")
