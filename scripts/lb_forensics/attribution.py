"""Calibrated-judge paired differences between served systems and their component swaps.

Per-query as-is OOF RR of the exact production fits (`heldout_rehearsal/strata/per_query.parquet`, built by
strata_extract.py; plus optional extra columns from arms_rr.parquet) are averaged per judge stratum and weighted by
the calibrated weights. Interval: 2000 draws, each a query bootstrap within strata and a weight vector from the
judge's LB-noise bootstrap (composition uncertainty). The Npop stratum uses as-is RR here (weight ~.02).
Also reports the paired public-LB sampling SE of each difference under the fitted mixture.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from judge import BASES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_forensics_20261109"
basis = sys.argv[1] if len(sys.argv) > 1 else "Kc"
pairs = [p.split("-") for p in (sys.argv[2:] or ["A3-W1", "W1E-W1", "A3-W1E", "A3bag-A3", "W1bag-W1", "P6-A3", "RFX2-A3", "RFX2-W1", "P6-W1"])]
pq = pl.read_parquet(ROOT / "data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet").drop("pool", "cls")
rr = pl.read_parquet(OUT / "rr.parquet").select("qid", "pool", "cls", "nn_lib", "truth_member", "truth_pop", "truth_routes")
d = rr.join(pq.with_columns(pl.col("qid").cast(pl.Int64)), on="qid", how="left")
arms = OUT / "arms_rr.parquet"
if arms.exists():
    a = pl.read_parquet(arms).with_columns(pl.col("qid").cast(pl.Int64))
    d = d.join(a.select("qid", *[c for c in a.columns if c != "qid" and not c.endswith("_clr") and c not in d.columns]), on="qid", how="left")
names = sorted({x for p in pairs for x in p})
d = d.with_columns(pl.col(c).fill_null(0.0) for c in names)
w = np.load(OUT / f"weights_fit_{basis}.npy")
W = np.load(OUT / f"weights_lbnoise_{basis}.npy")
cells = [d.with_row_index("row").filter(cond)["row"].to_numpy() for cond, _ in BASES[basis].values()]
X = d.select(names).to_numpy()
rng = np.random.default_rng(0)
B = 2000
mus = np.zeros((B, len(cells) + 1, len(names)))
for k, ix in enumerate(cells):
    draw = ix[rng.integers(0, len(ix), (B, len(ix)))]
    mus[:, k] = X[draw].mean(1)
point = np.array([X[ix].mean(0) for ix in cells] + [np.zeros(len(names))])
wb = W[rng.integers(0, len(W), B)]
print(f"basis {basis}, weights {dict(zip([*BASES[basis], 'Z'], w.round(3), strict=True))}")
print("judge level:", {n: round(float(w @ point[:, j]), 4) for j, n in enumerate(names)})
for a, b in pairs:
    i, j = names.index(a), names.index(b)
    pt = float(w @ (point[:, i] - point[:, j]))
    dist = np.einsum("bk,bk->b", wb, mus[:, :, i] - mus[:, :, j])
    diff = [X[ix, i] - X[ix, j] for ix in cells] + [np.zeros(1)]
    m1 = np.array([v.mean() for v in diff]); m2 = np.array([(v ** 2).mean() for v in diff])
    se = float(np.sqrt(max(w @ m2 - (w @ m1) ** 2, 0) / 133))
    per = " ".join(f"{nm} {v:+.3f}" for nm, v in zip(BASES[basis], m1[:-1], strict=True))
    print(f"{a:>6} - {b:<6} {pt:+.4f} [{np.quantile(dist, .05):+.4f}, {np.quantile(dist, .95):+.4f}]  "
          f"LB sampling SE {se:.4f} | per stratum: {per}")
