"""How large can W1 - A3 (production fits) be under any hidden population built from eval strata?

Linear programme over fine strata (pool x class x library coverage x popularity, as-is; members' cleared copies for
np/pub C1/C2; Z = all systems 0). Cells with n < MIN_N are dropped (their means are noise). Constraints:
  probes: the four probe LBs within K SE;
  systems (optional): every other LB-scored system within +-TOL of its LB.
Reports the maximum of W1 - A3fit, W1E - W1 (env) minimum, and P6 - W1 minimum over the feasible set.
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
MIN_N = 40
d = pl.read_parquet(ROOT / "data/tmp/lb_forensics_20261109/rr.parquet").with_columns(
    cov=pl.when(pl.col("nn_lib") <= .6).then(pl.lit("lc")).otherwise(pl.lit("hc")),
    pop=pl.when(pl.col("truth_pop") > 5).then(pl.lit("pop")).otherwise(pl.lit("obs")))
LB = {"prior": .121, "np_prior": .173, "np_last": .010, "pnov": .074, "e7": .322, "v2base": .320, "k_np22": .351,
      "e7fix_k": .355, "joint_x2_hn": .381, "v3_frag_s2": .465, "v3_jepa_s2": .451, "s2_readout": .458,
      "npv_s2": .454, "W1": .484, "P6": .408, "A3fit": .455}
PROBES = ["prior", "np_prior", "np_last", "pnov"]
SYS = [s for s in LB if s not in PROBES]
COLS = list(LB) + ["W1E", "RFX2"]
cells, names = [], []
for key, g in d.group_by("pool", "cls", "cov", "pop"):
    if g.height >= MIN_N:
        cells.append([g[c].mean() for c in COLS]); names.append("/".join(key))
mem = d.filter(pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C1", "C2"]) & (pl.col("truth_member") == 1))
for key, g in mem.group_by("cov"):
    if g.height >= MIN_N:
        cells.append([g[f"{c}_clr"].mean() for c in COLS]); names.append(f"cleared/{key[0]}")
cells.append([0.0] * len(COLS)); names.append("Z")
M = np.array(cells).T  # (cols, cells)
ix = {c: i for i, c in enumerate(COLS)}
n = 133
se = {p: max(np.sqrt(LB[p] * (1 - LB[p]) / n), .006) for p in PROBES}


def bound(obj: np.ndarray, k: float, tol: float | None) -> tuple[float, float]:
    A, b = [], []
    for p in PROBES:
        A += [M[ix[p]], -M[ix[p]]]; b += [LB[p] + k * se[p], -(LB[p] - k * se[p])]
    if tol is not None:
        for s in SYS:
            if s in ("W1", "A3fit"):
                continue
            A += [M[ix[s]], -M[ix[s]]]; b += [LB[s] + tol, -(LB[s] - tol)]
    kw = dict(A_ub=np.array(A), b_ub=np.array(b), A_eq=np.ones((1, M.shape[1])), b_eq=[1], bounds=[(0, 1)] * M.shape[1])
    lo, hi = linprog(obj, **kw), linprog(-obj, **kw)
    if not (lo.success and hi.success):
        return float("nan"), float("nan")
    return lo.fun, -hi.fun


print(f"{len(names)} cells (n >= {MIN_N})")
diffs = {"W1 - A3fit": M[ix["W1"]] - M[ix["A3fit"]], "W1E - W1": M[ix["W1E"]] - M[ix["W1"]],
         "P6 - W1": M[ix["P6"]] - M[ix["W1"]], "RFX2 - W1": M[ix["RFX2"]] - M[ix["W1"]]}
print("per-cell W1 - A3fit (largest 5):")
for j in np.argsort(-diffs["W1 - A3fit"])[:5]:
    print(f"  {names[j]:>22}  {diffs['W1 - A3fit'][j]:+.3f}")
for k, tol in ((2.0, None), (2.0, .05), (2.0, .04)):
    print(f"\nprobes within {k:.0f} SE, other systems {'free' if tol is None else f'within +-{tol}'}:")
    for name, v in diffs.items():
        lo, hi = bound(v, k, tol)
        print(f"  {name:>11}: [{lo:+.3f}, {hi:+.3f}]  (LB: W1-A3 +.029, P6-W1 -.076)")
