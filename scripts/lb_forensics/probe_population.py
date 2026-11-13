"""What the four pure probes alone say about the hidden public population (linear programme, no system scores).

Truth types (eval stand-ins, mean probe RR per type from data/tmp/lb_forensics_20261109/rr.parquet):
  M_b   COCONUT/LOTUS member C1/C2 truths in popularity bin b (np+pub), as is
  Np    popular non-members: the same queries with membership cleared (*_clr)
  No    obscure PubChem-only non-members: e180 C2
  C3x   no-DB truths, generation-reachable like eval pool x (np / pub / e180 C3), pnov RR only
  Z     unreachable: all probes 0
Constraints: each probe's prediction within k SE of its LB score (paired SE of np_prior - prior added).
Reports min / max of each aggregate share over the feasible set.
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
d = pl.read_parquet(ROOT / "data/tmp/lb_forensics_20261109/rr.parquet")
P = ["prior", "np_prior", "np_last", "pnov"]
LB = np.array([.121, .173, .010, .074])
mem = d.filter(pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C1", "C2"]) & (pl.col("truth_member") == 1))
edges = [(-1, 2), (2, 5), (5, 10), (10, 1e9)]
types, rows, second = [], [], []
for lo, hi in edges:
    s = mem.filter((pl.col("truth_pop") > lo) & (pl.col("truth_pop") <= hi))
    types.append(f"M_pop({lo},{hi}]"); rows.append([s[p].mean() for p in P]); second.append([(s[p] ** 2).mean() for p in P])
types.append("Np"); rows.append([mem[f"{p}_clr"].mean() for p in P]); second.append([(mem[f"{p}_clr"] ** 2).mean() for p in P])
e = d.filter((pl.col("pool") == "e180") & (pl.col("cls") == "C2"))
types.append("No"); rows.append([e[p].mean() for p in P]); second.append([(e[p] ** 2).mean() for p in P])
for pool in ("np", "pub", "e180"):
    c = d.filter((pl.col("pool") == pool) & (pl.col("cls") == "C3"))
    types.append(f"C3_{pool}"); rows.append([c[p].mean() for p in P]); second.append([(c[p] ** 2).mean() for p in P])
types.append("Z"); rows.append([0.0] * 4); second.append([0.0] * 4)
A = np.array(rows).T  # (probes, types)
print("probe RR per type:")
for t, r in zip(types, rows, strict=True):
    print(f"  {t:>16}: " + " ".join(f"{p} {v:.3f}" for p, v in zip(P, r, strict=True)))
n = 133
# sampling SE at the observed level, conservative: sqrt(LB*(1-LB)/n) floor .006; np_prior-prior paired .019
se = np.maximum(np.sqrt(LB * (1 - LB) / n), 0.006)
groups = {"members (all)": [0, 1, 2, 3], "members pop<=5": [0, 1], "members pop>10": [3], "popular non-members": [4],
          "obscure non-members": [5], "C3 reachable (any)": [6, 7, 8], "Z": [9]}
for k in (1.0, 2.0):
    A_ub = np.r_[A, -A]
    b_ub = np.r_[LB + k * se, -(LB - k * se)]
    dif = A[1] - A[0]  # np_prior - prior paired constraint
    A_ub = np.r_[A_ub, dif[None], -dif[None]]
    b_ub = np.r_[b_ub, (LB[1] - LB[0]) + k * .019, -((LB[1] - LB[0]) - k * .019)]
    print(f"\nfeasible ranges, probes within {k:.0f} SE:")
    for name, ix in groups.items():
        c = np.zeros(len(types)); c[ix] = 1
        lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(types))), b_eq=[1], bounds=[(0, 1)] * len(types))
        hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(types))), b_eq=[1], bounds=[(0, 1)] * len(types))
        print(f"  {name:>22}: {lo.fun:.2f} - {-hi.fun:.2f}")
    # C3 reachable share if C3 truths behave like each pool (others free)
    for j, pool in ((6, "np"), (7, "pub"), (8, "e180")):
        c = np.zeros(len(types)); c[j] = 1
        others = [6, 7, 8]; others.remove(j)
        bounds = [(0, 1)] * len(types)
        for o in others:
            bounds[o] = (0, 0)
        lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(types))), b_eq=[1], bounds=bounds)
        hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(types))), b_eq=[1], bounds=bounds)
        print(f"  C3 share if C3 is {pool}-like (pnov RR {A[3, j]:.2f}): {lo.fun:.2f} - {-hi.fun:.2f}")
