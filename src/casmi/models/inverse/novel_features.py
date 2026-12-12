"""Evidence for one parent and chemical operation, observed before legal site placement."""

from __future__ import annotations

import numpy as np

from casmi.inverse import local_transduction as law

FIXED = (
    "structure",
    "mass",
    "residual",
    "width",
    "degree",
    "sites",
    "operations",
    "rank",
    "from_best",
    "from_formula",
    "formula_peak",
    "formula_share",
    "count_donors",
    "catalogue",
    "coconut",
    "lotus",
    "literature",
    "patent",
    "hydrogen",
    "bond",
    "take_c",
    "take_n",
    "take_o",
    "add_c",
    "add_n",
    "add_o",
    "other",
)
SUPPORT = ("log_max_other", "fraction_shared", "log_mean_other", "inverse_support")
NAMES = (*FIXED, *law.NAMES, *SUPPORT)
SUMMARIES = (
    "native_max",
    "mass_max",
    "delta_max",
    "competitive",
    "active",
    "observed_targets",
    "median_width",
    "mean_sites",
    "shared_rate",
    "best_coverage",
    "peak_parent",
    "effective_count",
)


def project(q, h, flags, arm):
    """Use activated positions only. Scores are centered before training."""
    n = len(q["row"])
    ptr = q["ptr"]
    who = q["owner"]
    if np.any(ptr[1:] <= ptr[:-1]) or n != ptr[-1]:
        raise ValueError("empty owner")
    row = q["row"]
    target = h["target"][row]
    native = h["native"][row]
    mass = h["evidence"][row, 0]
    adjustment = h["evidence"][row, arm] - mass
    cost = native + h["evidence"][row, arm]
    gate = flags[h["sid"][row]]
    width = np.log(h["width"][row].astype(np.float32))
    delta = np.log(h["degree"][target].astype(np.float32))
    sites = np.log(q["width"].astype(np.float32))
    copies = np.bincount(row)
    heads = np.bincount(target)
    maximum = np.maximum.reduceat(cost, ptr[:-1])[who]
    target_best = np.full(len(h["degree"]), -np.inf, np.float32)
    np.maximum.at(target_best, target, cost)
    peak = target_best[target]
    op, old, new, bond, change = law.RULES[q["rule"]].T
    rare = np.isin(old, [0, 6, 7, 8]) & np.isin(new, [0, 6, 7, 8])
    x = np.empty((n, len(NAMES)), np.float32, order="F")
    for j, a in enumerate(
        (
            native,
            mass,
            adjustment,
            width,
            delta,
            sites,
            np.log(copies[row]),
            np.log1p(h["rank"][row, arm]),
            np.exp(cost - maximum),
            cost - peak,
            np.exp(peak - maximum),
            np.exp(cost - peak),
            np.log(heads[target]),
            *((gate & (1 << k)) > 0 for k in range(5)),
            change,
            bond,
            *[old == k for k in (6, 7, 8)],
            *[new == k for k in (6, 7, 8)],
            ~rare,
            *(op == i for i in range(len(law.NAMES))),
            np.log1p(q["agreement"][:, 0]),
            q["agreement"][:, 1],
            np.log1p(q["agreement"][:, 2]),
            q["agreement"][:, 3],
        )
    ):
        x[:, j] = a
    if j + 1 != len(NAMES) or not np.isfinite(x).all():
        raise ValueError("invalid operation feature")
    peaks = np.maximum.reduceat(q["reference"], ptr[:-1])
    rel = np.exp(q["reference"] - peaks[who])
    p = rel / np.add.reduceat(rel, ptr[:-1])[who]
    summary = np.empty((len(ptr) - 1, len(SUMMARIES)), np.float32)
    for i in range(len(summary)):
        sl = slice(*ptr[i : i + 2])
        summary[i] = (
            native[sl].max(),
            mass[sl].max(),
            adjustment[sl].max(),
            np.log1p((cost[sl] >= cost[sl].max() - 2).sum()),
            np.log(sl.stop - sl.start),
            np.log(len(np.unique(target[sl]))),
            np.median(width[sl]),
            sites[sl].mean(),
            q["agreement"][sl, 1].mean(),
            np.log1p(q["agreement"][sl, 0].max()),
            p[sl].max(),
            -(p[sl] * np.log(p[sl].clip(1e-100))).sum(),
        )
    if not np.isfinite(summary).all():
        raise ValueError("invalid reach summary")
    return x, summary
