"""Figures for the PoE reading (reads poe_read.json, provenance_prior.json; recomputes feature densities).

    uv run --with matplotlib python -m scripts.weight_space.poe_plot
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from scripts.weight_space.poe_read import PoERanker, feature_frame
from scripts.weight_space.poe_read import ARTIFACTS, OUT, SHORT

FIG = OUT / "fig"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#d9d8d3", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "figure.dpi": 130})
R = json.loads((OUT / "poe_read.json").read_text())

# 1. Families: within-query SD and truth-minus-top-rival (LB mix), both artifacts.
fams = sorted(R["full"]["families"], key=lambda f: -R["full"]["families"][f]["within_query_sd_lb"])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
y = np.arange(len(fams))
for ax, key, title in ((axes[0], "within_query_sd_lb", "Within-query SD of family contribution (nats)"),
                       (axes[1], "truth_minus_rival_lb", "Truth minus top rival (nats)")):
    for off, tag, col in ((-0.2, "full", BLUE), (0.2, "route_free", ORANGE)):
        v = [R[tag]["families"].get(f, {}).get(key, np.nan) or 0 for f in fams]
        ax.barh(y + off, v, height=0.36, color=col, label=tag)
    ax.set_yticks(y, fams)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "poe_families.png")

# 2. Learned functions with training density.
t = pl.read_parquet(SHORT).sort("qid", "ik14")
r = {tag: PoERanker.load(p) for tag, p in ARTIFACTS.items()}
feats = feature_frame(t, r["full"].continuous, r["full"].flags, r["full"].evidence, r["full"].kinds)
show = ["joint_max.z", "fwd_ll.z", "fwd_readout.z", "inv_mean.pct", "guided_routes.log", "n_routes.log", "guided_sim",
        "seed_organisms.log", "pc_n_cids.log", "pc_synonyms.log", "pc_patents.log", "np_likeness",
        "coconut_organisms.log", "formula_share", "abs_ppm", "ana_wmean.fgap"]
fig, axes = plt.subplots(4, 4, figsize=(11, 9))
for ax, name in zip(axes.flat, show, strict=True):
    x = feats[name].cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
    lo, hi = np.percentile(x, [0.5, 99.5])
    if name == "abs_ppm":  # the SD (136 ppm) is set by 0.03% outliers; show the physical 0-12 ppm window
        lo, hi = 0.0, 12.0
    if lo == hi:
        lo, hi = x.min(), x.max()
    ax2 = ax.twinx()
    ax2.hist(np.clip(x, lo, hi), bins=40, color=GREY, alpha=0.9)
    ax2.set_yticks([])
    ax2.grid(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for tag, col in (("full", BLUE), ("route_free", ORANGE)):
        K = R[tag]["knots"]["continuous"].get(name)
        if K is None:
            continue
        xs = np.array(K[0]["x_raw"])
        F = np.array([k["f"] for k in K])
        g = np.linspace(lo, hi, 200)
        Fi = np.array([np.interp(g, xs, f) for f in F])
        ax.plot(g, Fi.mean(0), color=col, lw=2)
        ax.fill_between(g, Fi.min(0), Fi.max(0), color=col, alpha=0.18, lw=0)
    ax.set_xlim(lo, hi)
    ax.set_title(name, fontsize=8.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.6)
fig.suptitle("Learned PoE functions (fold mean, band = fold range); grey = training-row density; "
             "blue full, orange route-free", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(FIG / "poe_functions.png")

# 3. Route push distribution, truths vs rivals.
d = R["full"]["route_push_vs_query_median"]
fig, ax = plt.subplots(figsize=(6.5, 2.8))
for i, c in enumerate(("C1", "C2", "C3")):
    for j, (lab, col) in enumerate((("truth", BLUE), ("rival", GREY))):
        p = d[f"{c}/{lab}"]
        yy = i * 3 + j
        ax.plot([p["5"], p["95"]], [yy, yy], color=col, lw=1.2)
        ax.plot([p["25"], p["75"]], [yy, yy], color=col, lw=6, solid_capstyle="butt")
        ax.plot([p["50"]], [yy], "o", color=INK, ms=4)
ax.set_yticks([0, 1, 3, 4, 6, 7], ["C1 truth", "C1 rival", "C2 truth", "C2 rival", "C3 truth", "C3 rival"])
ax.invert_yaxis()
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("route-family contribution minus query median (nats); bar 25-75%, line 5-95%")
fig.tight_layout()
fig.savefig(FIG / "poe_route_push.png")
print("figures written", FIG)
