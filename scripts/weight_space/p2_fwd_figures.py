"""Phase-2 fwd figures from analysis.json, grad_analysis.json and readout_analysis.json (CPU, seconds).

    uv run python -m scripts.weight_space.p2_fwd_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.weight_space.p2_fwd_common import OUT, POPS  # noqa: E402

COL = {"train": "#4C72B0", "val": "#DD8452", "npx": "#55A868"}


def err(d):
    return d["est"], [[d["est"] - d["ci90"][0]], [d["ci90"][1] - d["est"]]]


def fig_decomposition(A):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for i, p in enumerate(POPS):
        for k, (key, lab) in enumerate((("mean_G", "gain over uniform G"), ("mean_C", "isomer contrast C"))):
            e, ci = err(A["Q1"][p][key])
            ax.bar(i * 3 + k, e, yerr=ci, color=COL[p], alpha=1.0 if k == 0 else 0.5, capsize=3)
    ax.set_xticks([i * 3 + .5 for i in range(3)], [f"{p}\nf = {A['Q1'][p]['f_C_over_G']['est']:.2f}" for p in POPS])
    ax.set_ylabel("nats per spectrum (solid G, light C)")
    ax.set_title("Gain vs isomer-discriminating part")
    for ax, cat in zip(axes[1:], ("mass_x_reach", "reach"), strict=True):
        keys = sorted({k for p in POPS for k in A["Q3"][p][cat]})
        x = np.arange(len(keys))
        wdt = 0.13
        for i, p in enumerate(POPS):
            g = [A["Q3"][p][cat].get(k, {}).get("share_G", {}).get("est", np.nan) for k in keys]
            c = [A["Q3"][p][cat].get(k, {}).get("share_C", {}).get("est", np.nan) for k in keys]
            ax.bar(x + (2 * i - 2.5) * wdt, g, wdt, color=COL[p], label=f"{p} share of G")
            ax.bar(x + (2 * i - 1.5) * wdt, c, wdt, color=COL[p], alpha=.45, hatch="//", label=f"{p} share of C")
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(x, keys, rotation=20)
        ax.set_ylabel("share of population total")
        ax.set_title(f"By peak class ({cat})")
    axes[2].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_isomer_decomposition.png", dpi=130)


def fig_grad(G):
    groups = [g for g in G["groups"] if g != "all"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    v = [G["groups"][g]["f_grad"] for g in groups]
    ax.bar(range(len(groups)), v, color="#4C72B0", label="plain gradient")
    ms = {g: [m["f_grad_msign"] for m in G["muon_matrices"].values() if m["group"] == g] for g in groups}
    ax.scatter([i for i, g in enumerate(groups) if ms[g]], [np.median(ms[g]) for g in groups if ms[g]], color="#C44E52", zorder=3,
               label="median over Muon matrices, msign update")
    ax.axhline(G["groups"]["all"]["f_grad"], color="k", ls="--", lw=.8, label=f"all parameters {G['groups']['all']['f_grad']:.2f}")
    ax.set_xticks(range(len(groups)), groups, rotation=20)
    ax.set_ylabel("isomer-specific share f_grad = 1 - <Eg_t,Eg_i>/|Eg_t|^2")
    ax.set_title("Training gradient: isomer-specific share")
    ax.legend(fontsize=8)
    ax = axes[1]
    cats = list(G["groups"]["all"]["by_category"])
    a = G["groups"]["all"]["by_category"]
    x = np.arange(len(cats))
    ax.bar(x - .2, [a[c]["share_truth_gain"] for c in cats], .4, label="share of first-order truth gain")
    ax.bar(x + .2, [a[c]["share_contrast_gain"] for c in cats], .4, label="share of first-order contrast gain")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x, cats)
    ax.set_ylabel("share")
    ax.set_title("By peak category (all parameters)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gradient.png", dpi=130)


def fig_intensity(A):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for p in POPS:
        c = np.array(A["Q6"][p]["calibration_deciles_pi_vs_w"])
        ax.loglog(c[:, 0], c[:, 1], "o-", color=COL[p], label=f"{p} (Spearman {A['Q6'][p]['truth_reached_spearman_pi_w_median']:.2f})")
    lim = [1e-4, 1]
    ax.plot(lim, lim, "k--", lw=.7, label="calibrated")
    ax.set_xlabel("predicted share of matched items (normalised over reached peaks)")
    ax.set_ylabel("observed sqrt-intensity share")
    ax.set_title("Intensity calibration, reached true peaks (deciles)")
    ax.legend(fontsize=8)
    ax = axes[1]
    keys = ["spec_ll", "s_unif", "s_q", "s_lin", "s_noprec", "s_dens_reached", "s_cov", "s_cov_unif"]
    labels = ["model (sqrt-int w)", "uniform w", "int^0.25 w", "int^1 w", "no precursor", "density on reached", "coverage (w)",
              "coverage (count)"]
    x = np.arange(len(keys))
    for i, p in enumerate(POPS):
        v = [A["Q6"][p][k]["auc"]["est"] for k in keys]
        ax.bar(x + (i - 1) * .27, v, .27, color=COL[p], label=p)
    ax.axhline(.5, color="k", lw=.6)
    ax.set_ylim(.4, 1)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("isomer AUC (share of same-formula isomers beaten)")
    ax.set_title("Rescoring the same per-peak terms")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_intensity.png", dpi=130)


def fig_program(A):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, f in zip(axes[:2], ("cuts", "sizebin"), strict=True):
        for i, p in enumerate(POPS):
            t = A["Q7"]["calibration"][p][f]
            ks = sorted(t, key=int)
            ax.plot([int(k) for k in ks], [t[k]["ratio"] for k in ks], "o-", color=COL[p], label=p)
        ax.axhline(1, color="k", lw=.6)
        ax.set_yscale("log")
        ax.set_xlabel({"cuts": "cut bonds per fragment", "sizebin": "fragment size / molecule (quintile bin 0..4)"}[f])
        ax.set_ylabel("observed / predicted mass share")
        ax.set_title(f"Fragment calibration by {f}")
        ax.legend(fontsize=8)
    ax = axes[2]
    co = {p: A["Q7"]["regression"][p]["coef"] for p in POPS}
    ks = list(co["val"])
    y = np.arange(len(ks))
    for i, p in enumerate(POPS):
        ax.barh(y + (i - 1) * .27, [co[p][k] for k in ks], .27, color=COL[p], label=p)
    ax.axvline(0, color="k", lw=.6)
    ax.set_yticks(y, ks)
    ax.set_xlabel("within-spectrum coefficient on log prior (nats)")
    ax.set_title("What the fragment prior rewards")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fragment_program.png", dpi=130)


def fig_readout(Rr):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, f in zip(axes[:2], ("rel_int", "tanh_rel"), strict=True):
        for key, c in zip(Rr, ("#4C72B0", "#DD8452"), strict=False):
            v = Rr[key]["votes"][f]
            ax.plot([np.mean(b["bin"]) for b in v], [b["mean_vote"] for b in v], "o-", color=c, label=key)
        ax.set_xlabel({"rel_int": "peak intensity / base peak", "tanh_rel": "tanh(relative density / 8)"}[f])
        ax.set_ylabel("vote: h(reached) - h(unreached)")
        ax.set_title(f"Readout per-peak vote vs {f}")
        ax.legend(fontsize=8)
    ax = axes[2]
    key = next(iter(Rr))
    cols = ["heavy", "n_reached", "cov_w"]
    x = np.arange(len(cols))
    for i, (who, lab) in enumerate((("truth", "truth"), ("top1_fwd_ll", "top-1 by fwd_ll"), ("top1_readout", "top-1 by readout"))):
        ax.bar(x + (i - 1) * .27, [Rr[key][f"pct_{c}"][who] for c in cols], .27, label=lab)
    ax.axhline(.5, color="k", lw=.6)
    ax.set_xticks(x, cols)
    ax.set_ylabel("mean within-list percentile")
    ax.set_title(f"Size / coverage percentile ({key})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_readout.png", dpi=130)


def main():
    A = json.loads((OUT / "analysis.json").read_text())
    fig_decomposition(A)
    fig_intensity(A)
    fig_program(A)
    if (OUT / "grad_analysis.json").exists():
        fig_grad(json.loads((OUT / "grad_analysis.json").read_text()))
    if (OUT / "readout_analysis.json").exists():
        fig_readout(json.loads((OUT / "readout_analysis.json").read_text()))


if __name__ == "__main__":
    main()
