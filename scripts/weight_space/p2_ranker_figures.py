"""Figures for the phase-2 ranker study (reads the JSON/parquet outputs of the other p2_ranker_* scripts).

    uv run --with matplotlib python -m scripts.weight_space.p2_ranker_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from scripts.weight_space.p2_ranker_common import OUT

BUCKETS = ["absent", "out_of_shortlist", "rank1", "rank2_5", "rank6_25", "rank_gt25"]
LABELS = {"absent": "truth not in pool", "out_of_shortlist": "in pool, outside stage-1 top 500",
          "rank1": "rank 1 as-is (NP-cleared copy loss)", "rank2_5": "shortlist, rank 2-5",
          "rank6_25": "shortlist, rank 6-25", "rank_gt25": "shortlist, rank > 25"}
COLORS = ["#4c4c4c", "#8c8c8c", "#c7c7c7", "#d62728", "#ff9896", "#9467bd"]


def fig_decomp() -> None:
    d = json.loads((OUT / "decomp.json").read_text())
    cells = ["all", "C1", "C2", "C3", "np/C1", "pub/C1", "np/C2", "pub/C2", "np/C3", "pub/C3"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, wc, title in zip(axes, ("wh", "lbw"), ("headline weights (wh)", "LB class mix (C1 .20 / C2 .61 / C3 .19)")):
        bottom = np.zeros(len(cells))
        for b, col in zip(BUCKETS, COLORS):
            v = np.array([d[wc][c]["loss_by_bucket"][b] for c in cells])
            ax.bar(cells, v, bottom=bottom, color=col, label=LABELS[b], edgecolor="white", linewidth=0.5)
            bottom += v
        for i, c in enumerate(cells):
            ax.text(i, bottom[i] + 0.01, f"{d[wc][c]['mrr']:.2f}", ha="center", fontsize=8)
        ax.set_title(f"MRR@25 loss by stage, {title}\n(number above bar: MRR@25 of the cell)", fontsize=10)
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("cell (pool / class)")
    axes[0].set_ylabel("loss = 1 - MRR@25 (share of cell weight)")
    axes[0].set_ylim(0, 0.95)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig1_loss_decomposition.png", dpi=130)
    plt.close(fig)

    ks = sorted(int(k) for k in d["stage1_recall_at"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for wc, lab in (("wh", "headline weights"), ("lbw", "LB class mix")):
        ax.plot(ks, [d["stage1_recall_at"][str(k)][wc] for k in ks], marker="o", label=lab)
    ax.axvline(500, color="grey", ls=":", lw=1)
    ax.text(520, 0.45, "shortlist\n(top 500)", fontsize=8, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("stage-1 rank cutoff K (log scale)")
    ax.set_ylabel("weighted share of queries with truth in stage-1 top K")
    ax.set_title("Stage-1 recall@K (A3 guided stage 1, OOF)", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_stage1_recall.png", dpi=130)
    plt.close(fig)


def fig_shap() -> None:
    a = json.loads((OUT / "shap/analysis.json").read_text())
    fams = [f for f in a["families"] if f not in ("mass", "query_const", "formula_comp", "inv_retrieval")]
    groups = [("C1", "np/pub C1"), ("C2", "np/pub C2"), ("C3", "np/pub C3"), ("e180/C2", "e180 C2 (unweighted)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(fams))
    wbar = 0.2
    for i, (g, lab) in enumerate(groups):
        v = [a["fail_asis"][g]["mean_delta_by_family"][f] for f in fams]
        axes[0].bar(x + (i - 1.5) * wbar, v, wbar, label=lab)
        v = [a["fail_asis"][g]["decisive_family_share"][f] for f in fams]
        axes[1].bar(x + (i - 1.5) * wbar, v, wbar, label=lab)
    for ax in axes:
        ax.set_xticks(x, fams, rotation=45, ha="right")
        ax.axhline(0, color="k", lw=0.6)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("mean SHAP(competitor) - SHAP(truth), nats-like booster units")
    axes[0].set_title("Stage-2 failures: which family favours the top competitor\n(> 0 favours competitor)", fontsize=10)
    axes[1].set_ylabel("share of failures where the family has the largest delta")
    axes[1].set_title("Decisive family per failure", fontsize=10)
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_shap_failures.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    g1 = a["gain_by_family"]["s1"]
    g2 = a["gain_by_family"]["s2"]
    fl = sorted(set(g1) | set(g2), key=lambda f: -(g2.get(f, {"gain": 0})["gain"]))
    x = np.arange(len(fl))
    ax.bar(x - 0.2, [g1.get(f, {"gain": 0})["gain"] for f in fl], 0.4, label="stage 1")
    ax.bar(x + 0.2, [g2.get(f, {"gain": 0})["gain"] for f in fl], 0.4, label="stage 2")
    ax.set_xticks(x, fl, rotation=45, ha="right")
    ax.set_ylabel("share of total split gain (mean of 5 fold boosters)")
    ax.set_title("A3 LightGBM gain by feature family", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_gain_by_family.png", dpi=130)
    plt.close(fig)


def fig_corr() -> None:
    p = OUT / "signals/corr.parquet"
    if not p.exists():
        return
    c = pl.read_parquet(p)
    sig = list(dict.fromkeys(c["a"].to_list()))
    m = c["r_decision"].to_numpy().reshape(len(sig), len(sig))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(sig)), sig, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(sig)), sig, fontsize=8)
    for i in range(len(sig)):
        for j in range(len(sig)):
            if np.isfinite(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="within-query rank correlation (demeaned, pooled)")
    ax.set_title("Signal redundancy on the decision set (stage-2 top 25 + truth)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_signal_corr.png", dpi=130)
    plt.close(fig)


def fig_errors() -> None:
    p = OUT / "errors/summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    kinds = ["mislabel_same_metric_key", "neutral_parent_duplicate", "same_skeleton_bond_order_or_H",
             "same_formula_same_scaffold", "same_formula_other_scaffold", "different_formula"]
    groups = [g for g in ("headline/C1", "headline/C2", "headline/C3", "headline/all", "e180/C2", "e180/C3") if g in s]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bottom = np.zeros(len(groups))
    cols = ["#000000", "#7f7f7f", "#bcbd22", "#1f77b4", "#aec7e8", "#ff7f0e"]
    for k, col in zip(kinds, cols):
        v = np.array([s[g]["kind"][k] for g in groups])
        axes[0].bar(groups, v, bottom=bottom, label=k.replace("_", " "), color=col)
        bottom += v
    axes[0].set_ylabel("share of stage-2 failures (wh; e180 unweighted)")
    axes[0].set_title("Top competitor vs truth, first matching relation", fontsize=10)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, -0.45), ncol=2, frameon=False)
    comp = pl.read_parquet(OUT / "errors/competitors_above_truth.parquet").filter(pl.col("comp_r") == 1)
    for lab, f in (("np/pub", pl.col("pool") != "e180"), ("e180", pl.col("pool") == "e180")):
        v = comp.filter(f)["tanimoto"].drop_nulls().to_numpy()
        axes[1].hist(v, bins=np.linspace(0, 1, 21), alpha=0.55, density=True, label=f"{lab} (n={len(v)})")
    axes[1].set_xlabel("Morgan-2 Tanimoto, top competitor vs truth")
    axes[1].set_ylabel("density (unweighted)")
    axes[1].set_title("How similar is the structure that beats the truth?", fontsize=10)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_error_anatomy.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_decomp()
    fig_shap()
    fig_corr()
    fig_errors()
