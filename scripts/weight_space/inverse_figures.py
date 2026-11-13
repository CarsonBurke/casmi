"""Figures for the inverse weight-space study (reads OUT/*.json, *.npy).

    uv run --with matplotlib python scripts/weight_space/inverse_figures.py
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inverse_common import OUT

COL = {"frag": "#3b6ea8", "mined8x": "#c0632b"}
LABEL = {"frag": "v3_frag (W1)", "mined8x": "v3_mined8x (A3)"}
PER = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), 64))


def fourier_energy():
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
    for ck in ("frag", "mined8x"):
        p = OUT / f"probe_{ck}.json"
        if not p.exists():
            continue
        fe = json.loads(p.read_text())["feature_energy"]
        for ax, (title, key, offs) in zip(axes, (("peak m/z bank", "peak", 0), ("neutral-loss bank", "peak", 128),
                                                 ("precursor (condition MLP)", "cond", 0))):
            w = np.array(fe[f"{key}_weight_only"])
            a = np.array(fe[f"{key}_act_var"])
            wb = w[offs:offs + 64] + w[offs + 64:offs + 128]
            ab = a[offs:offs + 64] + a[offs + 64:offs + 128]
            ax.plot(PER, wb / wb.sum(), color=COL[ck], ls=":", lw=1, label=f"{LABEL[ck]} weight norm^2")
            ax.plot(PER, ab / ab.sum(), color=COL[ck], lw=1.8, label=f"{LABEL[ck]} activation-weighted (var)")
            ax.set_xscale("log")
            ax.set_title(title)
            ax.set_xlabel("Fourier period (Da)")
    axes[0].set_ylabel("share of first-layer energy")
    axes[0].legend(fontsize=7)
    for ax in axes:
        for x in (0.1, 1.0, 3.0):
            ax.axvline(x, color="#999", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fourier_energy.png", dpi=140)


def cond_attention():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for col, ck in enumerate(("frag", "mined8x")):
        p = OUT / f"probe_{ck}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        ro = np.array(r["cond_attention_by_rank_octile"]).mean(1)  # layers x octiles
        rm = np.array(r["cond_attention_by_relmz_decile"]).mean(1)
        self_ = np.array(r["cond_attention"]["self"]).mean(1)
        ax = axes[0, col]
        for l in range(ro.shape[0]):
            ax.plot(np.arange(8), ro[l], marker="o", ms=3, label=f"L{l} (self {self_[l]:.2f})",
                    color=plt.cm.viridis(l / 5))
        ax.set_title(f"{LABEL[ck]}: condition-token attention by peak intensity octile")
        ax.set_xlabel("intensity-rank octile (0 = strongest 1/8)")
        ax.legend(fontsize=7)
        ax = axes[1, col]
        for l in range(rm.shape[0]):
            ax.plot((np.arange(10) + 0.5) / 10, rm[l], marker="o", ms=3, color=plt.cm.viridis(l / 5))
        ax.set_xlabel("peak m/z / precursor m/z")
        ax.set_title("by relative mass decile")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cond_attention.png", dpi=140)


def norms():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ck in ("frag", "mined8x"):
        p = OUT / f"probe_{ck}.json"
        if not p.exists():
            continue
        ln = json.loads(p.read_text())["layer_norms"]
        for ax, j, t in ((axes[0], 0, "condition (readout) token"), (axes[1], 1, "peak tokens")):
            for k, ls in (("resid", "-"), ("attn", "--"), ("ffn", ":")):
                ax.plot(np.array(ln[k])[:, j], ls=ls, color=COL[ck], label=f"{LABEL[ck]} {k}")
            ax.set_title(t)
            ax.set_xlabel("layer (input residual / write)")
            ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_layer_norms.png", dpi=140)


def arm_effects():
    a = json.loads((OUT / "analysis.json").read_text())
    for pop in ("", "_npx"):
        keys = [f"eval_frag{pop}", f"eval_mined8x{pop}"]
        if not all(k in a for k in keys):
            continue
        arms = [x for x in a[keys[0]]["effects"]]
        fig, axes = plt.subplots(1, 3, figsize=(15, 0.32 * len(arms) + 1.5), sharey=True)
        for ax, kind in zip(axes, ("isomer", "cross", "sum")):
            for off, k in ((-0.18, keys[0]), (0.18, keys[1])):
                ck = k.split("_")[1]
                metric = "val" if pop == "" else "val"
                for i, arm in enumerate(arms):
                    e = a[k]["effects"][arm][f"{metric}_{kind}"]
                    ax.errorbar(e["delta"], i + off, xerr=[[e["delta"] - e["ci95"][0]], [e["ci95"][1] - e["delta"]]],
                                fmt="o", ms=3, color=COL[ck], label=LABEL[ck] if i == 0 else None)
            ax.axvline(0, color="#666", lw=0.6)
            ax.set_title(f"{'val' if pop == '' else 'npx (test proxy)'}: {kind} MRR delta")
            ax.set_xscale("symlog", linthresh=0.01)
        axes[0].set_yticks(range(len(arms)), arms, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"fig_arm_effects{pop or '_val'}.png", dpi=140)


def fp_freq():
    r = json.loads((OUT / "fpfreq.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for ck, ls in (("frag", "-"), ("mined8x", "--")):
        for b, c in (("morgan", "#555"), ("pair", "#2a9d8f"), ("torsion", "#e76f51")):
            x = r[ck][b]["owner_freq_decile_median"]
            ax.plot(x, r[ck][b]["dw_by_owner_freq_decile"], ls=ls, marker="o", ms=3, color=c,
                    label=f"{b} ({LABEL[ck]})")
    ax.set_xscale("log")
    ax.set_xlabel("bit frequency among training owner structures (decile median)")
    ax.set_ylabel("median |W - W0| of the bit's table row")
    ax.axhline(3.69, color="#bbb", lw=0.5)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fp_rowupdate_vs_freq.png", dpi=140)


def combination():
    a = json.loads((OUT / "analysis.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, ls in (("eval_frag", "-"), ("eval_mined8x", "-"), ("eval_frag_npx", "--"), ("eval_mined8x_npx", "--")):
        if k not in a:
            continue
        ck = k.split("_")[1]
        for prefix, mk in (("val", "o"), ("val_hard", "s")):
            d = a[k]["combination_weight_mrr"][prefix]
            lam = [float(x) for x in d if x != "cross_only"]
            ax.plot(lam, [d[str(l) if str(l) in d else str(int(l))] for l in lam], ls=ls, marker=mk, ms=3, color=COL[ck],
                    label=f"{LABEL[ck]} {prefix}{' npx' if 'npx' in k else ''}")
    ax.set_xscale("symlog", linthresh=0.25)
    ax.set_xlabel("lambda in retrieval + lambda * cross")
    ax.set_ylabel("MRR (same-formula isomer ranking)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_combination_weight.png", dpi=140)


def domain_controls():
    """npx: timstof row replaced; val: non-e180 high-res rows replaced (sum and hard-sum deltas, 95 % CI)."""
    a = json.loads((OUT / "analysis.json").read_text())
    rows = [("npx", "dom_timstof_as_qtof", ("_npx", "_npx_domctl")), ("npx", "dom_timstof_as_orbitrap", ("_npx",)),
            ("npx", "dom_timstof_as_itft", ("_npx_domctl",)), ("npx", "dom_timstof_as_meanhr", ("_npx_domctl2",)),
            ("npx", "dom_timstof_as_unknown", ("_npx_domctl",)), ("npx", "dom_timstof_as_zero", ("_npx_domctl2",)),
            ("val", "dom_timstof_as_qtof", ("",)), ("val", "dom_qtof+orbitrap_as_timstof", ("_domctl2",)),
            ("val", "dom_qtof+orbitrap_as_unknown", ("_domctl2",))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric in zip(axes, ("val_sum", "val_hard_sum")):
        for i, (pop, arm, suffixes) in enumerate(rows):
            for off, ck in ((-0.15, "frag"), (0.15, "mined8x")):
                for suf in suffixes:
                    k = f"eval_{ck}{suf}"
                    if k in a and arm in a[k]["effects"]:
                        e = a[k]["effects"][arm][metric]
                        ax.errorbar(e["delta"], i + off, xerr=[[e["delta"] - e["ci95"][0]], [e["ci95"][1] - e["delta"]]],
                                    fmt="o", ms=4, color=COL[ck], label=LABEL[ck] if i == 0 else None)
                        break
        ax.axvline(0, color="#666", lw=0.6)
        ax.set_title(f"{metric.replace('val_', '')} MRR delta")
    axes[0].set_yticks(range(len(rows)), [f"{p}: {a_}" for p, a_, _ in rows], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_domain_controls.png", dpi=140)


if __name__ == "__main__":
    for f in (fourier_energy, cond_attention, norms, arm_effects, fp_freq, combination, domain_controls):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep the rest
            print("skip", f.__name__, repr(e))
