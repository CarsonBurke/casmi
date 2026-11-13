"""Figures for the phase-2 inv_circuit study (reads OUT/analysis.json and the probe npz files).

    uv run --with matplotlib python -m scripts.weight_space.p2_inv_circuit_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.weight_space.p2_inv_circuit_analyze import CK, NAME, OUT
from scripts.weight_space.p2_inv_circuit_probe import LOSSES, MAIN

A = json.loads((OUT / "analysis.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 130})
COL = {"frag": "#1f77b4", "mined8x": "#d62728"}


def fig_heads():
    cols = [("self mass", lambda r: r["mass"]["self"]), ("cond mass", lambda r: r["mass"]["cond"]),
            ("lift |d|<5 Da", lambda r: r["lift"]["d<5"]), ("lift strongest key", lambda r: r["lift"]["rank0"]),
            ("lift stronger-than-q", lambda r: r["lift"]["stronger"]), ("lift weak keys (rank>=50)", lambda r: r["lift"]["rank>=50"]),
            ("lift precursor peak", lambda r: r["lift"]["prec_peak"]), ("lift prec-loss key", lambda r: r["lift"]["prec_loss_main"]),
            ("lift heavier key", lambda r: r["lift"]["heavier"]), ("loss exact/ctrl", lambda r: r["loss_exact_ctrl_pooled"]),
            ("fake exact/ctrl", lambda r: r["fake_exact_ctrl_pooled"]), ("loss nominal/neigh", lambda r: r["loss_nom_neigh_pooled"]),
            ("13C exact/ctrl", lambda r: r["isotope_exact_ctrl"]), ("entropy (norm.)", lambda r: r["entropy_norm"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.5), constrained_layout=True)
    for ax, ck in zip(axes, CK):
        heads = A[f"attn|{ck}|val"]["heads"]
        M = np.array([[f(r) for _, f in cols] for r in heads])
        show = M.copy()
        is_mass = np.array([c[0].endswith("mass") or c[0].startswith("entropy") for c in cols])
        show[:, ~is_mass] = np.log2(np.maximum(M[:, ~is_mass], 1e-3))
        show[:, is_mass] = M[:, is_mass] * 4 - 2  # 0..1 mass mapped onto -2..2 for colour only
        im = ax.imshow(np.clip(show, -2.5, 2.5), aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}" if M[i, j] < 10 else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=60, ha="right")
        ax.set_yticks(range(len(heads)), [f"L{r['layer']}H{r['head']} {r['primary']}" for r in heads], fontsize=6.5)
        ax.set_title(f"{NAME[ck]}: spectrum-encoder heads, peak queries (val)")
    cb = fig.colorbar(im, ax=axes, shrink=0.5)
    cb.set_label("colour: log2(lift) / mass*4-2 (numbers are raw)")
    fig.savefig(OUT / "fig_head_map.png")
    plt.close(fig)


def fig_delta():
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)
    for ax, ck in zip(axes, CK):
        L = np.array(A[f"attn|{ck}|val"]["delta_lift_nominal"])  # heads x 0..200
        im = ax.imshow(np.log2(np.maximum(L[:, 1:], 1e-2)), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
                       extent=(0.5, L.shape[1] - 0.5, L.shape[0] - 0.5, -0.5))
        for k in MAIN:
            ax.axvline(round(LOSSES[k]), color="k", lw=0.5, ls=":")
            ax.text(round(LOSSES[k]), -1.2, k, fontsize=6, rotation=90, va="bottom", ha="center")
        ax.set_yticks(range(0, L.shape[0], 8), [f"L{i}" for i in range(L.shape[0] // 8)])
        ax.set_xlabel("nominal |delta m/z| between query and key peak (Da)")
        ax.set_ylabel("layer (8 heads each)")
        ax.set_title(f"{NAME[ck]}: attention lift vs peak-pair mass difference (val), log2", pad=28)
        fig.colorbar(im, ax=ax, shrink=0.8, label="log2 lift")
    fig.savefig(OUT / "fig_delta_lift.png")
    plt.close(fig)


def fig_loss():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, pop in zip(axes, ("val", "npx")):
        for ck in CK:
            key = f"attn|{ck}|{pop}"
            if key not in A:
                continue
            h = A[key]["heads"]
            x = np.arange(len(h)) + (0.15 if ck == "mined8x" else -0.15)
            r = np.array([q["loss_exact_ctrl_pooled"] for q in h])
            lo = np.array([q["loss_exact_ctrl_pooled_ci"][0] for q in h])
            hi = np.array([q["loss_exact_ctrl_pooled_ci"][1] for q in h])
            f = np.array([q["fake_exact_ctrl_pooled"] for q in h])
            ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="o", ms=3, color=COL[ck], label=f"{NAME[ck]} real losses", lw=0.8)
            ax.plot(x, f, "x", ms=4, color=COL[ck], alpha=0.6, label=f"{NAME[ck]} fake (+0.25 Da)")
        ax.axhline(1, color="k", lw=0.6)
        ax.axhline(1.3, color="grey", lw=0.6, ls="--")
        ax.set_xticks(range(0, 48, 8), [f"L{i}" for i in range(6)])
        ax.set_xlabel("head (layer blocks of 8)")
        ax.set_ylabel("lift(exact, 6 mDa) / lift(same-nominal, >30 mDa off)")
        ax.set_yscale("log")
        ax.set_title(f"neutral-loss detector test, pooled 8 main losses ({pop})")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, loc="outside lower center", ncol=4)
    fig.savefig(OUT / "fig_loss_detector.png")
    plt.close(fig)


def fig_synth():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for row, ck in zip(axes, CK):
        p = OUT / f"synth_qk_{ck}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        dl, lg = z["deltas"], z["logit"]
        for ax, (name, m) in zip(row, (("H2O", LOSSES["H2O"]), ("CO / C2H4", 28.0), ("CO2", LOSSES["CO2"]))):
            sel = np.abs(dl - m) < 0.6
            for h in range(lg.shape[0]):
                ax.plot(dl[sel], lg[h, sel] - lg[h, sel].mean(), lw=0.7, label=f"H{h}")
            for k, v in LOSSES.items():
                if abs(v - m) < 0.6:
                    ax.axvline(v, color="k", lw=0.5, ls=":")
            ax.set_title(f"{NAME[ck]} layer 0: QK logit near {name}")
            ax.set_xlabel("key m/z minus query m/z (Da)")
            ax.set_ylabel("logit (centred)")
        row[-1].legend(fontsize=6, ncol=2, loc="upper right")
    fig.savefig(OUT / "fig_synth_qk.png")
    plt.close(fig)


def fig_depth():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for r, pop in enumerate(("val", "npx")):
        for c, (title, keys) in enumerate((
                ("retrieval, logit lens", [f"ret_L{i}" for i in range(6)] + ["ret"]),
                ("retrieval, tuned lens", [f"ret_T{i}" for i in range(6)] + ["ret"]),
                ("cross head on layer-l tokens", [f"cross_L{i}" for i in range(6)] + ["cross"]))):
            ax = axes[r, c]
            for ck in CK:
                k = f"rank|{ck}|{pop}"
                if k not in A:
                    continue
                for prefix, ls in (("val", "-"), ("val_mixed", "--")):
                    m = [A[k][f"{prefix}|{x}"]["mean"] for x in keys]
                    lo = [A[k][f"{prefix}|{x}"]["ci"][0] for x in keys]
                    hi = [A[k][f"{prefix}|{x}"]["ci"][1] for x in keys]
                    ax.plot(range(7), m, ls, marker="o", ms=3, color=COL[ck],
                            label=f"{NAME[ck]} {'isomer set' if prefix == 'val' else '+ foreign formulas'}")
                    ax.fill_between(range(7), lo, hi, color=COL[ck], alpha=0.12)
                ch = A.get(f"probe|{ck}|{pop}", {}).get("chance_mrr_val")
                if ch:
                    ax.axhline(ch, color="grey", lw=0.6, ls=":")
            ax.set_xlabel("layer (0 = input)")
            ax.set_ylabel("MRR")
            ax.set_title(f"{title} ({pop})")
            if r == 0 and c == 0:
                ax.legend(fontsize=6.5, handlelength=3.5, loc="lower right")
    fig.savefig(OUT / "fig_depth.png")
    plt.close(fig)


def fig_norms():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, ck in zip(axes, CK):
        n = np.array(A[f"attn|{ck}|val"]["norms"])  # layer x [cond, peak] x (resid, attn, ffn, cos_a, cos_f)
        for j, nm in enumerate(("condition token", "peak tokens")):
            ax.plot(range(6), n[:, j, 1] / n[:, j, 0], "-o", ms=3, label=f"{nm}: |attn write| / |stream|")
            ax.plot(range(6), n[:, j, 2] / n[:, j, 0], "--s", ms=3, label=f"{nm}: |MLP write| / |stream|")
        ax.set_xlabel("layer")
        ax.set_ylabel("relative update norm")
        ax.set_title(NAME[ck])
        ax.legend(fontsize=6.5)
    fig.savefig(OUT / "fig_update_norms.png")
    plt.close(fig)


def fig_condition():
    arms = [("ret", "retrieval (model)"), ("ret_condonly", "condition-only emb."), ("ret_condpart", "condition-regression part"),
            ("ret_resid", "emb. minus cond. part"), ("probe_c", "ridge(emb) probe"), ("probe_a", "ridge(cond state)"),
            ("probe_p", "ridge(pooled peaks)"), ("probe_b", "ridge(cond+pooled)"), ("ret_int", "intensity ablated"),
            ("cross", "cross (model)"), ("cross_int", "cross, intensity ablated")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, pop in zip(axes, ("val", "npx")):
        w = 0.38
        for i, ck in enumerate(CK):
            k = f"rank|{ck}|{pop}"
            if k not in A:
                continue
            m = np.array([A[k][f"val|{a}"]["mean"] for a, _ in arms])
            lo = np.array([A[k][f"val|{a}"]["ci"][0] for a, _ in arms])
            hi = np.array([A[k][f"val|{a}"]["ci"][1] for a, _ in arms])
            x = np.arange(len(arms)) + (i - 0.5) * w
            ax.bar(x, m, w, yerr=[m - lo, hi - m], color=COL[ck], label=NAME[ck], capsize=2)
            ch = A.get(f"probe|{ck}|{pop}", {}).get("chance_mrr_val")
            if ch:
                ax.axhline(ch, color="grey", lw=0.6, ls=":")
        ax.set_xticks(range(len(arms)), [b for _, b in arms], rotation=40, ha="right")
        ax.set_ylabel("within-formula isomer MRR")
        ax.set_title(f"readout / condition decomposition ({pop}); dotted = chance")
        ax.legend(fontsize=7)
    fig.savefig(OUT / "fig_condition.png")
    plt.close(fig)


def fig_dla():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for i, ck in enumerate(CK):
        for pop, hatch in (("val", ""), ("npx", "//")):
            k = f"dla|{ck}|{pop}"
            if k not in A:
                continue
            d = A[k]
            names = list(d["within_var_share"])
            x = np.arange(len(names)) + (i * 2 + (pop == "npx")) * 0.2 - 0.3
            axes[0].bar(x, [d["within_var_share"][n] for n in names], 0.2, color=COL[ck], hatch=hatch,
                        label=f"{NAME[ck]} {pop}", edgecolor="white")
            st = d["margin_by_match"]
            cats = ["owner_only", "both", "neither", "decoy_only"]
            x2 = np.arange(4) + (i * 2 + (pop == "npx")) * 0.2 - 0.3
            m = np.array([st[c]["mean_margin"] for c in cats])
            lo = np.array([st[c].get("ci", [np.nan, np.nan])[0] for c in cats])
            hi = np.array([st[c].get("ci", [np.nan, np.nan])[1] for c in cats])
            axes[1].bar(x2, m, 0.2, yerr=[m - lo, hi - m], color=COL[ck], hatch=hatch, edgecolor="white", capsize=2)
            rb = d["peak_margin_by_rank"]
            axes[2].plot(range(len(rb)), list(rb.values()), "-o" if pop == "val" else "--s", ms=3, color=COL[ck],
                         label=f"{NAME[ck]} {pop}")
    axes[0].set_xticks(range(len(names)), names, rotation=45, ha="right")
    axes[0].set_ylabel("share of within-isomer-set logit variance")
    axes[0].set_title("cross logit: additive variance shares (DLA)")
    axes[0].legend(fontsize=6.5)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[1].set_xticks(range(4), ["owner matched,\ndecoy not", "both matched", "neither", "decoy matched,\nowner not"])
    axes[1].set_ylabel("mean per-peak direct margin (owner - decoy, logit)")
    axes[1].set_title("per-peak direct contribution by fragment-match status")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[2].set_xticks(range(len(rb)), list(rb), rotation=30)
    axes[2].set_xlabel("query-peak intensity rank")
    axes[2].set_ylabel("share of summed direct peak margin")
    axes[2].set_title("where the direct peak margin comes from")
    axes[2].legend(fontsize=6.5)
    fig.savefig(OUT / "fig_cross_dla.png")
    plt.close(fig)


def fig_fourier():
    f = A["fourier"]
    per = np.array(f["periods"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ck in CK:
        for b, ls in ((0, "-"), (1, "--")):
            e = np.array(f[ck][f"bank{b}_energy"])
            axes[0].plot(per, e / e.sum(), ls, color=COL[ck], label=f"{NAME[ck]} {'m/z' if b == 0 else 'loss'} bank")
            axes[1].plot(per, f[ck][f"bank{b}_dw_rel"], ls, color=COL[ck], label=f"{NAME[ck]} {'m/z' if b == 0 else 'loss'} bank")
    for ax in axes:
        ax.set_xscale("log")
        ax.axvspan(1e-3, 5e-3, color="grey", alpha=0.2, label="period < 5 mDa (below mass accuracy)")
        ax.set_xlabel("Fourier period (Da)")
        ax.legend(fontsize=6.5)
    axes[0].set_ylabel("share of activation-weighted first-layer energy")
    axes[0].set_title("which Fourier periods the peak MLP uses")
    axes[1].set_ylabel("|W - W0| / |W0| of the sin+cos columns")
    axes[1].set_title("training update per Fourier period")
    fig.savefig(OUT / "fig_fourier_periods.png")
    plt.close(fig)


def fig_relational():
    """Job set 2: raw vs double-centred exact-minus-control logit differences per head, and MAIN offset profiles."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    for r, ck in enumerate(CK):
        R = A[f"rel|{ck}|val"]
        hs = R["heads"]
        x = np.arange(len(hs))
        for c, s in enumerate(("MAIN", "CHNO")):
            ax = axes[r, c]
            for nm, mk, off, col in (("raw", "o", -0.2, "0.55"), ("resid", "o", 0.2, COL[ck])):
                m = np.array([h[f"{s}|{nm}"] for h in hs])
                lo = np.array([h[f"{s}|{nm}_ci"][0] for h in hs])
                hi = np.array([h[f"{s}|{nm}_ci"][1] for h in hs])
                ax.errorbar(x + off, m, yerr=[m - lo, hi - m], fmt=mk, ms=2.5, lw=0.7, color=col,
                            label="raw logit" if nm == "raw" else "double-centred (key prior removed)")
            f = np.array([h["FAKE|resid"] for h in hs])
            ax.plot(x + 0.2, f, "x", ms=3, color="k", alpha=0.6, label="double-centred, FAKE (+0.25 Da)")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(0, 48, 8), [f"L{i}" for i in range(6)])
            ax.set_ylabel("exact minus control QK logit")
            ax.set_title(f"{NAME[ck]}: {'8 curated losses' if s == 'MAIN' else '200 random CHNO formula masses'} (val)")
            if r == 0 and c == 0:
                ax.legend(fontsize=6.5, loc="upper right")
        ax = axes[r, 2]
        cen = np.array(R["prof_centres"]) * 1000
        prof = np.array(R["prof"])  # heads, sets, bins
        top = np.argsort([-h["MAIN|raw"] for h in hs])[:4]
        for h in top:
            ax.plot(cen, prof[h, 0], lw=0.9, label=f"L{h // 8}H{h % 8}")
        ax.axvspan(-6, 6, color="grey", alpha=0.15)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(-120, 120)
        ax.set_xlabel("abs m/z difference minus nearest curated loss (mDa)")
        ax.set_ylabel("double-centred QK logit")
        ax.set_title(f"{NAME[ck]}: residual vs offset, top-4 raw heads")
        ax.legend(fontsize=6.5, loc="upper right")
    fig.savefig(OUT / "fig_relational.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_heads, fig_delta, fig_loss, fig_synth, fig_depth, fig_norms, fig_condition, fig_dla, fig_fourier,
               fig_relational):
        try:
            fn()
            print("ok", fn.__name__)
        except KeyError as e:
            print("skip", fn.__name__, e)
