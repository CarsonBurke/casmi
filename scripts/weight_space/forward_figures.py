"""Render PNG figures for the forward weight-space reading from saved JSON outputs (CPU, matplotlib only).

Run: uv run --no-project --with matplotlib --with numpy python scripts/weight_space/forward_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/forward"
FIG = OUT / "figures"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fig_updates(st: dict) -> None:
    up = st["forward"]["updates"]
    names = [n for n in up if (n.endswith("weight") or "." not in n) and up[n]["rel_update"] is not None]
    names = sorted(names, key=lambda n: up[n]["rel_update"])
    rel = [up[n]["rel_update"] for n in names]
    emb = ["emb" in n or n.startswith("cond.") and n.split(".")[1] in ("adduct", "lib", "domain", "mode") or "bias.weight" in n
           for n in names]
    fig, ax = plt.subplots(figsize=(8, max(6, len(names) * 0.11)))
    ax.barh(range(len(names)), rel, color=["tab:red" if e else "tab:blue" for e in emb])
    ax.set_yticks(range(len(names)), names, fontsize=5)
    ax.set_xscale("log")
    ax.set_xlabel("|W_best - W_init| / |W_init|  (red: embedding / bias tables, AdamW no decay)")
    ax.set_title("Forward v2: relative update from seed-0 init")
    fig.tight_layout()
    fig.savefig(FIG / "update_norms.png", dpi=140)
    plt.close(fig)


def fig_attention_bias(st: dict) -> None:
    ab = st["forward"]["attention_bias"]
    spd = np.array(ab["spd_bias"])  # (distance, head)
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    im = ax.imshow(spd.T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax.set_xlabel("shortest-path distance bucket")
    ax.set_ylabel("head")
    ax.set_title(f"spd_bias (logit units; content logits bounded by +-{ab['content_logit_bound']:.2f})")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(FIG / "spd_bias.png", dpi=140)
    plt.close(fig)


def fig_readout(rp: dict) -> None:
    att = rp["attribution"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, ls in (("C:g", "-"), ("A2:mined8x_g", "--")):
        a = att[key]
        for f, curve in enumerate(a["pdp_tanh_rel"]):
            axes[0].plot(np.array(a["pdp_tanh_rel_grid"]) * 8, curve, ls, color=f"C{f}", lw=1,
                         label=f"{key} fold {f}" if ls == "-" else None)
        for f, curve in enumerate(a["pdp_d"]):
            axes[1].plot(a["pdp_d_grid"], curve, ls, color=f"C{f}", lw=1)
    axes[0].set_xlabel("8*tanh(rel/8), rel = d - best d for that peak over the query list (-8 = rel -> -inf)")
    axes[0].set_ylabel("h (partial dependence, other features at data)")
    axes[0].legend(fontsize=6)
    axes[1].set_xlabel("gate-free density d")
    fig.suptitle("Readout h partial dependence (solid g on C list, dashed mined8x_g on A2 list)")
    fig.tight_layout()
    fig.savefig(FIG / "readout_pdp.png", dpi=140)
    plt.close(fig)
    names = ["tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "int", "iso"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k, (key, off) in enumerate((("C:g", -0.2), ("A2:mined8x_g", 0.2))):
        d = [att[key][f"mean_replace_{n}"]["diff"] for n in names]
        lo = [att[key][f"mean_replace_{n}"]["ci90"][0] for n in names]
        hi = [att[key][f"mean_replace_{n}"]["ci90"][1] for n in names]
        x = np.arange(len(names)) + off
        ax.bar(x, d, width=0.4, label=key, color=f"C{k}")
        ax.errorbar(x, d, yerr=[np.array(d) - lo, np.array(hi) - d], fmt="none", ecolor="k", lw=0.8)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("delta weighted MRR (mean replacement), 90% CI")
    ax.legend()
    ax.set_title("Readout feature attribution (OOF, trained queries)")
    fig.tight_layout()
    fig.savefig(FIG / "readout_attribution.png", dpi=140)
    plt.close(fig)


def fig_arms(an: dict) -> None:
    arms = an.get("arms", {})
    keys = [k for k in arms if k != "base" and "vs_base" in arms[k]]
    if not keys:
        return
    keys = sorted(keys, key=lambda k: arms[k]["vs_base"]["delta_macro"])
    d = np.array([arms[k]["vs_base"]["delta_macro"] for k in keys])
    lo = np.array([arms[k]["vs_base"]["ci90"][0] for k in keys])
    hi = np.array([arms[k]["vs_base"]["ci90"][1] for k in keys])
    fig, ax = plt.subplots(figsize=(7, max(4, 0.25 * len(keys))))
    ax.barh(range(len(keys)), d, xerr=[d - lo, hi - d], color="tab:gray", ecolor="k")
    ax.set_yticks(range(len(keys)), keys, fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("delta macro MRR@25 vs best.pt (paired within-cell bootstrap, 90% CI)")
    ax.set_title("Same-formula W1 lists (415 dev queries): intervention arms")
    fig.tight_layout()
    fig.savefig(FIG / "arms_delta.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    st = load(OUT / "static.json")
    if st:
        fig_updates(st)
        fig_attention_bias(st)
    rp = load(OUT / "readout_probe/results.json")
    if rp:
        fig_readout(rp)
    an = load(OUT / "analysis.json")
    if an:
        fig_arms(an)
    print(sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
