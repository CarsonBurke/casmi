"""Phase-2 obs figures (matplotlib, CPU). Each figure is skipped if its inputs are missing.

    CUDA_VISIBLE_DEVICES= uv run --with matplotlib python -m scripts.weight_space.p2_obs_figures
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
N_F = 64
PERIODS = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), N_F))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25})

GROUPS = {  # label -> survey populations
    "enveda-180 train (timsTOF)": ["train|enveda-180|timstof"],
    "npx: enveda-np-examples held out (test proxy)": ["npx"],
    "pub pool (eval)": ["pool|pub"],
    "val split": ["val"],
    "orbitrap train (all libs)": None,
    "qtof train (all libs)": None,
}


def group_rows(d: pl.DataFrame, label: str, pops) -> pl.DataFrame:
    if pops is None:
        dom = "orbitrap" if label.startswith("orbitrap") else "qtof"
        return d.filter(pl.col("pop").str.starts_with("train|") & (pl.col("domain") == dom))
    return d.filter(pl.col("pop").is_in(pops))


def fig_peaks(d):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, (lab, pops) in enumerate(GROUPS.items()):
        x = np.sort(group_rows(d, lab, pops)["n"].to_numpy())
        ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=C[k], lw=2, label=lab)
    ax[0].axvline(128, color="#52514e", ls="--", lw=1)
    ax[0].text(132, 0.05, "model cap 128", color="#52514e")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("cleaned peaks per spectrum (corpus cap 512)")
    ax[0].set_ylabel("cumulative fraction of spectra")
    ax[0].set_title("Peak count vs the top-128 cap")
    labs, lin, sq = [], [], []
    for lab, pops in GROUPS.items():
        g = group_rows(d, lab, pops)
        labs.append(lab.split(" (")[0].split(":")[0])
        lin.append(g["lin_drop"].mean() * 100)
        sq.append(g["sqrt_drop"].mean() * 100)
    y = np.arange(len(labs))
    ax[1].barh(y - 0.2, lin, 0.38, color=C[0], label="linear intensity")
    ax[1].barh(y + 0.2, sq, 0.38, color=C[1], label="sqrt intensity (forward weight w[p])")
    ax[1].set_yticks(y, labs)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("% of spectrum intensity mass dropped by the top-128 cap (mean)")
    ax[1].set_title("Mass dropped by the cap")
    ax[1].legend(loc="lower right", frameon=False)
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_peaks_cap.png", dpi=130)
    plt.close(fig)


def fig_mass_error(errs, summ, static):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    show = [("train|enveda-180|timstof", "enveda-180 train"), ("npx", "npx (test proxy)"),
            ("train|pluskal_ms2|orbitrap", "pluskal orbitrap"), ("train|mona|qtof", "mona qtof"),
            ("train|massbank|orbitrap", "massbank orbitrap")]
    bins = np.linspace(-20, 20, 81)
    for k, (p, lab) in enumerate(show):
        e = errs.get(f"{p}|err")
        if e is None:
            continue
        s = summ[p]["mix_all"]
        ax[0].hist(e, bins=bins, density=True, histtype="step", lw=2, color=C[k],
                   label=f"{lab}: offset {s['offset_ppm']:+.1f}, sigma {s['sigma_ppm']:.1f} ppm")
    ax[0].set_xlabel("fragment m/z error vs best unique subformula of the true formula (ppm)")
    ax[0].set_ylabel("density")
    ax[0].set_title("Fragment mass error (EM fit: Gaussian + uniform)")
    ax[0].set_ylim(0, 0.72)  # headroom so the legend clears the massbank peak
    ax[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    # phase noise per Fourier band at m/z 400 for each domain sigma
    m = 400.0
    sig = {"timsTOF (measured 5.3 ppm + 2-4 ppm offset)": 5.3, "orbitrap (measured ~1.5 ppm)": 1.5,
           "timsTOF forward-learned 9.5 ppm": 9.5}
    for k, (lab, s) in enumerate(sig.items()):
        ph = 2 * np.pi * s * 1e-6 * m / PERIODS
        ax[1].plot(PERIODS * 1e3, ph, color=C[k], lw=2, label=lab)
    ax[1].axhline(1.0, color="#52514e", ls="--", lw=1)
    ax[1].text(1.2, 1.15, "phase noise 1 rad", color="#52514e")
    if static:
        w = np.array(static["frag"]["peak_in"]["mz_band_norm"])
        ax2 = ax[1].twinx()
        ax2.bar(PERIODS * 1e3, w, width=PERIODS * 1e3 * 0.2, color="#999999", alpha=0.45)
        ax2.set_ylabel("v3_frag peak_in column norm per m/z band (grey bars)")
        ax2.grid(False)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(0.8, 3e4)
    ax[1].set_xlabel("Fourier band period (mDa)")
    ax[1].set_ylabel("phase noise std at m/z 400 (rad)")
    ax[1].set_title("Which inverse m/z bands survive instrument error")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mass_error_bands.png", dpi=130)
    plt.close(fig)


def fig_jacobian(an, ckpt):
    jac = an["jacobian"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for k, g in enumerate(["train_orbitrap", "train_qtof", "train_e180", "npx", "pool_pub"]):
        if g not in jac:
            continue
        for j, bank in enumerate(("G_band_mz", "G_band_loss")):
            ax[j].plot(PERIODS * 1e3, np.array(jac[g][bank]) * 100, color=C[k], lw=2, label=g)
    for j, t in enumerate(("peak m/z bank", "neutral-loss bank")):
        ax[j].set_xscale("log")
        ax[j].set_xlabel("Fourier band period (mDa)")
        ax[j].set_title(f"{ckpt}: first-order input contribution, {t}")
        for x in (2 * np.pi * 5.3e-6 * 400 * 1e3, 2 * np.pi * 1.5e-6 * 400 * 1e3):
            ax[j].axvline(x, color="#52514e", ls=":", lw=1)
    ax[0].set_ylabel("% of the spectrum's input contribution energy")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].text(2 * np.pi * 5.3e-6 * 400 * 1e3 * 1.05, ax[0].get_ylim()[1] * 0.9, "2 pi sigma, timsTOF @400", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_jacobian_bands_{ckpt}.png", dpi=130)
    plt.close(fig)
    # channel shares
    fig, ax = plt.subplots(figsize=(12, 4.5))
    keys = ["mz_fine", "mz_nominal", "mz_mid", "mz_coarse", "loss_fine", "loss_nominal", "loss_mid", "loss_coarse",
            "sqrt_int", "log_int", "prec_fine", "prec_nominal", "prec_mid", "prec_coarse", "ce_has", "ce_mean",
            "ce_spread", "prec_scalar", "adduct", "domain", "lib"]
    groups = [g for g in ["train_orbitrap", "train_e180", "val", "npx", "pool_pub"] if g in jac]
    w = 0.8 / len(groups)
    for k, g in enumerate(groups):
        ax.bar(np.arange(len(keys)) + k * w, [jac[g]["share"][x] * 100 for x in keys], w, color=C[k], label=g)
    ax.set_xticks(np.arange(len(keys)) + 0.4 - w / 2, keys, rotation=60, ha="right")
    ax.set_ylabel("% of first-order contribution energy")
    ax.set_yscale("log")
    ax.set_title(f"{ckpt}: which input channels move the spectrum embedding")
    ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_jacobian_channels_{ckpt}.png", dpi=130)
    plt.close(fig)


def fig_shift(an, shift, ckpt):
    pops = [("train|enveda-180|timstof|ctl", "e180 train ctl"), ("train|pluskal_ms2|orbitrap|ctl", "pluskal ctl"),
            ("train|mona|qtof|ctl", "mona qtof ctl"), ("val", "val"), ("pool|e180", "e180 pool"),
            ("pool|pub", "pub pool"), ("pool|np", "np pool"), ("npx", "npx"), ("test_placeholder", "test placeholder")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, (cond, title) in enumerate((("native", "as served (unseen libs -> unknown)"), ("unk", "all as unknown library"))):
        data = [shift[f"{cond}|{p}|nn_cos"] for p, _ in pops if f"{cond}|{p}|nn_cos" in shift]
        labs = [lab for p, lab in pops if f"{cond}|{p}|nn_cos" in shift]
        b = ax[j].boxplot(data, vert=False, showfliers=False, patch_artist=True)
        for patch in b["boxes"]:
            patch.set_facecolor(C[0] if j == 0 else C[1])
            patch.set_alpha(0.5)
        ax[j].set_yticks(range(1, len(labs) + 1), labs)
        ax[j].set_xlabel("max cosine to the training reference (unit spectrum embedding)")
        ax[j].set_title(f"{ckpt}: {title}")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_shift_{ckpt}.png", dpi=130)
    plt.close(fig)


def fig_rank_arms(ans):
    arms = ["int_both", "int_sqrt", "int_log", "fine5", "fine20", "jit3", "jit10", "ce_const"]
    subs = [("npx|all", "npx (test proxy)"), ("val|e180", "val enveda-180"), ("val|other", "val other libraries")]
    fig, axs = plt.subplots(1, len(ans), figsize=(6 * len(ans), 4.8), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (ck, an) in zip(axs, ans.items()):
        ra = an.get("rank_arms", {})
        for k, (s, lab) in enumerate(subs):
            y = np.arange(len(arms)) + (k - 1) * 0.25
            vals = [ra.get(f"{s}|val|sum|{a}") for a in arms]
            ok = [v is not None for v in vals]
            if not any(ok):
                continue
            d = np.array([v["delta"] if v else np.nan for v in vals])
            lo = np.array([v["ci95"][0] if v else np.nan for v in vals])
            hi = np.array([v["ci95"][1] if v else np.nan for v in vals])
            ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", color=C[k], ms=6, capsize=3, label=lab)
        ax.axvline(0, color="#52514e", lw=1)
        ax.set_yticks(np.arange(len(arms)), arms)
        ax.invert_yaxis()
        ax.set_xlabel("paired change in within-formula MRR (sum score), 95% CI")
        ax.set_title(f"inverse {ck}: observation arms")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_rank_arms.png", dpi=130)
    plt.close(fig)


def fig_failure(ans):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for j, pop in enumerate(("npx", "val")):
        for k, (ck, an) in enumerate(ans.items()):
            q = an.get("failure_native", {}).get(f"{pop}|sum|nn_cos_quintile_rr")
            if q:
                ax[j].plot(range(1, 6), q, "o-", color=C[k], lw=2, ms=7, label=ck)
        ax[j].set_xticks(range(1, 6), ["most shifted", "2", "3", "4", "least shifted"])
        ax[j].set_xlabel("quintile of max cosine to the training reference")
        ax[j].set_ylabel("mean within-formula RR (sum)")
        ax[j].set_title(f"{pop}: does embedding shift predict failure?")
        ax[j].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_failure.png", dpi=130)
    plt.close(fig)


def fig_multispec(ms, paired=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    rows = [("frag|npx|all", "npx frag"), ("mined8x|npx|all", "npx mined8x"), ("frag|val|e180", "val e180 frag"),
            ("frag|val|other", "val other frag")]
    methods = ["single", "max", "mean", "confw", "oracle"]
    w = 0.8 / len(rows)
    for k, (key, lab) in enumerate(rows):
        r = ms.get(f"{key}|sum")
        if r:
            ax[0].bar(np.arange(len(methods)) + k * w, [r[m] for m in methods], w, color=C[k], label=lab)
        src, tag = (paired, "paired_k") if paired else (ms, "k")
        ks = [src.get(f"{key}|sum|{tag}{i}", {}).get("mean") for i in (1, 2, 3, 4)]
        if all(v is not None for v in ks):
            ax[1].plot([1, 2, 3, 4], ks, "o-", color=C[k], lw=2, label=lab)
    ax[0].set_xticks(np.arange(len(methods)) + 0.4 - w / 2,
                     ["random single", "max", "mean (served)", "confidence-weighted", "best single (oracle)"], rotation=15)
    ax[0].set_ylabel("query within-formula MRR (sum score)")
    ax[0].set_title("Combining a query's spectra (k drawn as in test)")
    ax[0].set_ylim(0, 1.1)
    ax[0].legend(fontsize=8, frameon=False, loc="upper center", ncol=4)
    ax[1].set_xlabel("spectra per query k (same structures at every k: those with >= 4 spectra)" if paired
                     else "spectra per query (fixed k; structures with >= k)")
    ax[1].set_ylabel("MRR of the mean score")
    ax[1].set_title("Gain from more spectra")
    ax[1].set_xticks([1, 2, 3, 4])
    ax[1].legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.72))
    fig.tight_layout()
    fig.savefig(OUT / "fig_multispec.png", dpi=130)
    plt.close(fig)


def main():
    d = pl.read_parquet(OUT / "survey_spectra.parquet")
    fig_peaks(d)
    errs = dict(np.load(OUT / "survey_errors.npz"))
    summ = json.loads((OUT / "survey_errors.json").read_text())
    static = json.loads((OUT / "static.json").read_text()) if (OUT / "static.json").exists() else None
    fig_mass_error(errs, summ, static)
    ans = {}
    for ck in ("frag", "mined8x"):
        f = OUT / f"analysis_{ck}.json"
        if f.exists():
            ans[ck] = json.loads(f.read_text())
            fig_jacobian(ans[ck], ck)
            if (OUT / f"shift_{ck}.npz").exists():
                fig_shift(ans[ck], dict(np.load(OUT / f"shift_{ck}.npz")), ck)
    if ans:
        fig_rank_arms(ans)
        fig_failure(ans)
    if (OUT / "multispec.json").exists():
        pk = OUT / "multispec_paired_k.json"
        fig_multispec(json.loads((OUT / "multispec.json").read_text()), json.loads(pk.read_text()) if pk.exists() else None)


if __name__ == "__main__":
    main()
