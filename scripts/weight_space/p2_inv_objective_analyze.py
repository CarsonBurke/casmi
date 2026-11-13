"""Phase-2 inv_objective: summaries and figures from the saved batch decomposition, pool, geometry and similarity
outputs (CPU, small). Writes `summary.json` and `fig_*.png` in the topic directory.

    uv run --with matplotlib python -m scripts.weight_space.p2_inv_objective_analyze
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.weight_space.inverse_common import ROOT

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
RET = ("pos", "own_sf", "batch_sf", "batch_near", "batch_nom", "batch_far", "own_mined_sf", "own_mined_f")
XT = ("pos", "decoy", "mined_sf", "mined_f")
CKS = ("frag", "mined8x")


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, np.float64)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))]


def batch_summary(ck):
    z = np.load(OUT / f"batches_{ck}.npz")
    c = z["R_counted"] > 0.5
    r = {"n_spectra": int(c.sum()), "scale": float(z["scale"])}
    loss = z["R_loss"][c]
    mass = z["R_mass"][c]
    cnt = z["R_count"][c]
    pneg = mass[:, 1:].sum(1)
    r["ret_loss_mean"] = float(loss.mean())
    r["ret_loss_ci90"] = boot_ci(loss)
    r["ret_p_pos_median"] = float(np.median(z["R_p_pos"][c]))
    r["ret_acc"] = float((z["R_top_margin"][c][:, 0] < 0).mean())
    r["ret_mass_share_of_neg"] = {RET[k]: float(mass[:, k].sum() / pneg.sum()) for k in range(1, 6)}
    r["ret_slots_mean"] = {RET[k]: float(cnt[:, k].mean()) for k in range(1, 6)}
    r["ret_mass_per_slot_rel_own"] = {RET[k]: float((mass[:, k].sum() / cnt[:, k].sum()) /
                                                     (mass[:, 1].sum() / cnt[:, 1].sum())) for k in range(1, 6)
                                      if cnt[:, k].sum()}
    drop = z["R_drop_loss"][c]
    r["ret_loss_drop_if_type_removed_share"] = {RET[k]: float((loss - drop[:, k - 1]).sum() / loss.sum())
                                                for k in range(1, 6)}
    alloc = loss[:, None] * mass[:, 1:6] / np.maximum(pneg, 1e-30)[:, None]
    r["ret_loss_proportional_share"] = {RET[k]: float(alloc[:, k - 1].sum() / loss.sum()) for k in range(1, 6)}
    num, den = z["EG_num"][c], z["EG_den"][c]
    r["ret_spec_grad_projection_share"] = {RET[k]: float(num[:, k - 1].sum() / den.sum()) for k in range(1, 6)}
    bb = z["P_b"][c]
    per_b = np.array([[num[bb == b, k - 1].sum() / den[bb == b].sum() for k in range(1, 6)] for b in np.unique(bb)])
    r["ret_spec_grad_projection_share_per_batch_min_med_max"] = {
        RET[k]: [float(per_b[:, k - 1].min()), float(np.median(per_b[:, k - 1])), float(per_b[:, k - 1].max())]
        for k in range(1, 6)}
    r["n_batches"] = int(len(per_b))
    ms = z["mol_side"]
    r["ret_mol_grad_projection_share"] = {RET[k]: float(ms[k, 0] / ms[0, 0]) for k in range(1, 6)}
    # saturation / concentration
    one_m = 1 - z["R_p_pos"][c]
    r["ret_share_1mp_lt_0.01"] = float((one_m < 0.01).mean())
    r["ret_share_1mp_lt_0.05"] = float((one_m < 0.05).mean())
    srt = np.sort(loss)[::-1]
    r["ret_loss_share_top10pct"] = float(srt[: len(srt) // 10].sum() / srt.sum())
    r["ret_loss_share_top20pct"] = float(srt[: len(srt) // 5].sum() / srt.sum())
    g = np.sqrt(den)
    gs = np.sort(g)[::-1]
    r["ret_gradnorm_share_top10pct"] = float(gs[: len(gs) // 10].sum() / gs.sum())
    r["ret_gradsq_share_top10pct"] = float((gs[: len(gs) // 10] ** 2).sum() / (gs ** 2).sum())
    r["ret_eff_negatives_median"] = float(np.median(np.exp(z["R_h_neg"][c])))
    r["ret_n_neg_p_gt_1e-2_mean"] = float(z["R_n_gt_1e-2"][c].mean())
    r["ret_entropy_mean"] = float(z["R_entropy"][c].mean())
    tt = z["R_top_type"][c][:, 0]
    r["ret_top_negative_type"] = {RET[k]: float((tt == k).mean()) for k in range(1, 6)}
    # hardest negative's share of the negative mass
    tm = z["R_top_margin"][c]
    top1 = np.exp(tm[:, 0])
    alln = np.exp(np.clip(loss, 0, 50)) - 1  # sum_neg exp(l_j - l_pos)
    r["ret_top1_share_of_neg_mass_median"] = float(np.median(top1 / np.maximum(alln, 1e-30)))
    # library split (enveda-180 vs rest)
    from casmi.spectra import LIB_INDEX
    lib = z["R_lib_id"][c].astype(int)
    e180 = lib == LIB_INDEX["enveda-180"]
    r["e180_share_spectra"] = float(e180.mean())
    r["e180_share_ret_loss"] = float(loss[e180].sum() / loss.sum())
    # counterfactual: retrieval softmax with the mined (cross-only) slots kept
    s_c = z["R_counted"] > 0.5
    sm = z["S_mass"][s_c]
    if sm.shape[1] > 6 and z["S_count"][s_c][:, 6:].sum():
        sp = sm[:, 1:].sum(1)
        r["shadow_mass_share_of_neg"] = {RET[k]: float(sm[:, k].sum() / sp.sum()) for k in range(1, 8)}
        r["shadow_ret_loss_mean"] = float(z["S_loss"][s_c].mean())
        r["shadow_slots_mean"] = {RET[k]: float(z["S_count"][s_c][:, k].mean()) for k in (6, 7)}
        r["shadow_ret_acc"] = float((z["S_top_margin"][s_c][:, 0] < 0).mean())
    # cross head
    xl = z["X_loss"][c]
    xm = z["X_mass"][c]
    xc = z["X_count"][c]
    xn = xm[:, 1:].sum(1)
    r["x_loss_mean"] = float(xl.mean())
    r["x_loss_ci90"] = boot_ci(xl)
    r["x_acc"] = float((z["X_top_margin"][c][:, 0] < 0).mean())
    r["x_mass_share_of_neg"] = {XT[k]: float(xm[:, k].sum() / xn.sum()) for k in range(1, 4)}
    r["x_slots_mean"] = {XT[k]: float(xc[:, k].mean()) for k in range(1, 4)}
    r["x_mass_per_slot_rel_decoy"] = {XT[k]: float((xm[:, k].sum() / max(xc[:, k].sum(), 1)) /
                                                   (xm[:, 1].sum() / xc[:, 1].sum())) for k in range(1, 4)
                                      if xc[:, k].sum()}
    r["x_share_1mp_lt_0.05"] = float((1 - z["X_p_pos"][c] < 0.05).mean())
    r["x_loss_drop_if_type_removed_share"] = {XT[k]: float((xl - z["X_drop_loss"][c][:, k - 1]).sum() / xl.sum())
                                              for k in range(1, 4)}
    r["corr_ret_x_loss_spearman"] = float(spearman(loss, xl))
    # gradients (parameters)
    gj = json.loads((OUT / f"grams_{ck}.json").read_text())
    if not gj["batches"]:  # parameter-gradient pass not run for this checkpoint (see findings)
        r["param_grad"] = None
        return r, z
    names = gj["batches"][0]["surrogates"]
    tot = {}
    for grp in gj["groups"]:
        G = np.sum([np.array(b["gram"][grp]) for b in gj["batches"]], 0)  # summed Gram over batches (not averaged
        tot[grp] = G                                                         # gradients: per-batch inner products)
    pg = {}
    iR, iX = names.index("ret_loss:0"), names.index("x_loss:0")
    for grp, G in tot.items():
        if G[iR, iR] <= 0:
            continue
        d = {"ret_type_projection_share": {RET[int(n.split(':')[1])]: float(G[k, iR] / G[iR, iR])
                                           for k, n in enumerate(names) if n.startswith("ret:")},
             "x_type_projection_share": {XT[int(n.split(':')[1])]: float(G[k, iX] / G[iX, iX]) if G[iX, iX] > 0 else None
                                         for k, n in enumerate(names) if n.startswith("x:")},
             "x_over_ret_norm": float(np.sqrt(G[iX, iX] / G[iR, iR])),
             "cos_ret_x": float(G[iR, iX] / np.sqrt(G[iR, iR] * G[iX, iX])) if G[iX, iX] > 0 else None,
             "ret_parts_sum_check": float(sum(G[k, iR] for k, n in enumerate(names) if n.startswith("ret:")) / G[iR, iR])}
        # per-batch cosine (unsummed) for uncertainty
        cs = []
        for b in gj["batches"]:
            Gb = np.array(b["gram"][grp])
            if Gb[iR, iR] > 0 and Gb[iX, iX] > 0:
                cs.append(Gb[iR, iX] / np.sqrt(Gb[iR, iR] * Gb[iX, iX]))
        d["cos_ret_x_per_batch"] = [float(v) for v in cs]
        sh = [[np.array(b["gram"][grp])[k, iR] / np.array(b["gram"][grp])[iR, iR] for k, n in enumerate(names)
               if n.startswith("ret:")] for b in gj["batches"] if np.array(b["gram"][grp])[iR, iR] > 0]
        d["ret_type_projection_share_per_batch"] = {RET[int(n.split(':')[1])]: [float(v[i]) for v in sh]
                                                    for i, n in enumerate(x for x in names if x.startswith("ret:"))}
        pg[grp] = d
    r["param_grad"] = pg
    return r, z


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def main():
    S = {}
    Z = {}
    for ck in CKS:
        if (OUT / f"batches_{ck}.npz").exists():
            S[ck], Z[ck] = batch_summary(ck)
    pool = {}
    for part in ("ranks", "calib", "corr"):
        f = OUT / f"pool_results_{part}.json"
        if f.exists():
            pool |= json.loads(f.read_text())
    pool = pool if "calibration" in pool else None
    hists = json.loads((OUT / "pool_hists.json").read_text()) if (OUT / "pool_hists.json").exists() else None
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))

    # Figure 1: negative mass / loss / gradient shares by type, both checkpoints.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    types = RET[1:6]
    metrics = [("ret_mass_share_of_neg", "softmax mass"), ("ret_loss_drop_if_type_removed_share", "loss drop if removed"),
               ("ret_spec_grad_projection_share", "spectrum-emb grad"), ("ret_mol_grad_projection_share", "molecule-emb grad")]
    for ax, ck in zip(axes, CKS):
        if ck not in S:
            continue
        r = S[ck]
        x = np.arange(len(types))
        wdt = 0.8 / (len(metrics) + 1)
        for k, (m, lab) in enumerate(metrics):
            ax.bar(x + k * wdt, [r[m][t] for t in types], wdt, label=lab)
        pgv = (r["param_grad"] or {}).get("spec", {}).get("ret_type_projection_share")
        if pgv:
            ax.bar(x + len(metrics) * wdt, [pgv.get(t, 0) for t in types], wdt, label="param grad (spec enc.)")
        ax.set_xticks(x + 0.4 - wdt / 2, [f"{t}\n({r['ret_slots_mean'][t]:.0f} slots)" for t in types], fontsize=8)
        ax.set_title(f"{ck}: retrieval loss by negative type")
        ax.axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("share")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_negative_type_shares.png", dpi=130)
    plt.close(fig)

    # Figure 2: margin distributions, training negatives vs eval competitors (A3 inv).
    if hists and "mined8x" in Z:
        z = Z["mined8x"]
        bins = z["bins"]
        ctr = (bins[:-1] + bins[1:]) / 2
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        ax = axes[0]
        for k, lab in ((1, "train own same-formula decoys"), (2, "train batch same-formula"),
                       (5, "train batch far"), (6, "train mined sf (cf. retrieval)"), (7, "train mined foreign (cf.)")):
            h = (z["hist_s"] if k >= 6 else z["hist_r"])[k]
            if h.sum():
                ax.plot(ctr, h / h.sum() / 0.5, label=lab)
        for cat, ls in (("sf_db", "--"), ("sf_nondb", "--"), ("xf_db", ":"), ("xf_nondb", ":")):
            h = np.array(hists[f"m8_inv|{cat}|np"], float)
            ax.plot(ctr, h / h.sum() / 0.5, ls, label=f"eval np {cat}")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1)
        ax.set_xlim(-60, 20)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("retrieval logit margin (negative - positive), A3")
        ax.set_ylabel("density")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title("A3 retrieval: training negatives vs eval-pool competitors (np)")
        ax = axes[1]
        for k, lab in ((1, "train decoy"), (2, "train mined sf"), (3, "train mined foreign")):
            h = z["hist_x"][k]
            if h.sum():
                ax.plot(ctr, h / h.sum() / 0.5, label=lab)
        for cat, ls in (("sf_db", "--"), ("sf_nondb", "--"), ("xf_db", ":"), ("xf_nondb", ":")):
            h = np.array(hists[f"m8_xe|{cat}|np"], float)
            ax.plot(ctr, h / h.sum() / 0.5, ls, label=f"eval np {cat}")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1)
        ax.set_xlim(-40, 20)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("cross logit margin (negative - positive), A3")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title("A3 cross head")
        fig.tight_layout()
        fig.savefig(OUT / "fig_margin_train_vs_eval.png", dpi=130)
        plt.close(fig)

    # Figure 3: temperature (NLL vs tau) on eval pools, and training softmax saturation.
    if pool:
        taus = np.array(pool["taus"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        for k, col in (("m8_inv", "C0"), ("m8_xe", "C1"), ("m8_joint", "C2")):
            for scope, ls in (("all", "-"), ("sf", "--")):
                for pl_, mk in (("np", "o"), ("pub", "s"), ("e180", "^")):
                    v = pool["calibration"][k][scope][pl_]["nll"]
                    axes[0].plot(taus, v, ls, color=col, marker=mk, ms=3,
                                 label=f"{k} {scope} {pl_}" if pl_ == "np" or scope == "all" else None)
        axes[0].axvline(1, color="k", lw=0.5)
        axes[0].set_xlabel("temperature multiplier tau on the trained logits")
        axes[0].set_ylabel("mean NLL of the truth (nats)")
        axes[0].set_title("eval pools (truth present): NLL vs tau; solid all, dashed same-formula")
        axes[0].legend(fontsize=6, ncol=2)
        ax = axes[1]
        for ck in CKS:
            if ck in Z:
                z = Z[ck]
                c = z["R_counted"] > 0.5
                v = np.sort(1 - z["R_p_pos"][c])
                ax.plot(np.linspace(0, 1, len(v)), v, label=f"{ck} retrieval")
                v = np.sort(1 - z["X_p_pos"][c])
                ax.plot(np.linspace(0, 1, len(v)), v, "--", label=f"{ck} cross")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.set_xlabel("quantile of training spectra")
        ax.set_ylabel("1 - p(positive)  (= gradient weight)")
        ax.set_title("training softmax saturation (trained EMA weights, eval mode)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_temperature_saturation.png", dpi=130)
        plt.close(fig)

    # Figure 4: geometry spectra
    gp = OUT / "geometry.json"
    if gp.exists():
        g = json.loads(gp.read_text())
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ck, ls in (("frag", "-"), ("mined8x", "--")):
            if ck not in g:
                continue
            fgm = g[ck]["formula_groups"]
            for tower, col in (("mol", "C0"), ("spec", "C1")):
                lw = np.array(fgm[tower]["lam_within"])
                lb = np.array(fgm[tower]["lam_between"])
                axes[0].plot(np.arange(1, len(lw) + 1), lw, ls, color=col, label=f"{ck} {tower} within-formula")
                axes[0].plot(np.arange(1, len(lb) + 1), lb, ls, color=col, alpha=0.4, label=f"{ck} {tower} between")
            axes[1].plot(np.arange(1, len(fgm["logit_cum_curve"]) + 1), fgm["logit_cum_curve"], ls, color="C2",
                         label=f"{ck} within-group logit variance")
            axes[1].plot(np.arange(1, len(fgm["margin_cum_curve"]) + 1), fgm["margin_cum_curve"], ls, color="C3",
                         label=f"{ck} truth margin")
            pr = g[ck]["isomer_descriptor_probe"]
            ds = list(pr["mol"])
            x = np.arange(len(ds))
            off = 0 if ck == "frag" else 0.4
            axes[2].bar(x + off, [pr["mol"][d] for d in ds], 0.2, label=f"{ck} mol")
            axes[2].bar(x + off + 0.2, [pr["spec"][d] for d in ds], 0.2, label=f"{ck} spec")
            axes[2].set_xticks(x + 0.3, ds, rotation=45, fontsize=8)
        axes[0].set_yscale("log")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("component")
        axes[0].set_ylabel("variance")
        axes[0].set_title("eigen-spectra, formula groups (256 formulas x 8)")
        axes[0].legend(fontsize=6)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("top-k within-formula molecule directions")
        axes[1].set_ylabel("cumulative share")
        axes[1].set_title("where the within-formula score lives")
        axes[1].legend(fontsize=7)
        axes[2].set_ylabel("grouped-CV R2 (within-formula centred)")
        axes[2].set_title("isomer descriptors decodable from embeddings")
        axes[2].legend(fontsize=7)
        axes[2].axhline(0, color="k", lw=0.5)
        fig.tight_layout()
        fig.savefig(OUT / "fig_geometry.png", dpi=130)
        plt.close(fig)
    print(json.dumps(S, indent=1)[:6000])


if __name__ == "__main__":
    main()
