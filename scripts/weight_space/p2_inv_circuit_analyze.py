"""Phase-2 inv_circuit analysis (CPU): reads the probe outputs of `p2_inv_circuit_probe` and writes
OUT/analysis.json and figures. Structure-bootstrap (resampling held-out structures) 95% CIs throughout.

    uv run python -m scripts.weight_space.p2_inv_circuit_analyze
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from scripts.weight_space.inverse_common import ROOT
from scripts.weight_space.p2_inv_circuit_probe import CATS, HIST_BIN, LOSSES, MAIN, OUT

CK = ("frag", "mined8x")
NAME = {"frag": "W1 (v3_frag)", "mined8x": "A3 (v3_mined8x)"}
POPS = ("val", "npx")
B = 1000
RNG = np.random.default_rng(0)


def boot_weights(groups: np.ndarray, b: int = B) -> np.ndarray:
    """(b, S) structure-bootstrap multiplicities of each spectrum."""
    u, inv = np.unique(groups, return_inverse=True)
    cnt = RNG.multinomial(len(u), np.full(len(u), 1 / len(u)), size=b)  # (b, n_structures)
    return cnt[:, inv].astype(np.float64)


def ci(x: np.ndarray) -> list[float]:
    return [float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))]


def mean_ci(v: np.ndarray, W: np.ndarray) -> dict:
    bs = (W @ v) / W.sum(1)
    return {"mean": float(v.mean()), "ci": ci(bs)}


# ------------------------------------------------------------------ attention

def attention(ck: str, pop: str) -> dict:
    z = np.load(OUT / f"attn_{ck}_{pop}.npz")
    groups = z["spec_mol"]
    W = boot_weights(groups)
    rel = list(z["rel_names"])
    kc = list(z["kcls_names"])
    cc = list(z["ccls_names"])
    kcls = z["kcls"].astype(np.float64)  # (S, heads, K, 2)
    ccls = z["ccls"].astype(np.float64)
    loss = z["loss_acc"].astype(np.float64)  # (S, heads, nrel, 4, 2)
    ent = z["ent"].astype(np.float64)
    S, NH = kcls.shape[:2]
    H = 8
    out = {"n_spectra": int(S), "heads": []}

    def lift(arr, W_):  # arr (S, ..., 2) -> point lift and bootstrap
        num, den = arr[..., 0].reshape(S, -1), arr[..., 1].reshape(S, -1)
        point = num.sum(0) / np.maximum(den.sum(0), 1e-12)
        bn, bd = W_ @ num, W_ @ den
        return point.reshape(arr.shape[1:-1]), (bn / np.maximum(bd, 1e-12)).reshape((len(W_),) + arr.shape[1:-1])

    kl, kl_b = lift(kcls, W)
    cl, _ = lift(ccls, W)
    ll, ll_b = lift(loss, W)  # (heads, nrel, 4), (B, heads, nrel, 4)
    ie, ic = CATS.index("exact"), CATS.index("ctrl")
    inom, inei = CATS.index("nom"), CATS.index("neigh")
    main_i = [rel.index(k) for k in MAIN]
    fake_i = [rel.index(f"fake_{k}") for k in MAIN]
    # pooled exact / ctrl over MAIN losses: sum of att and unif over the 8 losses
    def pooled(idx, a, b_):
        num_a = loss[:, :, idx, a, 0].sum(2)
        den_a = loss[:, :, idx, a, 1].sum(2)
        num_b = loss[:, :, idx, b_, 0].sum(2)
        den_b = loss[:, :, idx, b_, 1].sum(2)
        pt = (num_a.sum(0) / den_a.sum(0)) / (num_b.sum(0) / den_b.sum(0))
        bs = ((W @ num_a) / (W @ den_a)) / ((W @ num_b) / (W @ den_b))
        return pt, bs
    ex_ratio, ex_b = pooled(main_i, ie, ic)
    fk_ratio, fk_b = pooled(fake_i, ie, ic)
    nom_ratio, nom_b = pooled(main_i, inom, inei)
    fnom_ratio, _ = pooled(fake_i, inom, inei)
    ent_mean = ent[..., 0].sum(0) / ent[..., 1].sum(0)
    nqueries = ent[..., 1].sum(0)  # peak queries per head
    mass = kcls[..., 0].sum(0) / nqueries[:, None]  # mean attention mass per peak query on each key class
    cmass = ccls[..., 0].sum(0) / S  # condition queries: one per spectrum
    iso_i = rel.index("13C")
    for j in range(NH):
        li, h = divmod(j, H)
        row = {"layer": li, "head": h, "entropy_norm": float(ent_mean[j]),
               "mass": {k: float(mass[j, i]) for i, k in enumerate(kc)},
               "lift": {k: float(kl[j, i]) for i, k in enumerate(kc)},
               "lift_ci": {k: ci(kl_b[:, j, i]) for i, k in enumerate(kc)},
               "cond_query_lift": {k: float(cl[j, i]) for i, k in enumerate(cc)},
               "cond_query_mass": {k: float(cmass[j, i]) for i, k in enumerate(cc)},
               "loss_exact_ctrl_pooled": float(ex_ratio[j]), "loss_exact_ctrl_pooled_ci": ci(ex_b[:, j]),
               "fake_exact_ctrl_pooled": float(fk_ratio[j]), "fake_exact_ctrl_pooled_ci": ci(fk_b[:, j]),
               "loss_nom_neigh_pooled": float(nom_ratio[j]), "loss_nom_neigh_pooled_ci": ci(nom_b[:, j]),
               "fake_nom_neigh_pooled": float(fnom_ratio[j]),
               "per_loss_exact_ctrl": {r: float(ll[j, i, ie] / max(ll[j, i, ic], 1e-12)) for i, r in enumerate(rel)},
               "per_loss_exact_lift": {r: float(ll[j, i, ie]) for i, r in enumerate(rel)},
               "per_loss_nom_neigh": {r: float(ll[j, i, inom] / max(ll[j, i, inei], 1e-12)) for i, r in enumerate(rel)},
               "isotope_exact_ctrl": float(ll[j, iso_i, ie] / max(ll[j, iso_i, ic], 1e-12))}
        row["labels"], row["primary"] = classify(row)
        out["heads"].append(row)
    # pair support: total uniform mass in exact main-loss pairs (number of query-key pairs weighted 1/n)
    out["exact_main_pairs_unifmass"] = float(loss[:, 0, main_i, ie, 1].sum())
    out["ctrl_main_pairs_unifmass"] = float(loss[:, 0, main_i, ic, 1].sum())
    # count of pairs by loss (exact): uniform-mass sums per loss (head-independent)
    out["exact_unifmass_by_loss"] = {r: float(loss[:, 0, i, ie, 1].sum()) for i, r in enumerate(rel)}
    out["norms"] = z["norms"].tolist()  # layer x [cond, peak] x (resid, attn, ffn, cos_attn, cos_ffn)
    return out, z


def classify(r: dict):
    m, lf = r["mass"], r["lift"]
    score = {}
    score["condition"] = m["cond"] / 0.25
    score["self"] = m["self"] / 0.25
    score["precursor"] = max(min(lf["prec_peak"] / 3, m["prec_peak"] / 0.1), lf["prec_loss_main"] / 2)
    score["intensity"] = max(lf["rank0"] / 3, lf["stronger"] / 1.5)
    score["local"] = lf["d<5"] / 2.5
    lo = r["loss_exact_ctrl_pooled_ci"][0]
    score["loss"] = (r["loss_exact_ctrl_pooled"] / 1.3) if lo > 1.1 else 0.0
    labels = [k for k, v in score.items() if v > 1]
    if not labels:
        return (["diffuse"] if r["entropy_norm"] > 0.85 else ["mixed"]), ("diffuse" if r["entropy_norm"] > 0.85 else "mixed")
    return labels, max(labels, key=lambda k: score[k])


def delta_lift_nominal(z, max_da=200):
    """Lift by nominal |delta| (1-Da bins centred on integers) per head: (heads, max_da+1)."""
    ha, hu = z["hist_att"].reshape(-1, z["hist_att"].shape[-1]), z["hist_u"]
    centers = (np.arange(len(hu)) + 0.5) * HIST_BIN
    nb = np.rint(centers).astype(int)
    keep = nb <= max_da
    A = np.zeros((ha.shape[0], max_da + 1))
    U = np.zeros(max_da + 1)
    for j in range(ha.shape[0]):
        A[j] = np.bincount(nb[keep], ha[j, keep], minlength=max_da + 1)
    U = np.bincount(nb[keep], hu[keep], minlength=max_da + 1)
    return A / np.maximum(U, 1e-12)[None], U


def synth(ck):
    z = np.load(OUT / f"synth_qk_{ck}.npz")
    dl, lg = z["deltas"].astype(np.float64), z["logit"].astype(np.float64)
    res = {}
    for name, m in LOSSES.items():
        if m > 149:
            continue
        rowz = []
        for h in range(lg.shape[0]):
            zs = []
            for sgn in (1, -1):
                c = sgn * m
                inner = np.abs(dl - c) < 0.003
                outer = (np.abs(dl - c) >= 0.03) & (np.abs(dl - c) < 0.1)
                zs.append((lg[h, inner].mean() - lg[h, outer].mean()) / max(lg[h, outer].std(), 1e-6))
            rowz.append(zs)
        res[name] = rowz
    # fake masses
    for name in MAIN:
        m = LOSSES[name] + 0.25
        if m > 149:
            continue
        rowz = []
        for h in range(lg.shape[0]):
            zs = []
            for sgn in (1, -1):
                c = sgn * m
                inner = np.abs(dl - c) < 0.003
                outer = (np.abs(dl - c) >= 0.03) & (np.abs(dl - c) < 0.1)
                zs.append((lg[h, inner].mean() - lg[h, outer].mean()) / max(lg[h, outer].std(), 1e-6))
            rowz.append(zs)
        res[f"fake_{name}"] = rowz
    res["logit_sd"] = lg.std(1).tolist()
    # high-pass (sub-Da) share: logit minus its 1-Da running mean
    k = 500
    ker = np.ones(k) / k
    hp = [float(np.var(lg[h] - np.convolve(lg[h], ker, mode="same")) / max(np.var(lg[h]), 1e-12)) for h in range(lg.shape[0])]
    res["subDa_var_share"] = hp
    return res, dl, lg


# ------------------------------------------------------------------ ranking

def rr_load(ck, pop):
    z = np.load(OUT / f"rr_{ck}_{pop}.npz")
    return z


def rank_block(ck: str, pop: str) -> dict:
    z = rr_load(ck, pop)
    W = boot_weights(z["spec_mol"])
    res = {}
    keys = [k for k in z.files if "|" in k]
    for k in keys:
        res[k] = mean_ci(z[k].astype(np.float64), W)

    def delta(a, b):
        d = z[a].astype(np.float64) - z[b].astype(np.float64)
        return mean_ci(d, W)
    dl = {}
    for prefix in ("val", "val_mixed"):
        L = [f"{prefix}|ret_L{i}" for i in range(6)] + [f"{prefix}|ret"]
        T = [f"{prefix}|ret_T{i}" for i in range(6)] + [f"{prefix}|ret"]
        X = [f"{prefix}|cross_L{i}" for i in range(6)] + [f"{prefix}|cross"]
        for nm, seq in (("logit", L), ("tuned", T), ("cross", X)):
            dl[f"{prefix}|{nm}_step"] = [delta(seq[i + 1], seq[i]) for i in range(len(seq) - 1)]
        for a, b in (("ret_condonly", "ret"), ("ret_condpart", "ret"), ("ret_resid", "ret"), ("probe_b", "probe_a"),
                     ("probe_p", "probe_a"), ("probe_c", "ret"), ("probe_a", "ret"), ("ret_int", "ret"),
                     ("cross_int", "cross"), ("sum_int", "sum"), ("ret_sub5", "ret"), ("cross_sub5", "cross"),
                     ("sum_sub5", "sum")):
            if f"{prefix}|{a}" in z.files:
                dl[f"{prefix}|{a}-{b}"] = delta(f"{prefix}|{a}", f"{prefix}|{b}")
    res["deltas"] = dl
    return res


# ------------------------------------------------------------------ cross DLA

OWN_GROUPS = {"init:q_in": ["q_in"], "init:ann": ["ann"], "init:frag_code": ["frag_code"], "init:frag_stat": ["frag_stat"],
              "init:frag_states": ["frag_states"], "cross_attn(cond->atoms)": ["X0.cross", "X1.cross"],
              "cond_ffn": ["X0.ffn", "X1.ffn"], "bias/resid": ["X0.attn_bias", "X1.attn_bias", "X0.attn_resid",
                                                              "X1.attn_resid", "const"]}


def dla(ck: str, pop: str) -> dict:
    z = np.load(OUT / f"dla_{ck}_{pop}.npz")
    dest = z["dest"]
    src = z["cand_src"][dest]
    spec = z["cand_spec"][dest]
    per = z["per_tok"].astype(np.float64)  # (P, 2, Lq)
    logit = z["logit"].astype(np.float64)
    xl = z["x_len"]
    Lq = per.shape[2]
    qmask = np.arange(Lq)[None] < xl[:, None]
    comp = {}
    for g, names in OWN_GROUPS.items():
        comp[g] = sum(z[f"own|{n}"].astype(np.float64) for n in names)
    comp["self(cond token value)"] = per[:, :, 0].sum(1)
    pk = (per[:, :, 1:] * qmask[:, None, 1:]).sum(1)  # (P, Lq-1) per peak, both layers
    comp["peaks_direct"] = pk.sum(1)
    total = sum(comp.values())
    res = {"recon_absdiff_max": float(np.abs(total - logit).max()), "n_pairs": int(len(logit))}
    # within-isomer-set variance decomposition (OWNER=0, DECOY=1 sources)
    iso = np.isin(src, (0, 1))
    def within(x):
        m = np.bincount(spec[iso], x[iso], minlength=spec.max() + 1) / np.maximum(np.bincount(spec[iso], minlength=spec.max() + 1), 1)
        return x[iso] - m[spec[iso]]
    lw = within(logit)
    res["within_var_share"] = {k: float((within(v) * lw).sum() / (lw * lw).sum()) for k, v in comp.items()}
    res["within_sd_logit"] = float(lw.std())
    res["between_spectrum_var_share"] = {}
    # per-peak margins: owner minus mean decoy (same spectrum, same peak positions)
    owner = np.flatnonzero(src == 0)
    dec = np.flatnonzero(src == 1)
    spec_owner = {int(spec[i]): i for i in owner}
    frag = z["frag"]
    ann = z["ann_matched"]
    qint = z["q_int"].astype(np.float64)
    rows = []
    for i in dec:
        s = int(spec[i])
        o = spec_owner.get(s)
        if o is None:
            continue
        n = int(xl[o]) - 1
        if n <= 0:
            continue
        mo, md = pk[o, :n], pk[i, :n]
        fo, fd = frag[o, 1:n + 1] > 0, frag[i, 1:n + 1] > 0
        rk = np.argsort(np.argsort(-qint[o, 1:n + 1]))
        rows.append((s, mo - md, fo, fd, rk, ann[o, 1:n + 1]))
    # aggregate by match status
    stat = {}
    for name, sel in (("owner_only", lambda fo, fd: fo & ~fd), ("decoy_only", lambda fo, fd: ~fo & fd),
                      ("both", lambda fo, fd: fo & fd), ("neither", lambda fo, fd: ~fo & ~fd)):
        vals, specs_ = [], []
        for s, mg, fo, fd, rk, an in rows:
            m = sel(fo, fd)
            vals.append(mg[m])
            specs_.append(np.full(m.sum(), s))
        v = np.concatenate(vals)
        sp = np.concatenate(specs_)
        stat[name] = {"mean_margin": float(v.mean()) if len(v) else float("nan"), "n": int(len(v)),
                      "share_of_peaks": float(len(v) / sum(len(r[1]) for r in rows))}
        if len(v):
            u, inv = np.unique(sp, return_inverse=True)
            sums = np.bincount(inv, v)
            cnts = np.bincount(inv)
            bs = []
            for _ in range(300):
                pick = RNG.integers(0, len(u), len(u))
                bs.append(sums[pick].sum() / cnts[pick].sum())
            stat[name]["ci"] = ci(np.array(bs))
    res["margin_by_match"] = stat
    # total margin decomposition: owner-only peaks' share of the summed direct peak margin
    tot_pk = sum(r[1].sum() for r in rows)
    res["peak_margin_share"] = {name: float(sum(r[1][sel(r[2], r[3])].sum() for r in rows) / tot_pk)
                                for name, sel in (("owner_only", lambda fo, fd: fo & ~fd), ("decoy_only", lambda fo, fd: ~fo & fd),
                                                  ("both", lambda fo, fd: fo & fd), ("neither", lambda fo, fd: ~fo & ~fd))}
    # margin per decoy, total, from each component group (mean over decoys)
    comp_margin = {}
    for k, v in comp.items():
        mm = [v[spec_owner[int(spec[i])]] - v[i] for i in dec if int(spec[i]) in spec_owner]
        comp_margin[k] = float(np.mean(mm))
    res["mean_margin_by_component"] = comp_margin
    # concentration by intensity rank: abs contribution share of top-10 among query peaks (owner pairs)
    absc, top10 = 0.0, 0.0
    rank_bins = np.zeros(7)
    edges = [0, 1, 3, 10, 20, 32, 48, 64]
    rank_margin = [[] for _ in range(7)]
    for o in owner:
        n = int(xl[o]) - 1
        if n <= 0:
            continue
        rk = np.argsort(np.argsort(-qint[o, 1:n + 1]))
        a = np.abs(pk[o, :n])
        absc += a.sum()
        top10 += a[rk < 10].sum()
        for b in range(7):
            rank_bins[b] += a[(rk >= edges[b]) & (rk < edges[b + 1])].sum()
    res["abs_peak_contrib_top10_share"] = float(top10 / absc)
    res["abs_peak_contrib_by_rank"] = {f"{edges[b]}-{edges[b + 1] - 1}": float(rank_bins[b] / absc) for b in range(7)}
    for s, mg, fo, fd, rk, an in rows:
        for b in range(7):
            m = (rk >= edges[b]) & (rk < edges[b + 1])
            rank_margin[b].append(mg[m].sum())
    res["peak_margin_by_rank"] = {f"{edges[b]}-{edges[b + 1] - 1}": float(np.sum(rank_margin[b]) / tot_pk) for b in range(7)}
    # D5: per-peak direct contribution by the pair's fragment-match code group (cuts), owner and decoy pairs
    cuts = np.where(frag > 0, (frag.astype(np.int64) - 1) // 10, -1)[:, 1:]  # (P, Lq-1): -1 none
    qm = qmask[:, 1:]
    by_code = {}
    for who, sel in (("owner", src == 0), ("decoy", src == 1)):
        for cname, cv in (("none", -1), ("0cut", 0), ("1cut", 1), ("2cut", 2), ("3cut", 3)):
            m = (cuts == cv) & qm & sel[:, None]
            if m.sum() == 0:
                continue
            vals = pk[m]
            sp_ = np.broadcast_to(spec[:, None], m.shape)[m]
            u, inv = np.unique(sp_, return_inverse=True)
            sums, cnts = np.bincount(inv, vals), np.bincount(inv)
            bs = [sums[pi].sum() / cnts[pi].sum() for pi in (RNG.integers(0, len(u), len(u)) for _ in range(300))]
            by_code[f"{who}|{cname}"] = {"mean": float(vals.mean()), "ci": ci(np.array(bs)), "n": int(m.sum())}
    res["contrib_by_code"] = by_code
    # match coverage: mean fraction of query peaks matched for owner vs decoys
    res["frag_matched_frac"] = {"owner": float(np.mean([r[2].mean() for r in rows])),
                                "decoy": float(np.mean([r[3].mean() for r in rows]))}
    return res


# ------------------------------------------------------------------ peak caps / Fourier

def caps(ck: str, pop: str) -> dict:
    a = np.load(OUT / f"caps_{ck}_{pop}.npy")
    n, nann, a64, a128, abig, s64, s128 = a.T
    has = nann > 0
    over64 = n > 64
    return {"n_spectra": int(len(a)), "median_peaks": float(np.median(n)), "p90_peaks": float(np.quantile(n, 0.9)),
            "frac_gt128": float((n > 128).mean()), "frac_gt64": float(over64.mean()),
            "ann_beyond64_share_all": float((a128 + abig).sum() / max(nann.sum(), 1)),
            "ann_beyond64_share_in_gt64": float((a128[over64] + abig[over64]).sum() / max(nann[over64].sum(), 1)),
            "ann_beyond128_share_all": float(abig.sum() / max(nann.sum(), 1)),
            "int_share_beyond64_mean_in_gt64": float(np.nanmean(s64[over64])) if over64.any() else 0.0,
            "int_share_beyond128_mean_in_gt128": float(np.nanmean(s128[n > 128])) if (n > 128).any() else 0.0,
            "frac_spectra_with_annotatable": float(has.mean())}


def fourier_static() -> dict:
    """Per-frequency activation-weighted first-layer energy (phase-1 probe json) and weight-update norms."""
    from scripts.weight_space.inverse_common import load_model
    res = {}
    periods = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), 64))
    for ck in CK:
        pj = json.loads((ROOT / f"data/tmp/weight_space_20261108/inverse/probe_{ck}.json").read_text())
        e = np.array(pj["feature_energy"]["peak_act_var"])
        m, _, init = load_model(ck, "cpu", init=True)
        Wt = m.state_dict()["spec.peak_in.0.weight"].float().numpy()
        W0 = init["spec.peak_in.0.weight"].float().numpy()
        dn = np.linalg.norm(Wt - W0, axis=0)
        w0n = np.linalg.norm(W0, axis=0)
        per = {}
        for bank in (0, 1):
            cols_s = bank * 128 + np.arange(64)
            cols_c = cols_s + 64
            per[f"bank{bank}_energy"] = (e[cols_s] + e[cols_c]).tolist()
            per[f"bank{bank}_dw_rel"] = ((dn[cols_s] + dn[cols_c]) / (w0n[cols_s] + w0n[cols_c])).tolist()
        tot = e[:256].sum()
        sub = periods < 0.005
        per["energy_share_period_lt5mDa"] = float(sum(e[b * 128 + np.flatnonzero(sub)].sum() + e[b * 128 + 64 + np.flatnonzero(sub)].sum() for b in (0, 1)) / tot)
        sub2 = periods < 0.01
        per["energy_share_period_lt10mDa"] = float(sum(e[b * 128 + np.flatnonzero(sub2)].sum() + e[b * 128 + 64 + np.flatnonzero(sub2)].sum() for b in (0, 1)) / tot)
        per["intensity_cols_energy_share"] = float(e[256:258].sum() / e.sum())
        per["n_freq_lt5mDa"] = int(sub.sum())
        res[ck] = per
    res["periods"] = periods.tolist()
    return res


# ------------------------------------------------------------------ job set 2 (p2_inv_circuit_relational)

def relational(ck: str, pop: str) -> dict:
    """Per head and relation set: raw-logit and double-centred-residual exact-minus-control differences with
    structure-bootstrap CIs; residual profile vs signed offset (pooled)."""
    z = np.load(OUT / f"rel_{ck}_{pop}.npz")
    W = boot_weights(z["spec_mol"])
    acc = z["acc"].astype(np.float64)  # (S, heads, sets, [exact, ctrl], [sum r, sum logit, n])
    sets = list(z["sets"])
    S, NH = acc.shape[:2]
    out = {"sets": sets, "heads": []}
    tot = np.einsum("bs,s...->b...", W, acc)  # (B, heads, sets, 2, 3)
    pt = acc.sum(0)

    def diff(t, col):  # exact mean minus control mean
        return t[..., 0, col] / np.maximum(t[..., 0, 2], 1e-12) - t[..., 1, col] / np.maximum(t[..., 1, 2], 1e-12)
    for h in range(NH):
        row = {"layer": h // 8, "head": h % 8}
        for j, s in enumerate(sets):
            for nm, col in (("resid", 0), ("raw", 1)):
                row[f"{s}|{nm}"] = float(diff(pt[h, j], col))
                row[f"{s}|{nm}_ci"] = ci(diff(tot[:, h, j], col))
            row[f"{s}|n_exact"] = float(pt[h, j, 0, 2])
            row[f"{s}|n_ctrl"] = float(pt[h, j, 1, 2])
            row[f"{s}|resid_share"] = row[f"{s}|resid"] / row[f"{s}|raw"] if abs(row[f"{s}|raw"]) > 1e-9 else float("nan")
        out["heads"].append(row)
    prof = z["prof"].astype(np.float64)  # (heads, sets, bins, 2)
    pb, hi = float(z["prof_bin"]), float(z["ctrl_hi"])
    centres = -hi + pb * (np.arange(prof.shape[2]) + 0.5)
    out["prof_centres"] = centres.tolist()
    out["prof"] = (prof[..., 0] / np.maximum(prof[..., 1], 1)).tolist()
    out["prof_n"] = prof[..., 1].tolist()
    # half-width of the MAIN residual profile around 0, per head: residual in |offset| bins, relative to the
    # mean over the control band (30-400 mDa)
    j = sets.index("MAIN")
    pr = prof[:, j, :, 0] / np.maximum(prof[:, j, :, 1], 1)
    ab = np.abs(centres)
    bands = [(0, 0.006), (0.006, 0.012), (0.012, 0.02), (0.02, 0.03), (0.03, 0.06), (0.06, 0.1), (0.1, 0.4)]
    out["MAIN_profile_bands"] = [[lo, hi_] for lo, hi_ in bands]
    out["MAIN_profile_band_resid"] = [
        [float((prof[h, j, (ab >= lo) & (ab < hi_), 0]).sum() / max(prof[h, j, (ab >= lo) & (ab < hi_), 1].sum(), 1))
         for lo, hi_ in bands] for h in range(NH)]
    del pr
    return out


def blocking(ck: str, pop: str) -> dict:
    z = np.load(OUT / f"block_{ck}_{pop}.npz")
    W = boot_weights(z["spec_mol"])
    res = {"frac_block_exact": float(z["frac_block_exact"]), "frac_block_fake": float(z["frac_block_fake"])}
    for prefix in ("val", "val_hard"):
        for sc in ("ret", "cross", "sum"):
            b = z[f"{prefix}|{sc}_base"].astype(np.float64)
            res[f"{prefix}|{sc}_base"] = mean_ci(b, W)
            for arm in ("block_exact", "block_fake", "fine"):
                res[f"{prefix}|{sc}_{arm}-base"] = mean_ci(z[f"{prefix}|{sc}_{arm}"].astype(np.float64) - b, W)
            res[f"{prefix}|{sc}_exact-fake"] = mean_ci(
                z[f"{prefix}|{sc}_block_exact"].astype(np.float64) - z[f"{prefix}|{sc}_block_fake"].astype(np.float64), W)
    # per-library condition-only prior vs chance (job set 1 rr file, chance from the isomer-set sizes)
    rp = OUT / f"rr_{ck}_{pop}.npz"
    if rp.exists():
        from casmi.spectra import LIB_INDEX
        inv = {v: k for k, v in LIB_INDEX.items()}
        r1 = np.load(rp)
        k = z["n_iso|val"]
        chance = np.array([np.mean(1.0 / np.arange(1, n + 1)) if n else np.nan for n in k])
        lib = r1["lib_id"]
        assert np.array_equal(r1["spec_mol"], z["spec_mol"])
        per = {}
        for li in np.unique(lib):
            m = lib == li
            per[inv.get(int(li), str(li))] = {
                "n": int(m.sum()), "chance": float(np.nanmean(chance[m])),
                **{nm: float(r1[f"val|{nm}"][m].mean()) for nm in ("ret_condonly", "ret", "cross", "sum", "cross_L0")}}
        res["per_lib"] = per
        res["chance_overall"] = float(np.nanmean(chance))
    return res


def chance_ann(pop: str) -> dict:
    z = np.load(OUT / f"chance_ann_{pop}.npz")
    a = z["ann"].astype(np.float64)  # (S, shifts, bins, [annotated, total])
    W = boot_weights(z["spec_mol"])
    sh = z["shifts"].tolist()
    res = {"shifts": sh, "bins": ["0-63", "64-127", ">=128"], "rate": [], "rate_ci": [], "shifted_over_true": [],
           "shifted_over_true_ci": []}
    tot = np.einsum("bs,s...->b...", W, a)
    rate = a.sum(0)[..., 0] / np.maximum(a.sum(0)[..., 1], 1)
    rb = tot[..., 0] / np.maximum(tot[..., 1], 1)
    res["rate"] = rate.tolist()
    res["rate_ci"] = [[ci(rb[:, i, b]) for b in range(rb.shape[2])] for i in range(rb.shape[1])]
    shifted = rate[1:].mean(0)
    res["shifted_over_true"] = (shifted / np.maximum(rate[0], 1e-12)).tolist()
    sb = rb[:, 1:].mean(1) / np.maximum(rb[:, 0], 1e-12)
    res["shifted_over_true_ci"] = [ci(sb[:, b]) for b in range(sb.shape[1])]
    res["n_peaks_per_bin"] = a.sum(0)[0, :, 1].tolist()
    # chance-corrected annotatable peaks beyond rank 64 (share of all chance-corrected annotatable peaks)
    excess = np.maximum(a.sum(0)[0, :, 0] - a.sum(0)[1:, :, 0].mean(0), 0)
    res["excess_annotated_per_bin"] = excess.tolist()
    res["excess_beyond64_share"] = float(excess[1:].sum() / max(excess.sum(), 1e-12))
    return res


def main():
    parts = sys.argv[1:] or ["attn", "rank", "dla", "caps", "fourier"]
    path = OUT / "analysis.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for ck in CK:
        for pop in POPS:
            key = f"{ck}|{pop}"
            if "attn" in parts and (OUT / f"attn_{ck}_{pop}.npz").exists():
                a, z = attention(ck, pop)
                lift_nom, U = delta_lift_nominal(z)
                a["delta_lift_nominal"] = lift_nom.tolist()
                a["delta_unif_nominal"] = U.tolist()
                res[f"attn|{key}"] = a
            if "rank" in parts and (OUT / f"rr_{ck}_{pop}.npz").exists():
                res[f"rank|{key}"] = rank_block(ck, pop)
            if "dla" in parts and (OUT / f"dla_{ck}_{pop}.npz").exists():
                res[f"dla|{key}"] = dla(ck, pop)
            if (OUT / f"probe_{ck}_{pop}.json").exists():
                res[f"probe|{key}"] = json.loads((OUT / f"probe_{ck}_{pop}.json").read_text())
            if "caps" in parts and (OUT / f"caps_{ck}_{pop}.npy").exists():
                res[f"caps|{key}"] = caps(ck, pop)
            if "rel" in parts and (OUT / f"rel_{ck}_{pop}.npz").exists():
                res[f"rel|{key}"] = relational(ck, pop)
            if "rel" in parts and (OUT / f"block_{ck}_{pop}.npz").exists():
                res[f"block|{key}"] = blocking(ck, pop)
        if "attn" in parts and (OUT / f"synth_qk_{ck}.npz").exists():
            res[f"synth|{ck}"] = synth(ck)[0]
    if "fourier" in parts:
        res["fourier"] = fourier_static()
    if "rel" in parts:
        for pop in POPS:
            if (OUT / f"chance_ann_{pop}.npz").exists():
                res[f"chance_ann|{pop}"] = chance_ann(pop)
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
