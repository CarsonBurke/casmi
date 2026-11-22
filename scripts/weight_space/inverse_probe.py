"""Activation probes of an inverse checkpoint on held-out spectra (native BF16 autocast, eager replicas).

Part A (spectrum encoder, every unique population spectrum): input-feature second moments (activation-
weighted first-layer energy per Fourier bank/band), condition-token composition, per-layer residual
norms and write norms, condition-token attention (entropy, self, by intensity rank and by distance to
the precursor), ReLU^2 unit activity, embedding covariance / principal directions, condition-factor
variance shares, the effect of test-like library conditioning on the embedding.

Part B (first `--pairs-batches` IsomerEval batches): exact direct-logit decompositions (LayerNorm and
normalisation linearised at their actual statistics, so components sum to the score) of
  - the retrieval score per candidate into spectrum-side components (condition inputs, each layer's
    attention / MLP write) and molecule-side components (fingerprint-MLP init of the global token,
    each graph layer's writes),
  - the cross logit into query inputs (spectrum state, annotation, fragment code / stats / pooled
    states) and each cross layer's writes;
plus cross-attention from queries to tower tokens (mass on the global token, entropy, concentration on
the matched fragment's atoms).

Replicas are checked against the model's own outputs (cosine / abs error reported).

    uv run python scripts/weight_space/inverse_probe.py --ckpt frag
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from inverse_common import OUT, build_population, load_model, log

AMP = torch.bfloat16


def attn_trace(layer, x, mask, queries=None):
    """TransformerBlock forward with its pieces: (out, attn_write, ffn_write, probs (B,H,Lq,L), ffn_pre)."""
    B, N, d = x.shape
    H = layer.heads
    h = layer.ln1(x)
    q, k, v = layer.qkv(h).view(B, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
    if layer.qk_norm:
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
    logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // H)
    if mask.dtype == torch.bool:
        logits = logits.masked_fill(~mask, -torch.inf)
    else:
        logits = logits + mask.float()
    p = torch.softmax(logits, -1)
    a = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, N, d)
    aw = layer.out(a)
    x1 = x + aw
    pre = layer.ffn[0](layer.ln2(x1))
    fw = layer.ffn[2](F.relu(pre).square())
    return x1 + fw, aw, fw, p, pre


def cross_trace(ca, x, kv, mask):
    P, Lq, d = x.shape
    H = ca.heads
    q = ca.q(ca.ln_q(x)).view(P, Lq, H, d // H).transpose(1, 2)
    k, v = ca.kv(ca.ln_kv(kv)).view(P, -1, 2, H, d // H).permute(2, 0, 3, 1, 4)
    if ca.qk_norm:
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
    logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // H)
    logits = logits.masked_fill(~mask, -torch.inf)
    p = torch.softmax(logits, -1)
    a = (p.to(v.dtype) @ v).transpose(1, 2).reshape(P, Lq, d)
    return ca.out(a), p


def ln_parts(ln, comps: list[torch.Tensor], total: torch.Tensor):
    """Exact decomposition of ln(total), total = sum(comps): per component gamma*(c - mean(c))/sigma, and beta."""
    t = total.float()
    sigma = torch.sqrt(t.var(-1, unbiased=False, keepdim=True) + ln.eps)
    g = ln.weight.float()
    return [g * (c.float() - c.float().mean(-1, keepdim=True)) / sigma for c in comps], ln.bias.float().expand_as(t)


def spec_trace(spec, batch, rec: bool = True):
    """Replica of SpectrumEncoder.encode recording condition-token components and per-layer statistics."""
    mz, inten, seg = batch["tok_mz"], batch["tok_int"], batch["tok_spec"].long()
    prec = batch["precursor_mz"]
    own = seg.clamp(min=0)
    loss = prec[own] - mz
    feats = torch.cat([spec.fourier(mz), spec.fourier(loss), inten[..., None],
                       torch.log(inten.clamp(min=1e-4))[..., None] / 10], -1)
    tok = spec.peak_in(feats)
    ce = batch["ce"]
    known = torch.isfinite(ce)
    has = known.any(1, keepdim=True).float()
    mean = torch.where(known, ce, torch.zeros_like(ce)).sum(1, keepdim=True) / known.sum(1, keepdim=True).clamp(min=1)
    spread = (torch.where(known, ce, -torch.inf).amax(1, keepdim=True) - torch.where(known, ce, torch.inf).amin(1, keepdim=True))
    spread = torch.where(has > 0, spread, torch.zeros_like(spread))
    cond_feats = torch.cat([spec.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()], -1)
    adduct = torch.where(batch["adduct_id"] >= 0, batch["adduct_id"], spec.adduct.num_embeddings - 1)
    lib = torch.where(spec.lib_seen[batch["lib_id"]], batch["lib_id"], spec.unseen_lib)
    parts = {"cond_mlp": spec.cond(cond_feats), "adduct": spec.adduct(adduct), "domain": spec.domain(batch["domain_id"]),
             "lib": spec.lib(lib)}
    c = parts["cond_mlp"] + parts["adduct"] + parts["domain"] + parts["lib"]
    x = torch.where(batch["tok_cond"][..., None], c[own], tok)
    allowed = (seg[:, :, None] == seg[:, None, :])[:, None]
    R, L, d = x.shape
    ctok = batch["spec_tok"].long()  # flat index of each spectrum's condition token
    comps = {k: v for k, v in parts.items()}
    layers = []
    for li, layer in enumerate(spec.layers):
        xin = x
        x, aw, fw, p, pre = attn_trace(layer, x, allowed)
        comps[f"L{li}.attn"] = aw.flatten(0, 1)[ctok]
        comps[f"L{li}.ffn"] = fw.flatten(0, 1)[ctok]
        layers.append({"xin": xin, "aw": aw, "fw": fw, "p": p, "pre": pre})
    final = x.flatten(0, 1)[ctok]
    raw = spec.out(spec.ln(final))
    return {"feats": feats, "cond_feats": cond_feats, "parts": parts, "comps": comps, "layers": layers, "final": final,
            "raw": raw, "emb": F.normalize(raw.float(), dim=-1), "tokens": spec.ln(x).flatten(0, 1), "ctok": ctok,
            "seg": seg, "allowed": allowed}


def decompose_out(ln, lin, comps: dict, final: torch.Tensor):
    """Component contributions to the raw output lin(ln(final)); returns (dict name -> (n, d_out), const)."""
    names = list(comps)
    parts, beta = ln_parts(ln, [comps[k] for k in names], final)
    W = lin.weight.float()
    with torch.autocast("cuda", enabled=False):  # attribution arithmetic in fp32 (the traced states are BF16 runs)
        out = {k: p @ W.T for k, p in zip(names, parts)}
        const = beta @ W.T + lin.bias.float()
    return out, const


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--population", default="val", choices=("val", "npx"))
    ap.add_argument("--pairs-batches", type=int, default=10)
    args = ap.parse_args()
    from casmi.inverse.model import annotation_features
    from casmi.inverse.train import DECOY, FOREIGN, HARD, OWNER

    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    spectra, mols, ev, shape = build_population(cfg, population=args.population)
    spec = model.spec
    res = {"ckpt": args.ckpt, "population": args.population}
    specs = ev.specs  # unique spectra
    lib_id = np.asarray(spectra.lib_id)[specs]
    dom_id = np.asarray(spectra.meta["domain_id"])[specs]
    add_id = np.asarray(spectra.adduct_id)[specs]
    prec = np.asarray(spectra.precursor_mz)[specs]
    log(f"{len(specs)} spectra ({time.time() - t0:.0f}s)")

    # ---------------- Part A: spectrum encoder over all unique spectra ----------------
    nl, H = len(spec.layers), spec.layers[0].heads
    acc = {"f1": torch.zeros(258, device=device, dtype=torch.float64), "f2": torch.zeros(258, device=device, dtype=torch.float64),
           "ntok": 0, "c1": torch.zeros(132, device=device, dtype=torch.float64), "c2": torch.zeros(132, device=device, dtype=torch.float64),
           "cond_out1": torch.zeros(384, device=device, dtype=torch.float64)}
    ffn_active = torch.zeros(nl, 2, 4 * 384, device=device, dtype=torch.float64)  # [cond, peak] counts of pre > 0
    ffn_energy = torch.zeros(nl, 2, 4 * 384, device=device, dtype=torch.float64)
    ntok = torch.zeros(2, device=device, dtype=torch.float64)
    norms = {k: torch.zeros(nl + 1, 2, device=device, dtype=torch.float64) for k in ("resid", "attn", "ffn")}
    # Condition-token attention statistics per layer x head.
    att = {k: torch.zeros(nl, H, device=device, dtype=torch.float64) for k in
           ("entropy", "self", "top1", "top5", "top16", "near_prec", "low_mass", "eff_n", "peak_to_cond", "peak_entropy")}
    att_rank = torch.zeros(nl, H, 8, device=device, dtype=torch.float64)  # attention mass by intensity-rank octile
    att_relmz = torch.zeros(nl, H, 10, device=device, dtype=torch.float64)  # by m/z / precursor decile
    n_spec = 0
    emb_all, raw_all, unk_cos, final_all = [], [], [], []
    comp_norm = {}
    B = 200
    with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
        for a in range(0, len(specs), B):
            ids = specs[a:a + B].tolist()
            buf, _ = shape.collate(spectra, ids, None)
            v = shape.views(buf.to(device))
            assert bool(v["spec_valid"][:len(ids)].all()), "a probe spectrum did not fit"
            batch = {k: t for k, t in v.items()}
            for k in ("spec_tok", "adduct_id", "domain_id", "lib_id"):
                batch[k] = batch[k][:len(ids)]
            batch["precursor_mz"], batch["ce"] = batch["precursor_mz"][:len(ids)], batch["ce"][:len(ids)]
            tr = spec_trace(spec, batch)
            ref = spec.encode(batch)[0]
            if a == 0:
                res["replica_check_spec_cos_min"] = float((ref.float() * tr["emb"]).sum(-1).min())
            real = batch["tok_spec"] >= 0
            peak = real & ~batch["tok_cond"]
            f = tr["feats"][peak].double()
            acc["f1"] += f.sum(0)
            acc["f2"] += (f * f).sum(0)
            acc["ntok"] += int(peak.sum())
            cf = tr["cond_feats"].double()
            acc["c1"] += cf.sum(0)
            acc["c2"] += (cf * cf).sum(0)
            acc["cond_out1"] += tr["parts"]["cond_mlp"].double().sum(0)
            for k, t in tr["parts"].items():
                comp_norm.setdefault(k, []).append(t.float().norm(dim=-1).cpu())
            emb_all.append(tr["emb"].cpu())
            raw_all.append(tr["raw"].float().cpu())
            final_all.append(spec.ln(tr["final"]).float().cpu())
            # library swap: what the test gets
            seen = spec.lib_seen.clone()
            spec.lib_seen.zero_()
            unk = spec.encode(batch)[0].float()
            spec.lib_seen.copy_(seen)
            unk_cos.append((unk * tr["emb"]).sum(-1).cpu())
            # per layer statistics
            seg = tr["seg"]
            cond_mask, peak_mask = batch["tok_cond"] & real, peak
            # intensity rank within spectrum, relative m/z and near-precursor flags per token
            inten = batch["tok_int"].float()
            same = (seg[:, :, None] == seg[:, None, :]) & peak[:, None, :]
            rank = ((inten[:, None, :] > inten[:, :, None]) & same).sum(-1)  # number of stronger peaks in own spectrum
            npk = same.sum(-1).clamp(min=1)
            own = seg.clamp(min=0)
            pm = batch["precursor_mz"][own].float()
            rel = (batch["tok_mz"].float() / pm).clamp(0, 0.9999)
            near = (pm - batch["tok_mz"].float()).abs() < 1.5
            low = batch["tok_mz"].float() < 0.3 * pm
            for li, Ld in enumerate(tr["layers"]):
                for j, m in enumerate((cond_mask, peak_mask)):
                    ntok_j = m.sum().double()
                    norms["resid"][li, j] += Ld["xin"].float().norm(dim=-1)[m].double().sum()
                    norms["attn"][li, j] += Ld["aw"].float().norm(dim=-1)[m].double().sum()
                    norms["ffn"][li, j] += Ld["fw"].float().norm(dim=-1)[m].double().sum()
                    pre = Ld["pre"][m].float()
                    ffn_active[li, j] += (pre > 0).double().sum(0)
                    ffn_energy[li, j] += F.relu(pre).square().double().sum(0)
                    if li == 0:
                        ntok[j] += ntok_j
                p = Ld["p"]  # (R, H, L, L) float
                pc = p.permute(0, 2, 1, 3)[cond_mask]  # (S, H, L) attention of each condition token
                key_peak = peak_mask[cond_mask.nonzero()[:, 0]]  # (S, L) keys that are peaks of the same row
                cr, cl = cond_mask.nonzero(as_tuple=True)
                kr = rank[cr]  # (S, L)
                pk = pc * key_peak[:, None, :]
                ent = -(pc * torch.log(pc.clamp(min=1e-12))).sum(-1)
                att["entropy"][li] += ent.double().sum(0)
                att["eff_n"][li] += torch.exp(ent).double().sum(0)
                att["self"][li] += pc[torch.arange(len(cl)), :, cl].double().sum(0)
                for name, kk in (("top1", 1), ("top5", 5), ("top16", 16)):
                    att[name][li] += (pk * (kr < kk)[:, None, :]).sum(-1).double().sum(0)
                att["near_prec"][li] += (pk * near[cr][:, None, :]).sum(-1).double().sum(0)
                att["low_mass"][li] += (pk * low[cr][:, None, :]).sum(-1).double().sum(0)
                oct_ = (kr.float() / npk[cr].float() * 8).long().clamp(max=7)
                dec = (rel[cr] * 10).long()
                for o in range(8):
                    att_rank[li, :, o] += (pk * (oct_ == o)[:, None, :]).sum(-1).double().sum(0)
                for o in range(10):
                    att_relmz[li, :, o] += (pk * (dec == o)[:, None, :]).sum(-1).double().sum(0)
                # peaks reading the condition token
                pp = p.permute(0, 2, 1, 3)[peak_mask]  # (T, H, L)
                pr, pl_ = peak_mask.nonzero(as_tuple=True)
                cpos = (batch["tok_cond"][pr] & (seg[pr] == seg[pr, pl_][:, None]))  # (T, L) own condition token
                att["peak_to_cond"][li] += (pp * cpos[:, None, :]).sum(-1).double().sum(0) / max(1, 1)
                att["peak_entropy"][li] += (-(pp * torch.log(pp.clamp(min=1e-12))).sum(-1)).double().sum(0)
            n_spec += len(ids)
    nt = acc["ntok"]
    f_mean, f_m2 = (acc["f1"] / nt).cpu().numpy(), (acc["f2"] / nt).cpu().numpy()
    c_mean, c_m2 = (acc["c1"] / n_spec).cpu().numpy(), (acc["c2"] / n_spec).cpu().numpy()
    W1 = spec.peak_in[0].weight.float().cpu().numpy()
    Wc = spec.cond[0].weight.float().cpu().numpy()
    colsq, colsq_c = (W1 ** 2).sum(0), (Wc ** 2).sum(0)
    res["feature_energy"] = {"peak_weight_only": colsq.tolist(), "peak_act_m2": (colsq * f_m2).tolist(),
                             "peak_act_var": (colsq * (f_m2 - f_mean ** 2)).tolist(),
                             "cond_weight_only": colsq_c.tolist(), "cond_act_var": (colsq_c * (c_m2 - c_mean ** 2)).tolist(),
                             "cond_act_m2": (colsq_c * c_m2).tolist()}
    res["cond_components_norm_mean"] = {k: float(torch.cat(v).mean()) for k, v in comp_norm.items()}
    res["layer_norms"] = {k: (v / torch.stack([ntok] * (nl + 1))).cpu().numpy()[:nl].tolist() for k, v in norms.items()}
    act = (ffn_active / ntok[None, :, None]).cpu().numpy()
    en = (ffn_energy / ntok[None, :, None]).cpu().numpy()
    res["ffn"] = {"dead_all_tokens": [int(((ffn_active[l].sum(0)) == 0).sum()) for l in range(nl)],
                  "rare_lt_1e-3": [int(((ffn_active[l].sum(0) / ntok.sum()) < 1e-3).sum()) for l in range(nl)],
                  "always_gt_0.99": [int(((ffn_active[l].sum(0) / ntok.sum()) > 0.99).sum()) for l in range(nl)],
                  "mean_active_frac_cond": act[:, 0].mean(1).tolist(), "mean_active_frac_peak": act[:, 1].mean(1).tolist(),
                  "energy_participation": [float(en[l].sum(0).sum() ** 2 / (en[l].sum(0) ** 2).sum()) for l in range(nl)],
                  "cond_only_units": [int(((act[l, 0] > 0.05) & (act[l, 1] < 0.001)).sum()) for l in range(nl)]}
    np.save(OUT / f"ffn_active_{args.ckpt}.npy", act)
    res["cond_attention"] = {k: (v / (n_spec if not k.startswith("peak") else ntok[1])).cpu().numpy().tolist()
                             for k, v in att.items()}
    res["cond_attention_by_rank_octile"] = (att_rank / n_spec).cpu().numpy().tolist()
    res["cond_attention_by_relmz_decile"] = (att_relmz / n_spec).cpu().numpy().tolist()
    emb = torch.cat(emb_all).double()
    raw = torch.cat(raw_all).double()
    fin = torch.cat(final_all).double()

    def pr(X):
        Xc = X - X.mean(0)
        ev_ = torch.linalg.eigvalsh(Xc.T @ Xc / len(X)).clamp(min=0).flip(0)
        return {"participation": float(ev_.sum() ** 2 / (ev_ ** 2).sum()), "top1": float(ev_[0] / ev_.sum()),
                "top10": float(ev_[:10].sum() / ev_.sum()), "n90": int((torch.cumsum(ev_, 0) / ev_.sum() < 0.9).sum() + 1),
                "mean_norm_sq_share": float((X.mean(0) ** 2).sum() / (X ** 2).sum(1).mean())}

    res["spec_emb_cov"] = pr(emb)
    res["spec_raw_cov"] = pr(raw)
    Xc = raw - raw.mean(0)
    evals, evecs = torch.linalg.eigh(Xc.T @ Xc / len(raw))
    pcs = evecs.flip(1)[:, :32].float().numpy()
    # Condition-factor variance shares (one-way between-group variance / total) of embedding and final state
    def share(X, g):
        Xc = X - X.mean(0)
        tot = (Xc ** 2).sum()
        bt = 0.0
        for u in np.unique(g):
            sel = torch.from_numpy(g == u)
            bt += sel.sum() * (Xc[sel].mean(0) ** 2).sum()
        return float(bt / tot)
    combo = lib_id.astype(np.int64) * 10000 + dom_id.astype(np.int64) * 100 + add_id.astype(np.int64)
    mass_bin = np.digitize(prec, np.quantile(prec, np.linspace(0, 1, 21)[1:-1]))
    res["factor_share"] = {w: {f: share(X, g) for f, g in (("lib", lib_id), ("domain", dom_id), ("adduct", add_id),
                                                           ("combo", combo), ("precursor_20bin", mass_bin))}
                           for w, X in (("embedding", emb), ("final_cond_state", fin))}
    uc = torch.cat(unk_cos).numpy()
    res["lib_unknown_emb_cos"] = {"mean": float(uc.mean()), "p10": float(np.quantile(uc, 0.1)), "min": float(uc.min()),
                                  "by_lib": {int(l): float(uc[lib_id == l].mean()) for l in np.unique(lib_id)}}
    # linear probe: precursor m/z and truth formula element counts from the unit embedding (structure-split ridge)
    from casmi.inverse.train import OWNER as _O
    form = mols.formulas[_O][spectra.mol_id[specs]]
    rng = np.random.default_rng(0)
    um = np.unique(spectra.mol_id[specs])
    test_m = set(rng.choice(um, len(um) // 3, replace=False).tolist())
    te = np.array([m in test_m for m in spectra.mol_id[specs]])
    X = emb.numpy()
    Xtr, Xte = X[~te], X[te]

    def ridge(y, lam=1e-2):
        A = np.c_[Xtr, np.ones(len(Xtr))]
        w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ y[~te])
        pred = np.c_[Xte, np.ones(len(Xte))] @ w
        return float(1 - ((pred - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    res["probe_r2_spec_emb"] = {"precursor_mz": ridge(prec), **{f"elem{e}": ridge(form[:, e].astype(float))
                                                                 for e in range(min(8, form.shape[1]))}}
    np.savez(OUT / f"probe_{args.ckpt}{'_npx' if args.population == 'npx' else ''}.npz", peak_mean=f_mean, cond_mean=c_mean,
             spec_pcs=pcs, spec_raw_mean=raw.mean(0).float().numpy(),
             cond_out_mean=(acc["cond_out1"] / n_spec).cpu().numpy(), emb=emb.float().numpy(), specs=specs, unk_cos=uc)
    log(f"part A done ({time.time() - t0:.0f}s)")
    (OUT / f"probe_{args.ckpt}{'_npx' if args.population == 'npx' else ''}.json").write_text(json.dumps(res, indent=1))

    # ---------------- Part B: pairs: retrieval / cross decompositions ----------------
    from torch.utils.data import DataLoader
    loader = DataLoader(ev, batch_size=None, shuffle=False, num_workers=12)
    rows = []
    xattn = {k: torch.zeros(len(model.cross.cross), 2, 8, device=device, dtype=torch.float64) for k in ("glob", "entropy", "n")}
    xattn.update({k: torch.zeros(len(model.cross.cross), 8, device=device, dtype=torch.float64) for k in ("frag_focus", "frag_mass")})
    qnorm = {}
    check = {}
    C = ev.C
    with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
        for bno, item in enumerate(loader):
            if bno >= args.pairs_batches:
                break
            v = shape.views(item["buf"].to(device))
            batch = dict(v)
            units = ev.units[ev.plans[item["index"]]]
            nU = len(units)
            ref = model(batch)
            tr = spec_trace(spec, batch)
            sp = tr["emb"]
            # molecule side
            tower = model.mol
            glob = tower.fp.features(batch["fp_idx"], batch["fp_val"], batch["fp_row"], batch["mol_valid"].shape[0])
            g = tower.graph
            from casmi.forward.model import embed_sum
            from casmi.molgraph import graph_pairs
            xg = embed_sum(batch["g_feat"].long(), g.atom_emb)
            gt = glob[batch["g_mol"].long()]
            pair = graph_pairs(batch).long()
            xg = torch.where((batch["g_kind"].long() == 1)[:, None], gt.to(xg.dtype), xg).view(*pair.shape[:2], -1)
            bias = g.attention_bias(pair, xg.dtype)
            mt = batch["g_mol_tok"].long()
            mcomps = {"fp_init": glob.float()}
            atom_norm = xg.float().norm(dim=-1)[(batch["g_kind"].view(xg.shape[:2]) == 0) & (batch["g_mol"].view(xg.shape[:2]) >= 0)]
            for li, layer in enumerate(g.layers):
                xg, aw, fw, p, pre = attn_trace(layer, xg, bias)
                mcomps[f"G{li}.attn"] = aw.flatten(0, 1)[mt].float()
                mcomps[f"G{li}.ffn"] = fw.flatten(0, 1)[mt].float()
            gfin = xg.flatten(0, 1)[mt]
            mol_raw = tower.out(g.ln(gfin)).float()
            mol = F.normalize(mol_raw, dim=-1)
            # pair indexing
            u = torch.from_numpy(np.repeat(np.arange(nU), units[:, 2] - units[:, 1])).to(device)
            cc = torch.from_numpy(np.concatenate([np.arange(b - a) for _, a, b in units])).to(device)
            dest = np.concatenate([np.arange(a, b) for _, a, b in units])
            slot = u * C + cc
            if bno == 0:
                check["mol_cos_min"] = float((mol[slot] * ref["mol"][slot].float()).sum(-1).min())
            # retrieval decomposition: score = scale * s . m
            scale = model.scale().float()
            sdec, sconst = decompose_out(spec.ln, spec.out, tr["comps"], tr["final"])
            snorm = tr["raw"].float().norm(dim=-1, keepdim=True)
            mdec, mconst = decompose_out(g.ln, tower.out, mcomps, gfin)
            mnorm = mol_raw.norm(dim=-1, keepdim=True)
            m_pair = mol[slot]
            s_pair = sp[u]
            r = {"dest": dest, "u_spec": units[u.cpu().numpy(), 0]}
            for k, t in sdec.items():
                r[f"S:{k}"] = (scale * (t[u] / snorm[u]) * m_pair).sum(-1).cpu().numpy()
            r["S:const"] = (scale * (sconst[u] / snorm[u]) * m_pair).sum(-1).cpu().numpy()
            for k, t in mdec.items():
                r[f"M:{k}"] = (scale * (t[slot] / mnorm[slot]) * s_pair).sum(-1).cpu().numpy()
            r["M:const"] = (scale * (mconst[slot] / mnorm[slot]) * s_pair).sum(-1).cpu().numpy()
            r["bi"] = (scale * (s_pair * m_pair).sum(-1)).cpu().numpy()
            # cross head replica
            cross = model.cross
            S, Lq = batch["x_tok"].shape
            states = model.mol(batch, batch["mol_valid"].shape[0])[1]
            valid = torch.arange(states.shape[1], device=device) < batch["g_len"][:, None]
            qtok = tr["tokens"][batch["x_tok"].long()][:, None]
            ann = batch["x_ann"]
            qparts = {"q_in": cross.q_in(qtok).expand(-1, C, -1, -1).flatten(0, 1),
                      "ann": cross.ann_in(annotation_features(ann)).flatten(0, 1),
                      "frag_code": cross.frag_in(batch["x_frag"].long()).flatten(0, 1),
                      "frag_stat": cross.frag_stat(batch["x_fstat"]).flatten(0, 1)}
            annf = annotation_features(ann).flatten(0, 1)
            ann_err = cross.ann_in.weight[:, 69].float()[None, None] * annf[..., 69:70].float()
            x = sum(qparts.values())
            P = S * C
            kv, kv_valid = states[:P], valid[:P]
            atoms = batch["x_fatoms"].flatten(0, 1)
            inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]
            matched = inside.any(-1, keepdim=True)
            at = kv_valid.clone()
            at[:, 0] = False
            rest = at[:, None] & ~inside & matched
            members = torch.stack([inside, rest], 1).to(kv.dtype)
            pooled = members @ kv[:, None] / members.sum(-1, keepdim=True).clamp(min=1)
            qparts["frag_states"] = cross.frag_states(cross.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
            x = x + qparts["frag_states"]
            x_valid = (torch.arange(Lq, device=device) < batch["x_len"][:, None])[:, None].expand(S, C, Lq).flatten(0, 1)
            xcomps = {k: t[:, 0] for k, t in qparts.items()}
            xcomps["ann_err"] = ann_err[:, 0]
            xcomps["ann"] = xcomps["ann"] - ann_err[:, 0]
            for li, (ca, blk) in enumerate(zip(cross.cross, cross.blocks)):
                cw, pa = cross_trace(ca, x, kv, kv_valid[:, None, None, :])
                x = x + cw
                xcomps[f"X{li}.cross"] = cw[:, 0]
                x, aw, fw, _, _ = attn_trace(blk, x, x_valid[:, None, None, :])
                xcomps[f"X{li}.attn"], xcomps[f"X{li}.ffn"] = aw[:, 0], fw[:, 0]
                # attention statistics over valid pairs/queries (index 0 = condition token, 1 = peaks)
                pv = (ev_pair := torch.zeros(P, dtype=torch.bool, device=device))
                pv[slot] = True
                qv = x_valid & pv[:, None]
                for j, qm in enumerate((qv & (torch.arange(Lq, device=device) == 0), qv & (torch.arange(Lq, device=device) > 0))):
                    pq = pa.permute(0, 2, 1, 3)[qm].float()  # (T, H, Lk)
                    xattn["glob"][li, j] += pq[..., 0].double().sum(0)
                    xattn["entropy"][li, j] += (-(pq * torch.log(pq.clamp(min=1e-12))).sum(-1)).double().sum(0)
                    xattn["n"][li, j] += qm.sum().double()
                    if j == 1:
                        ins = inside[qm]  # (T, Lk)
                        has = ins.any(-1)
                        frac = ins.float().sum(-1) / kv_valid[qm.nonzero()[:, 0]].float().sum(-1).clamp(min=1)
                        mass = (pq * ins[:, None, :]).sum(-1)  # (T, H)
                        xattn["frag_mass"][li] += mass[has].double().sum(0)
                        xattn["frag_focus"][li] += (mass[has] / frac[has, None].clamp(min=1e-3)).double().sum(0)
                        xattn.setdefault("n_frag", torch.zeros(2, device=device, dtype=torch.float64))[li] += has.sum()
            for k, t in qparts.items():
                m = x_valid & torch.zeros(P, dtype=torch.bool, device=device).index_fill_(0, slot, True)[:, None]
                qnorm.setdefault(k, []).append(t.float().norm(dim=-1)[m].cpu())
            qnorm.setdefault("ann_err", []).append(ann_err.float().norm(dim=-1)[x_valid].cpu())
            xfin = x[:, 0].float()
            names = list(xcomps)
            parts, beta = ln_parts(cross.ln, [xcomps[k] for k in names], xfin)
            w = cross.score.weight.float()[0]
            for k, p_ in zip(names, parts):
                r[f"X:{k}"] = (p_.float() * w).sum(-1)[slot].cpu().numpy()
            r["X:const"] = ((beta.float() * w).sum(-1) + cross.score.bias.float())[slot].cpu().numpy()
            r["xe"] = (cross.score(cross.ln(xfin)).squeeze(-1))[slot].float().cpu().numpy()
            if bno == 0:
                check["cross_absdiff_max"] = float((r["xe"] - ref["cross"].flatten()[slot].float().cpu().numpy()).__abs__().max())
                check["bi_vs_parts_absdiff"] = float(np.abs(r["bi"] - sum(r[k] for k in r if k.startswith("S:"))).max())
                check["bi_vs_mparts_absdiff"] = float(np.abs(r["bi"] - sum(r[k] for k in r if k.startswith("M:"))).max())
                check["xe_vs_parts_absdiff"] = float(np.abs(r["xe"] - sum(r[k] for k in r if k.startswith("X:"))).max())
            rows.append(r)
            res.setdefault("atom_token_norm_mean", []).append(float(atom_norm.mean()))
            res.setdefault("fp_init_norm_mean", []).append(float(glob.float().norm(dim=-1)[batch["mol_valid"]].mean()))
            log(f"pairs batch {bno} ({time.time() - t0:.0f}s)")
    res["replica_checks"] = check
    keys = rows[0].keys()
    cat = {k: np.concatenate([r[k] for r in rows]) for k in keys}
    np.savez_compressed(OUT / f"dla_{args.ckpt}{'_npx' if args.population == 'npx' else ''}.npz", **cat)
    n = xattn["n"].clamp(min=1)
    res["cross_attention"] = {"glob_mass": (xattn["glob"] / n).cpu().numpy().tolist(),
                              "entropy": (xattn["entropy"] / n).cpu().numpy().tolist(),
                              "frag_mass_peaks": (xattn["frag_mass"] / xattn["n_frag"][:, None].clamp(min=1)).cpu().numpy().tolist(),
                              "frag_focus_peaks": (xattn["frag_focus"] / xattn["n_frag"][:, None].clamp(min=1)).cpu().numpy().tolist(),
                              "axes": "layer x [cond_query, peak_queries] x head (glob, entropy); layer x head (frag_*)"}
    res["cross_query_part_norm_mean"] = {k: float(torch.cat(v).mean()) for k, v in qnorm.items()}
    (OUT / f"probe_{args.ckpt}{'_npx' if args.population == 'npx' else ''}.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: res[k] for k in ("replica_check_spec_cos_min", "replica_checks", "cond_components_norm_mean",
                                        "spec_emb_cov", "factor_share", "lib_unknown_emb_cos", "probe_r2_spec_emb",
                                        "cross_query_part_norm_mean")}, indent=1))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
