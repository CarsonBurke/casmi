"""Phase-2 inverse circuit probe (topic inv_circuit): attention as peak-relation computation, depth lenses, the
condition-token readout bottleneck and direct-logit attribution of the cross head.

Modes (`--population`):
  train  4000 training spectra (one per training structure, IsomerEval candidates): collects per-layer condition
         states, pooled peak tokens, condition features and molecule targets, and fits the ridge maps used by the
         other modes (tuned lens, condition regression, readout probes) -> OUT/fits_<ckpt>.npz
  val    the training validation population (IsomerEval, phase-1 `val`)
  npx    the test proxy (held-out enveda-np-examples, conditioned as the test: library `unknown`, domain own)

val / npx run: Part A (attention statistics over every unique spectrum, eager replica, BF16 autocast), the
layer-0 synthetic QK probe (val only), Part B (every IsomerEval batch: retrieval logit/tuned lens and cross lens by
depth, condition-only / condition-part / residual retrieval, readout probes, intensity mean-ablation, molecule
covariances) and Part D (cross-head direct-logit attribution per query token on the first `--dla-batches`).
Part E (peak caps) is CPU work inside the job.

    uv run python -m scripts.weight_space.p2_inv_circuit_probe --ckpt frag --population train
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from casmi.inverse.annotate import A_MATCHED
from casmi.inverse.model import annotation_features
from scripts.weight_space.inverse_common import ROOT, build_population, load_model, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_circuit"
AMP = torch.bfloat16

# Neutral losses / mass relations (Da). MAIN are pooled for the loss-detector test.
LOSSES = {
    "H2O": 18.010565, "NH3": 17.026549, "CO": 27.994915, "C2H4": 28.031300, "CO2": 43.989829, "CH2O2": 46.005479,
    "C2H2O": 42.010565, "hexose": 162.052824, "CH4O": 32.026215, "CH2": 14.015650, "CH3": 15.023475,
    "H2": 2.015650, "C2H4O2": 60.021129, "HCN": 27.010899, "deoxyhexose": 146.057909, "pentose": 132.042259,
    "glucuronide": 176.032088, "C2H2": 26.015650, "SO3": 79.956815, "H3PO4": 97.976896, "CH2O": 30.010565,
    "13C": 1.003355,
}
MAIN = ("H2O", "NH3", "CO", "C2H4", "CO2", "CH2O2", "C2H2O", "hexose")
FAKE_SHIFT = 0.25  # fake relations: each MAIN loss + 0.25 Da (same nominal neighbourhood, chemically implausible defect)
REL_NAMES = list(LOSSES) + [f"fake_{k}" for k in MAIN]
REL_MASS = np.array(list(LOSSES.values()) + [LOSSES[k] + FAKE_SHIFT for k in MAIN])
TOL, CTRL_LO, NOM_HW = 0.006, 0.03, 0.4
# loss-category axis: exact, ctrl (same nominal neighbourhood, > 30 mDa off, not exact for any real relation),
# nominal (|d - m| < 0.4), neighbour nominal (|d - m -+ n| < 0.4, n = 1..3)
CATS = ("exact", "ctrl", "nom", "neigh")
HIST_BIN, HIST_MAX = 0.005, 400.0
NB = int(HIST_MAX / HIST_BIN)
# key classes for peak queries
KCLS = ("self", "cond", "d<1.5", "d<5", "d<20", "rank0", "rank1-2", "rank3-9", "rank>=50", "stronger", "heavier",
        "prec_peak", "prec_loss_main", "low_mass", "isotope")
# key classes for the condition query
CCLS = ("self", "rank0", "rank1-2", "rank3-9", "rank>=50", "prec_peak", "prec_loss_main", "low_mass")


# ---------------------------------------------------------------- replicas

def peak_feats(spec, batch, ablate: tuple[torch.Tensor, torch.Tensor] | None = None):
    mz, inten, seg = batch["tok_mz"], batch["tok_int"], batch["tok_spec"].long()
    prec = batch["precursor_mz"]
    own = seg.clamp(min=0)
    f = torch.cat([spec.fourier(mz), spec.fourier(prec[own] - mz), inten[..., None],
                   torch.log(inten.clamp(min=1e-4))[..., None] / 10], -1)
    if ablate is not None:  # (columns, population mean feature vector): those columns mean-ablated
        cols, mean = ablate
        f = f.clone()
        f[..., cols] = mean[cols].to(f.dtype)
    return f


def cond_inputs(spec, batch):
    ce = batch["ce"]
    prec = batch["precursor_mz"]
    known = torch.isfinite(ce)
    has = known.any(1, keepdim=True).float()
    mean = torch.where(known, ce, torch.zeros_like(ce)).sum(1, keepdim=True) / known.sum(1, keepdim=True).clamp(min=1)
    spread = (torch.where(known, ce, -torch.inf).amax(1, keepdim=True) - torch.where(known, ce, torch.inf).amin(1, keepdim=True))
    spread = torch.where(has > 0, spread, torch.zeros_like(spread))
    cond_feats = torch.cat([spec.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()], -1)
    adduct = torch.where(batch["adduct_id"] >= 0, batch["adduct_id"], spec.adduct.num_embeddings - 1).long()
    lib = torch.where(spec.lib_seen[batch["lib_id"].long()], batch["lib_id"].long(), spec.unseen_lib)
    domain = torch.where(spec.domain_as >= 0, spec.domain_as, batch["domain_id"].long())
    return cond_feats, adduct, lib, domain


def cond_regressors(spec, batch):
    """Condition features for the linear decomposition: precursor Fourier + scalars, one-hot library (as
    conditioned), domain, adduct."""
    cf, adduct, lib, domain = cond_inputs(spec, batch)
    return torch.cat([cf.float(), F.one_hot(lib, spec.lib.num_embeddings).float(),
                      F.one_hot(domain, spec.domain.num_embeddings).float(),
                      F.one_hot(adduct, spec.adduct.num_embeddings).float()], -1)


def spec_forward(spec, batch, ablate=None, keep_probs=False):
    """SpectrumEncoder.encode replica: residual states after each layer (x0 = input), per-layer write norms, and
    (keep_probs) attention probabilities and values per layer."""
    seg = batch["tok_spec"].long()
    own = seg.clamp(min=0)
    tok = spec.peak_in(peak_feats(spec, batch, ablate))
    cf, adduct, lib, domain = cond_inputs(spec, batch)
    c = spec.cond(cf) + spec.adduct(adduct) + spec.domain(domain) + spec.lib(lib)
    x = torch.where(batch["tok_cond"][..., None], c[own], tok)
    allowed = (seg[:, :, None] == seg[:, None, :])[:, None]
    xs, probs, writes = [x], [], []
    for layer in spec.layers:
        B, N, d = x.shape
        H = layer.heads
        h = layer.ln1(x)
        q, k, v = layer.qkv(h).view(B, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        if keep_probs:
            logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // H)
            p = torch.softmax(logits.masked_fill(~allowed, -torch.inf), -1)
            a = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, N, d)
            probs.append(p)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).reshape(B, N, d)
        aw = layer.out(a)
        x1 = x + aw
        fw = layer.ffn(layer.ln2(x1))
        writes.append((aw, fw))
        x = x1 + fw
        xs.append(x)
    return xs, probs, writes


def cross_logits(model, batch, tokens, states, valid):
    """InverseModel.forward's cross part with the spectrum token states `tokens` (flat, post-LN)."""
    S, Lq = batch["x_tok"].shape
    C = (batch["mol_valid"].shape[0] - 1) // S
    x = model.cross.queries(tokens[batch["x_tok"].long()][:, None], batch["x_ann"], batch["x_frag"],
                            batch["x_fstat"]).flatten(0, 1)
    x_valid = (torch.arange(Lq, device=x.device) < batch["x_len"][:, None])[:, None].expand(S, C, Lq).flatten(0, 1)
    return model.cross(x, x_valid, states[: S * C], valid[: S * C], batch["x_fatoms"].flatten(0, 1)).view(S, C)


def cross_dla(model, batch, tokens, states, valid):
    """Exact direct-logit attribution of the cross logit (final LayerNorm linearised at its statistics):
    per query token j, its direct write into the condition token through each block's self-attention
    (P, layers, Lq); and the condition token's own components. Returns (per_tok, own dict, logit)."""
    cross = model.cross
    S, Lq = batch["x_tok"].shape
    C = (batch["mol_valid"].shape[0] - 1) // S
    P = S * C
    qt = tokens[batch["x_tok"].long()][:, None]
    parts = {"q_in": cross.q_in(qt).expand(-1, C, -1, -1).flatten(0, 1),
             "ann": cross.ann_in(annotation_features(batch["x_ann"])).flatten(0, 1),
             "frag_code": cross.frag_in(batch["x_frag"].long()).flatten(0, 1),
             "frag_stat": cross.frag_stat(batch["x_fstat"]).flatten(0, 1)}
    kv, kv_valid = states[:P], valid[:P]
    atoms = batch["x_fatoms"].flatten(0, 1)
    inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]
    matched = inside.any(-1, keepdim=True)
    at = kv_valid.clone()
    at[:, 0] = False
    rest = at[:, None] & ~inside & matched
    members = torch.stack([inside, rest], 1).to(kv.dtype)
    pooled = members @ kv[:, None] / members.sum(-1, keepdim=True).clamp(min=1)
    parts["frag_states"] = cross.frag_states(cross.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
    x = sum(parts.values())
    own = {k: v[:, 0].float() for k, v in parts.items()}
    x_valid = (torch.arange(Lq, device=x.device) < batch["x_len"][:, None])[:, None].expand(S, C, Lq).flatten(0, 1)
    self_mask = x_valid[:, None, None, :]
    per_tok_vec = []  # per layer (P, Lq, d) direct writes into token 0 (float32)
    for li, (ca, blk) in enumerate(zip(cross.cross, cross.blocks)):
        cw = ca(x, kv, kv_valid[:, None, None, :])
        x = x + cw
        own[f"X{li}.cross"] = cw[:, 0].float()
        # block self-attention, decomposed for query 0
        Pn, N, d = x.shape
        H = blk.heads
        h = blk.ln1(x)
        q, k, v = blk.qkv(h).view(Pn, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask)
        aw = blk.out(a.transpose(1, 2).reshape(Pn, N, d))
        logit0 = (q[:, :, 0:1].float() @ k.float().transpose(-1, -2)).squeeze(2) / math.sqrt(d // H)  # (P, H, N)
        p0 = torch.softmax(logit0.masked_fill(~x_valid[:, None, :], -torch.inf), -1)
        Wo = blk.out.weight.float().view(d, H, d // H)  # out = Wo[:, h, :] @ a_h
        contrib = torch.einsum("phn,phnc,ehc->pne", p0, v.float(), Wo)  # (P, N, d) write of token n into token 0
        per_tok_vec.append(contrib)
        own[f"X{li}.attn_bias"] = blk.out.bias.float().expand(Pn, d)
        own[f"X{li}.attn_resid"] = aw[:, 0].float() - contrib.sum(1) - blk.out.bias.float()  # numerical residue
        x = x + aw
        fw = blk.ffn(blk.ln2(x))
        own[f"X{li}.ffn"] = fw[:, 0].float()
        x = x + fw
    xf = x[:, 0].float()
    with torch.autocast("cuda", enabled=False):
        logit = cross.score(cross.ln(xf)).squeeze(-1)
    sigma = torch.sqrt(xf.var(-1, unbiased=False, keepdim=True) + cross.ln.eps)
    g = cross.ln.weight.float() * cross.score.weight.float()[0]
    gs = g.sum()

    def proj(c):  # LN-linearised logit contribution of a component c (..., d) of the final state
        return (c @ g - c.mean(-1) * gs) / sigma.view(-1, *([1] * (c.dim() - 2)))

    per_tok = torch.stack([proj(c) for c in per_tok_vec], 1)  # (P, layers, Lq)
    own_l = {k: proj(v) for k, v in own.items()}
    own_l["const"] = (cross.ln.bias.float() * cross.score.weight.float()[0]).sum() + cross.score.bias.float()[0] + 0 * sigma[:, 0]
    return per_tok, own_l, logit


# ---------------------------------------------------------------- helpers

def pairs_of(units, C, device):
    u = torch.from_numpy(np.repeat(np.arange(len(units)), units[:, 2] - units[:, 1])).to(device)
    c = torch.from_numpy(np.concatenate([np.arange(b - a) for _, a, b in units])).to(device)
    dest = torch.from_numpy(np.concatenate([np.arange(a, b) for _, a, b in units])).to(device)
    return u, c, dest


def unique_batches(shape, spectra, specs, B=200, max_peaks=None):
    for a in range(0, len(specs), B):
        ids = specs[a:a + B].tolist()
        if max_peaks is None:
            buf, _ = shape.collate(spectra, ids, None)
            v = dict(shape.views(buf))
        else:  # condition-only: spectra packed with no peaks
            from casmi.inverse.data import pack_spectra
            v = {k: torch.from_numpy(np.asarray(t)) for k, t in pack_spectra(spectra, ids, max_peaks, shape.row_len,
                                                                             shape.rows).items()}
        n = len(ids)
        for k in ("spec_tok", "adduct_id", "domain_id", "lib_id", "precursor_mz", "ce", "spec_valid"):
            v[k] = v[k][:n]
        yield a, n, v


def ridge_fit(X, Y, lams, val_frac=0.2, seed=0):
    """Standardised ridge (fp64): picks lambda (relative to mean eigenvalue) on a held-out split by MSE, refits on
    all. Returns (W, b, mu, sd, lam, val_mse_by_lam)."""
    X, Y = X.double(), Y.double()
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).to(X.device)
    nv = int(n * val_frac)
    va, tr = perm[:nv], perm[nv:]

    def fit(idx, lam):
        mu, sd = X[idx].mean(0), X[idx].std(0).clamp(min=1e-6)
        Z = (X[idx] - mu) / sd
        ym = Y[idx].mean(0)
        A = Z.T @ Z / len(idx)
        lam_abs = lam * A.diagonal().mean()
        W = torch.linalg.solve(A + lam_abs * torch.eye(A.shape[0], device=X.device, dtype=X.dtype),
                               Z.T @ (Y[idx] - ym) / len(idx))
        return W, ym, mu, sd

    scores = []
    for lam in lams:
        W, ym, mu, sd = fit(tr, lam)
        pred = ((X[va] - mu) / sd) @ W + ym
        scores.append(float(((pred - Y[va]) ** 2).sum(1).mean()))
    best = lams[int(np.argmin(scores))]
    W, ym, mu, sd = fit(torch.arange(n, device=X.device), best)
    return {"W": W.float(), "b": ym.float(), "mu": mu.float(), "sd": sd.float(), "lam": best, "val_mse": scores}


def ridge_apply(f, X):
    return ((X.float() - f["mu"]) / f["sd"]) @ f["W"] + f["b"]


# ---------------------------------------------------------------- Part A: attention statistics

@torch.no_grad()
def part_a(model, spectra, specs, shape, device, mol_of_spec):
    spec = model.spec
    nl, H = len(spec.layers), spec.layers[0].heads
    S = len(specs)
    nrel = len(REL_MASS)
    rel = torch.tensor(REL_MASS, device=device, dtype=torch.float64)
    real = rel[:len(LOSSES)]
    main_idx = torch.tensor([list(LOSSES).index(k) for k in MAIN], device=device)
    hist_att = torch.zeros(nl, H, NB, device=device, dtype=torch.float64)
    hist_u = torch.zeros(NB, device=device, dtype=torch.float64)
    loss_acc = torch.zeros(S, nl * H, nrel, len(CATS), 2, device=device, dtype=torch.float32)  # [..., att/unif]
    kcls = torch.zeros(S, nl * H, len(KCLS), 2, device=device, dtype=torch.float32)
    ccls = torch.zeros(S, nl * H, len(CCLS), 2, device=device, dtype=torch.float32)
    ent = torch.zeros(S, nl * H, 3, device=device, dtype=torch.float32)  # normalised entropy sum, count, max-prob sum (peak queries)
    norms = torch.zeros(nl, 2, 5, device=device, dtype=torch.float64)  # [cond, peak] x (resid, attn, ffn, cos_attn, cos_ffn)
    ntok = torch.zeros(2, device=device, dtype=torch.float64)
    int_sum = torch.zeros(4 * 64 + 2, device=device, dtype=torch.float64)
    n_peak_tok = 0
    for a, _n, v in unique_batches(shape, spectra, specs, B=50):
        v = {k: t.to(device) for k, t in v.items()}
        assert bool(v["spec_valid"].all())
        with torch.autocast("cuda", dtype=AMP):
            xs, probs, writes = spec_forward(spec, v, keep_probs=True)
        seg = v["tok_spec"].long()
        real_tok = seg >= 0
        cond = v["tok_cond"] & real_tok
        peak = real_tok & ~v["tok_cond"]
        mz = v["tok_mz"]
        inten = v["tok_int"].float()
        own = seg.clamp(min=0)
        prec = v["precursor_mz"][own]
        f = peak_feats(spec, v)
        int_sum += f[peak].double().sum(0)
        n_peak_tok += int(peak.sum())
        same = (seg[:, :, None] == seg[:, None, :]) & real_tok[:, :, None]
        nkeys = same.sum(-1).clamp(min=1).float()  # tokens of own spectrum (incl. condition token, self)
        samepk = same & peak[:, None, :]
        rank = ((inten[:, None, :] > inten[:, :, None]) & samepk).sum(-1)  # stronger peaks in own spectrum
        # ---- peak-query pairs (r, q, k), keys any token of the same spectrum
        pr, pq, pk = (same & peak[:, :, None]).nonzero(as_tuple=True)
        sidx = a + seg[pr, pq]
        u = 1.0 / nkeys[pr, pq]
        kpeak = peak[pr, pk]
        isself = pq == pk
        iscond = v["tok_cond"][pr, pk]
        d = torch.where(kpeak, mz[pr, pk] - mz[pr, pq], torch.zeros_like(mz[pr, pq]))
        ad = d.abs()
        rk = rank[pr, pk]
        kp = kpeak & ~isself
        precl = prec[pr, pk] - mz[pr, pk]
        prec_loss_main = kp & ((precl[:, None] - real[main_idx][None]).abs() < TOL).any(-1)
        classes = torch.stack([
            isself, iscond, kp & (ad < 1.5), kp & (ad < 5), kp & (ad < 20), kp & (rk == 0), kp & (rk >= 1) & (rk <= 2),
            kp & (rk >= 3) & (rk <= 9), kp & (rk >= 50), kp & (inten[pr, pk] > inten[pr, pq]), kp & (d > 0),
            kp & ((mz[pr, pk] - prec[pr, pk]).abs() < 0.01), prec_loss_main, kp & (mz[pr, pk] < 0.3 * prec[pr, pk]),
            kp & ((ad - LOSSES["13C"]).abs() < TOL)], -1).float()  # (Np, K)
        # loss categories
        diff = ad[:, None] - rel[None]  # (Np, nrel)
        exact_real = ((ad[:, None] - real[None]).abs() < TOL).any(-1)
        exact = kp[:, None] & (diff.abs() < TOL)
        ctrl = kp[:, None] & (diff.abs() >= CTRL_LO) & (diff.abs() < NOM_HW) & ~exact_real[:, None]
        nom = kp[:, None] & (diff.abs() < NOM_HW)
        neigh = torch.zeros_like(nom)
        for s_ in (1, 2, 3):
            neigh |= ((diff - s_).abs() < NOM_HW) | ((diff + s_).abs() < NOM_HW)
        neigh &= kp[:, None]
        cats = torch.stack([exact, ctrl, nom, neigh], -1).float()  # (Np, nrel, 4)
        bins = (ad / HIST_BIN).long()
        inb = kp & (bins < NB)
        hist_u.index_add_(0, bins[inb], u[inb].double())
        # condition-query pairs
        cr, cq, ck = (same & cond[:, :, None]).nonzero(as_tuple=True)
        csidx = a + seg[cr, cq]
        cu = 1.0 / nkeys[cr, cq]
        ckp = peak[cr, ck]
        crk = rank[cr, ck]
        cprecl = prec[cr, ck] - mz[cr, ck]
        cclasses = torch.stack([cq == ck, ckp & (crk == 0), ckp & (crk >= 1) & (crk <= 2), ckp & (crk >= 3) & (crk <= 9),
                                ckp & (crk >= 50), ckp & ((mz[cr, ck] - prec[cr, ck]).abs() < 0.01),
                                ckp & ((cprecl[:, None] - real[main_idx][None]).abs() < TOL).any(-1),
                                ckp & (mz[cr, ck] < 0.3 * prec[cr, ck])], -1).float()
        for li, p in enumerate(probs):
            pp = p.permute(0, 2, 3, 1)[pr, pq, pk]  # (Np, H)
            for h in range(H):
                j = li * H + h
                ph = pp[:, h]
                hist_att[li, h].index_add_(0, bins[inb], ph[inb].double())
                w2 = torch.stack([ph, u], -1)  # (Np, 2)
                kcls[:, j].index_add_(0, sidx, classes[:, :, None] * w2[:, None, :])
                loss_acc[:, j].index_add_(0, sidx, cats[..., None] * w2[:, None, None, :])
            # entropy per peak query
            pq_p = p.permute(0, 2, 1, 3)[peak]  # (T, H, L)
            e = -(pq_p * torch.log(pq_p.clamp(min=1e-12))).sum(-1) / torch.log(nkeys[peak].clamp(min=2))[:, None]
            tsidx = a + seg[peak]
            for h in range(H):
                ent[:, li * H + h, 0].index_add_(0, tsidx, e[:, h])
                ent[:, li * H + h, 1].index_add_(0, tsidx, torch.ones_like(e[:, h]))
                ent[:, li * H + h, 2].index_add_(0, tsidx, pq_p[:, h].amax(-1))
            cp = p.permute(0, 2, 3, 1)[cr, cq, ck]
            for h in range(H):
                w2 = torch.stack([cp[:, h], cu], -1)
                ccls[:, li * H + h].index_add_(0, csidx, cclasses[:, :, None] * w2[:, None, :])
            aw, fw = writes[li]
            xin = xs[li]
            for jj, m in enumerate((cond, peak)):
                xi, a_, f_ = xin[m].float(), aw[m].float(), fw[m].float()
                norms[li, jj, 0] += xi.norm(dim=-1).double().sum()
                norms[li, jj, 1] += a_.norm(dim=-1).double().sum()
                norms[li, jj, 2] += f_.norm(dim=-1).double().sum()
                norms[li, jj, 3] += F.cosine_similarity(a_, xi, dim=-1).double().sum()
                norms[li, jj, 4] += F.cosine_similarity(f_, xi + a_, dim=-1).double().sum()
                if li == 0:
                    ntok[jj] += m.sum()
        del probs, xs
    return {"hist_att": hist_att.float().cpu().numpy(), "hist_u": hist_u.float().cpu().numpy(),
            "loss_acc": loss_acc.cpu().numpy(), "kcls": kcls.cpu().numpy(), "ccls": ccls.cpu().numpy(),
            "ent": ent.cpu().numpy(), "norms": (norms / ntok[None, :, None]).cpu().numpy(),
            "feat_mean": (int_sum / n_peak_tok).float()}


@torch.no_grad()
def synthetic_qk(model, device, prec=450.0, inten=0.5):
    """Layer-0 QK logits between two synthetic peaks (fixed precursor/intensity, both in one spectrum): query
    m/z a on a grid, key a + delta for delta in [-150, 150] at 2 mDa. Mean over a; per head."""
    spec = model.spec
    layer = spec.layers[0]
    d = spec.layers[0].qkv.in_features
    H = layer.heads
    deltas = torch.arange(-150.0, 150.0, 0.002, device=device, dtype=torch.float64)
    qs = torch.linspace(80.0, 280.0, 41, device=device, dtype=torch.float64)

    def tok(m):
        f = torch.cat([spec.fourier(m), spec.fourier(prec - m), torch.full_like(m, inten, dtype=torch.float32)[:, None],
                       torch.full_like(m, math.log(inten) / 10, dtype=torch.float32)[:, None]], -1)
        h = layer.ln1(spec.peak_in(f))
        q, k, _ = layer.qkv(h).view(len(m), 3, H, d // H).unbind(1)
        return F.rms_norm(q.float(), (d // H,)), F.rms_norm(k.float(), (d // H,))

    acc = torch.zeros(H, len(deltas), device=device, dtype=torch.float64)
    cnt = torch.zeros(len(deltas), device=device, dtype=torch.float64)
    with torch.autocast("cuda", dtype=AMP):
        for a in qs:
            q, _ = tok(a[None])
            for s in range(0, len(deltas), 50000):
                b = a + deltas[s:s + 50000]
                ok = (b > 20.0).double()  # physical key m/z only
                _, k = tok(b)
                acc[:, s:s + 50000] += torch.einsum("hc,nhc->hn", q[0], k).double() / math.sqrt(d // H) * ok
                cnt[s:s + 50000] += ok
    return {"deltas": deltas.float().cpu().numpy(), "logit": (acc / cnt.clamp(min=1)).float().cpu().numpy(),
            "count": cnt.float().cpu().numpy(), "prec": prec, "inten": inten}


# ---------------------------------------------------------------- Part E: peak caps

def peak_caps(spectra, specs, mols, max_peaks, cross_peaks):
    from casmi.inverse.annotate import A_MATCHED, N_ANN, annotate, ion_deltas
    from casmi.inverse.train import OWNER
    form = mols.formulas[OWNER][spectra.mol_id[specs]]
    rows = []
    for k, s in enumerate(specs.tolist()):
        m, i = spectra.peaks(s)
        m, i = np.asarray(m, np.float64), np.asarray(i, np.float64)
        n = len(m)
        a = int(spectra.adduct_id[s])
        ann_rank = np.zeros(3)
        n_ann = 0
        if a >= 0 and n:
            deltas = ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a]))
            out = np.zeros((n, N_ANN), np.int16)
            annotate(np.asarray(form[k], np.int64), m, deltas, out)
            matched = out[:, A_MATCHED] > 0
            order = np.argsort(-i, kind="stable")
            rk = np.empty(n, np.int64)
            rk[order] = np.arange(n)
            ann_rank = np.array([(matched & (rk < cross_peaks)).sum(), (matched & (rk >= cross_peaks) & (rk < max_peaks)).sum(),
                                 (matched & (rk >= max_peaks)).sum()])
            n_ann = int(matched.sum())
            isort = np.sort(i)[::-1]
            share128 = float(isort[max_peaks:].sum() / isort.sum())
            share64 = float(isort[cross_peaks:].sum() / isort.sum())
        else:
            share128 = share64 = float("nan")
        rows.append([n, n_ann, *ann_rank, share64, share128])
    return np.array(rows, np.float64)  # n_peaks, n_annotatable, ann in top64, ann rank 64-127, ann rank >=128, int share beyond 64, beyond 128


# ---------------------------------------------------------------- main loop

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--population", required=True, choices=("train", "val", "npx"))
    ap.add_argument("--dla-batches", type=int, default=30)
    ap.add_argument("--train-spectra", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parts", default="AB", help="A: attention/synthetic/caps, B: candidate loop (val/npx)")
    args = ap.parse_args()
    from torch.utils.data import DataLoader

    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse.collate import HostCollator
    from casmi.inverse.train import DECOY, ISOMER_SETS, OWNER, IsomerEval, usable_spectra
    from casmi.spectra import LIB_INDEX

    global OUT
    if args.limit:  # smoke test: few batches / spectra, outputs in a subdirectory
        OUT = OUT / "smoke"
    use_expandable_segments()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    spec = model.spec
    pop = "val" if args.population == "train" else args.population
    spectra, mols, ev, shape = build_population(cfg, population=pop)
    if args.population == "train":
        from casmi.inverse.train import InverseTrainConfig
        tc = InverseTrainConfig()
        for k in ("splits", "max_abs_ppm", "min_peaks", "high_res_only", "max_peaks", "val_spectra_per_mol"):
            setattr(tc, k, cfg[k])
        held_out = np.load(ROOT / cfg["splits"] / "train_excluded_mols.npy")
        ok = usable_spectra(spectra, mols, tc) & ~np.isin(spectra.mol_id, held_out)
        cand = np.flatnonzero(ok)
        rng = np.random.default_rng(0)
        cand = cand[rng.permutation(len(cand))]
        _, first = np.unique(spectra.mol_id[cand], return_index=True)  # one spectrum per training structure
        pick = np.sort(cand[np.sort(first)][rng.permutation(len(first))[:args.train_spectra]])
        ev = IsomerEval(pick, spectra.mol_id, mols, HostCollator(shape, spectra, mols), 1, workers=12)
    specs = ev.specs
    S = len(specs)
    part_specs = specs[:200] if args.limit else specs
    log(f"{args.population}: {S} spectra, {len(ev.cand_spec)} candidates, {len(ev)} batches ({time.time() - t0:.0f}s)")
    res = {"ckpt": args.ckpt, "population": args.population, "n_spectra": S, "n_candidates": int(len(ev.cand_spec)),
           "n_structures": int(len(np.unique(spectra.mol_id[specs])))}
    nl = len(spec.layers)
    d = spec.layers[0].qkv.in_features
    fits = None
    if args.population != "train":
        fits = {}
        if "B" in args.parts:
            fz = np.load(OUT / f"fits_{args.ckpt}.npz")
            for key in fz.files:
                name, part = key.rsplit("|", 1)
                fits.setdefault(name, {})[part] = torch.as_tensor(fz[key], device=device)
        if "A" in args.parts:
            pa = part_a(model, spectra, part_specs, shape, device, spectra.mol_id[part_specs])
            feat_mean = pa.pop("feat_mean").to(device)
            np.savez_compressed(OUT / f"attn_{args.ckpt}_{args.population}.npz", specs=part_specs,
                                spec_mol=spectra.mol_id[part_specs], rel_names=np.array(REL_NAMES), rel_mass=REL_MASS,
                                kcls_names=np.array(KCLS), ccls_names=np.array(CCLS), **pa)
            log(f"part A done ({time.time() - t0:.0f}s)")
            if args.population == "val":
                sq = synthetic_qk(model, device)
                np.savez_compressed(OUT / f"synth_qk_{args.ckpt}.npz", **sq)
                log(f"synthetic QK done ({time.time() - t0:.0f}s)")
            caps = peak_caps(spectra, part_specs, mols, cfg["max_peaks"], cfg["model"]["cross_peaks"])
            np.save(OUT / f"caps_{args.ckpt}_{args.population}.npy", caps)
            log(f"peak caps done ({time.time() - t0:.0f}s)")
            if "B" not in args.parts:
                log(f"done {time.time() - t0:.0f}s")
                return
        else:  # population mean of the peak input features (the mean-ablation targets) without Part A
            fs, nt = 0.0, 0
            for _a, _n, v in unique_batches(shape, spectra, specs):
                v = {k: t.to(device) for k, t in v.items()}
                pkm = (v["tok_spec"] >= 0) & ~v["tok_cond"]
                fs = fs + peak_feats(spec, v)[pkm].double().sum(0)
                nt += int(pkm.sum())
            feat_mean = (fs / nt).float()
        periods = torch.exp(torch.linspace(math.log(1e-3), math.log(2000.0), 64))
        sub = torch.nonzero(periods < 0.005).flatten()
        ablations = {"int": (torch.tensor([256, 257], device=device), feat_mean),
                     "sub5": (torch.cat([b * 128 + o + sub for b in (0, 1) for o in (0, 64)]).to(device), feat_mean)}
    else:
        ablations = {}
    # ---- condition-only embeddings and condition regressors per unique spectrum
    cond_only = torch.zeros(S, 512, device=device)
    for a, n, v in unique_batches(shape, spectra, specs, max_peaks=0):
        v = {k: t.to(device) for k, t in v.items()}
        with torch.autocast("cuda", dtype=AMP):
            cond_only[a:a + n] = spec.encode(v)[0].float()
    # ---- Part B: candidate loop
    C = ev.C
    n = len(ev.cand_spec)
    scores = {}

    def put(name, dest, val):
        if name not in scores:
            scores[name] = torch.full((n,), float("nan"), device=device)
        scores[name][dest] = val.float()

    n_cf = None
    feat = {"cond_states": torch.zeros(S, nl + 1, d, device=device), "pool": torch.zeros(S, 2 * d, device=device),
            "raw": torch.zeros(S, 512, device=device), "emb": torch.zeros(S, 512, device=device),
            "owner": torch.zeros(S, 512, device=device), "iso_sum": torch.zeros(S, 512, device=device),
            "iso_n": torch.zeros(S, device=device)}
    M2 = torch.zeros(512, 512, device=device, dtype=torch.float64)  # sum m m^T over isomer-set candidates
    Mo = torch.zeros(512, 512, device=device, dtype=torch.float64)  # owner m m^T
    dla_rows = []
    rng = np.random.default_rng(1)
    unknown_lib = LIB_INDEX["unknown"]
    cand_src_t = torch.from_numpy(ev.cand_src).to(device)
    cand_spec_t = torch.from_numpy(ev.cand_spec).to(device)
    loader = DataLoader(ev, batch_size=None, shuffle=False, num_workers=12)
    scale = model.scale().float()
    for bno, item in enumerate(loader):
        if args.limit and bno >= args.limit:
            break
        v = dict(shape.views(item["buf"].to(device)))
        units = ev.units[ev.plans[item["index"]]]
        nU = len(units)
        kspec = torch.from_numpy(units[:, 0]).to(device)  # population spectrum index per batch spectrum row
        if args.population == "train":  # condition a random 20% of spectra as the unknown library (as lib dropout)
            drop = torch.from_numpy(rng.random(nU) < 0.2).to(device)
            v["lib_id"][:nU] = torch.where(drop, torch.full_like(v["lib_id"][:nU], unknown_lib), v["lib_id"][:nU])
        u, c, dest = pairs_of(units, C, device)
        slot = u * C + c
        with torch.autocast("cuda", dtype=AMP):
            mol, states, valid = model.molecules(v)
            xs, _, _ = spec_forward(spec, v)
            tok_flat = [spec.ln(x).flatten(0, 1) for x in xs]
            ctok = v["spec_tok"].long()
            raw = spec.out(tok_flat[-1][ctok]).float()
            emb = F.normalize(raw, dim=-1)
            molf = mol.float()
            m_pair = molf[slot]
            base_cross = cross_logits(model, v, tok_flat[-1], states, valid)
        base_ret = scale * (emb[u] * m_pair).sum(-1)
        put("ret", dest, base_ret)
        put("cross", dest, base_cross[u, c])
        cf = cond_regressors(spec, v)[:nU]
        if n_cf is None:
            n_cf = cf.shape[1]
            feat["condfeat"] = torch.zeros(S, n_cf, device=device)
        # per-spectrum features (rows of the same spectrum are identical; last write wins)
        seg = v["tok_spec"].long()
        peak = (seg >= 0) & ~v["tok_cond"]
        tf = tok_flat[-1].float().view(*seg.shape, -1)
        ps = torch.zeros(seg.shape[0] * 0 + v["spec_tok"].shape[0], d, device=device)
        cnt = torch.zeros(v["spec_tok"].shape[0], device=device)
        ps.index_add_(0, seg[peak], tf[peak])
        cnt.index_add_(0, seg[peak], torch.ones_like(seg[peak], dtype=torch.float32))
        pmax = torch.full_like(ps, -torch.inf).scatter_reduce(0, seg[peak][:, None].expand(-1, d), tf[peak], "amax")
        pool = torch.cat([ps / cnt.clamp(min=1)[:, None], torch.where(torch.isfinite(pmax), pmax, 0)], -1)[:nU]
        cst = torch.stack([x.flatten(0, 1)[ctok][:nU].float() for x in xs], 1)
        feat["cond_states"][kspec] = cst
        feat["pool"][kspec] = pool
        feat["raw"][kspec] = raw[:nU]
        feat["emb"][kspec] = emb[:nU]
        feat["condfeat"][kspec] = cf
        k_pair = cand_spec_t[dest]
        src = cand_src_t[dest]
        iso = (src == OWNER) | (src == DECOY)
        feat["iso_sum"].index_add_(0, k_pair[iso], m_pair[iso])
        feat["iso_n"].index_add_(0, k_pair[iso], torch.ones_like(k_pair[iso], dtype=torch.float32))
        ow = src == OWNER
        feat["owner"][k_pair[ow]] = m_pair[ow]
        M2 += m_pair[iso].double().T @ m_pair[iso].double()
        Mo += m_pair[ow].double().T @ m_pair[ow].double()
        if args.population != "train":
            with torch.autocast("cuda", dtype=AMP):
                for li in range(nl + 1):  # lenses
                    cl = xs[li].flatten(0, 1)[ctok].float()
                    if li < nl:
                        e_l = F.normalize(spec.out(spec.ln(cl)).float(), dim=-1)
                        put(f"ret_L{li}", dest, scale * (e_l[u] * m_pair).sum(-1))
                        e_t = F.normalize(ridge_apply(fits[f"tuned{li}"], cl), dim=-1)
                        put(f"ret_T{li}", dest, scale * (e_t[u] * m_pair).sum(-1))
                        put(f"cross_L{li}", dest, cross_logits(model, v, tok_flat[li], states, valid)[u, c])
                put("ret_condonly", dest, scale * (cond_only[k_pair] * m_pair).sum(-1))
                shat = ridge_apply(fits["condreg"], cf)
                put("ret_condpart", dest, scale * (shat[u] * m_pair).sum(-1))
                put("ret_resid", dest, scale * (F.normalize(emb[:nU] - shat, dim=-1)[u] * m_pair).sum(-1))
                fa = cst[:, -1]
                fa_ln = spec.ln(fa).float()
                for name, X in (("probe_a", fa_ln), ("probe_b", torch.cat([fa_ln, pool], -1)), ("probe_c", emb[:nU]),
                                ("probe_p", pool)):
                    put(name, dest, (ridge_apply(fits[name], X)[u] * m_pair).sum(-1))
                # intensity mean-ablation (targeted test C7)
                for an, ab in ablations.items():  # targeted feature ablations (C7 intensity, E3 sub-5-mDa periods)
                    xs_i, _, _ = spec_forward(spec, v, ablate=ab)
                    tf_i = spec.ln(xs_i[-1]).flatten(0, 1)
                    emb_i = F.normalize(spec.out(tf_i[ctok]).float(), dim=-1)
                    put(f"ret_{an}", dest, scale * (emb_i[u] * m_pair).sum(-1))
                    put(f"cross_{an}", dest, cross_logits(model, v, tf_i, states, valid)[u, c])
                    del xs_i, tf_i
                if bno < args.dla_batches:
                    per_tok, own, logit = cross_dla(model, v, tok_flat[-1], states, valid)
                    tot = per_tok.sum((1, 2)) + sum(own.values())
                    if bno == 0:
                        res["dla_check_absdiff_max"] = float((tot - logit.float())[slot].abs().max())
                        res["dla_check_vs_model_absdiff_max"] = float((logit.view(-1, C)[u, c].float() - base_cross[u, c].float()).abs().max())
                        res["dla_logit_sd"] = float(logit.float()[slot].std())
                    Lq = v["x_tok"].shape[1]
                    xt = v["x_tok"].long()[u]
                    dla_rows.append({
                        "dest": dest.cpu().numpy(), "per_tok": per_tok[slot].half().cpu().numpy(),
                        **{f"own|{k}": t[slot].float().cpu().numpy() for k, t in own.items()},
                        "logit": logit[slot].float().cpu().numpy(),
                        "frag": v["x_frag"].view(-1, Lq)[slot].cpu().numpy(),
                        "ann_matched": (v["x_ann"].view(-1, Lq, v["x_ann"].shape[-1])[slot, :, A_MATCHED] > 0).cpu().numpy(),
                        "q_int": v["tok_int"].flatten()[xt].float().cpu().numpy(),
                        "q_mz": v["tok_mz"].flatten()[xt].float().cpu().numpy(),
                        "x_len": v["x_len"][u].cpu().numpy()})
        del xs, tok_flat
        if bno % 10 == 0:
            log(f"batch {bno}/{len(ev)} ({time.time() - t0:.0f}s)")
    log(f"part B loop done ({time.time() - t0:.0f}s)")
    # ---- ranks
    rr = {}
    metrics = {}
    names = list(scores)
    combos = {"sum": ("ret", "cross"), "sum_int": ("ret_int", "cross_int"), "sum_sub5": ("ret_sub5", "cross_sub5")}
    for prefix in ("val", "val_mixed", "val_hard"):
        among = ev.among(prefix, device)
        for name in names + list(combos):
            sc = scores[name] if name in scores else scores[combos[name][0]] + scores[combos[name][1]] if all(
                x in scores for x in combos[name]) else None
            if sc is None:
                continue
            r_, _ = ev.ranks(torch.nan_to_num(sc, nan=-1e9), among, device)
            rr[f"{prefix}|{name}"] = r_.cpu().numpy().astype(np.float32)
            metrics[f"{prefix}|{name}"] = float(r_.mean())
    res["mrr"] = metrics
    log(json.dumps({k: round(v, 4) for k, v in metrics.items() if k.startswith("val|")}))
    # chance MRR (uniform random ranking) per spectrum among the isomer set
    nis = np.bincount(ev.cand_spec[np.isin(ev.cand_src, ISOMER_SETS["val"])], minlength=S)
    res["chance_mrr_val"] = float(np.mean([np.mean(1.0 / np.arange(1, k + 1)) for k in nis]))
    # ---- covariances / effective dimensions
    iso_mean = feat["iso_sum"] / feat["iso_n"].clamp(min=1)[:, None]
    Ntot = feat["iso_n"].sum().double()
    im = iso_mean.double()
    Cw = (M2 - (im * feat["iso_n"].double()[:, None]).T @ im) / Ntot

    def eig(Cm):
        return torch.linalg.eigh(Cm)

    def pr(ev_):
        ev_ = ev_.clamp(min=0)
        return float(ev_.sum() ** 2 / (ev_ ** 2).sum())

    E = feat["emb"].double()
    Cs = torch.cov(E.T)
    own_ = feat["owner"].double()
    Cmo = torch.cov(own_.T)
    es, vs = eig(Cs)
    es, vs = es.flip(0), vs.flip(1)
    ew = torch.linalg.eigvalsh(Cw).flip(0)
    eo = torch.linalg.eigvalsh(Cmo).flip(0)
    dims = {"pr_spec_emb": pr(es), "pr_owner_mol": pr(eo), "pr_within_formula_mol": pr(ew),
            "n90_spec": int((torch.cumsum(es, 0) / es.sum() < 0.9).sum() + 1),
            "n90_within": int((torch.cumsum(ew.clamp(min=0), 0) / ew.clamp(min=0).sum() < 0.9).sum() + 1),
            "within_total_var": float(ew.clamp(min=0).sum()), "owner_total_var": float(eo.clamp(min=0).sum()),
            "spec_total_var": float(es.sum())}
    for k in (10, 20, 40, 80):
        U = vs[:, :k]
        dims[f"within_var_in_spec_top{k}"] = float(torch.trace(U.T @ Cw @ U) / torch.trace(Cw))
        dims[f"owner_var_in_spec_top{k}"] = float(torch.trace(U.T @ Cmo @ U) / torch.trace(Cmo))
    # retrieval isomer power: E_s[s^T Cw s] vs E_s[s^T Cmo s]
    dims["s_Cw_s"] = float(((E @ Cw) * E).sum(1).mean())
    dims["s_Cmo_s"] = float(((E @ Cmo) * E).sum(1).mean())
    mu = E.mean(0)
    dims["mean_dir_within_share"] = float(mu @ Cw @ mu / dims["s_Cw_s"])  # global (spectrum-independent) prior share
    res["dims"] = dims
    res["chance_note"] = "chance = mean over spectra of H_k / k for k isomer-set candidates"
    if args.population == "train":
        lams = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]
        target_t = feat["owner"] - iso_mean
        fitd = {}
        for li in range(nl):
            fitd[f"tuned{li}"] = ridge_fit(feat["cond_states"][:, li], feat["raw"], lams)
        fitd["condreg"] = ridge_fit(feat["condfeat"], feat["emb"], lams)
        fa_ln = spec.ln(feat["cond_states"][:, -1]).float()
        fitd["probe_a"] = ridge_fit(fa_ln, target_t, lams)
        fitd["probe_b"] = ridge_fit(torch.cat([fa_ln, feat["pool"]], -1), target_t, lams)
        fitd["probe_c"] = ridge_fit(feat["emb"], target_t, lams)
        fitd["probe_p"] = ridge_fit(feat["pool"], target_t, lams)
        save = {}
        for name, f in fitd.items():
            for part in ("W", "b", "mu", "sd"):
                save[f"{name}|{part}"] = f[part].cpu().numpy()
        np.savez(OUT / f"fits_{args.ckpt}.npz", **save)
        res["fits"] = {name: {"lam": f["lam"], "val_mse": f["val_mse"]} for name, f in fitd.items()}
        # in-sample R2 of the condition regression on the training spectra
        pred = ridge_apply(fitd["condreg"], feat["condfeat"])
        res["condreg_r2_train"] = float(1 - ((feat["emb"] - pred) ** 2).sum() / ((feat["emb"] - feat["emb"].mean(0)) ** 2).sum())
    else:
        pred = ridge_apply(fits["condreg"], feat["condfeat"])
        res["condreg_r2"] = float(1 - ((feat["emb"] - pred) ** 2).sum() / ((feat["emb"] - feat["emb"].mean(0)) ** 2).sum())
        res["cond_only_cos"] = {"mean": float((cond_only * feat["emb"]).sum(1).mean()),
                                "p10": float((cond_only * feat["emb"]).sum(1).quantile(0.1)),
                                "p90": float((cond_only * feat["emb"]).sum(1).quantile(0.9))}
        # tuned-lens fidelity per layer: cosine of lens embedding to the final embedding
        res["lens_cos"] = {}
        for li in range(nl):
            cl = feat["cond_states"][:, li]
            e_l = F.normalize(spec.out(spec.ln(cl)).float(), dim=-1)
            e_t = F.normalize(ridge_apply(fits[f"tuned{li}"], cl), dim=-1)
            res["lens_cos"][li] = {"logit": float((e_l * feat["emb"]).sum(1).mean()),
                                   "tuned": float((e_t * feat["emb"]).sum(1).mean())}
        if dla_rows:
            cat = {k: np.concatenate([r[k] for r in dla_rows]) for k in dla_rows[0]}
            np.savez_compressed(OUT / f"dla_{args.ckpt}_{args.population}.npz", cand_src=ev.cand_src,
                                cand_spec=ev.cand_spec, **cat)
    np.savez_compressed(OUT / f"rr_{args.ckpt}_{args.population}.npz", specs=specs, spec_mol=spectra.mol_id[specs],
                        lib_id=np.asarray(spectra.lib_id)[specs], **rr)
    (OUT / f"probe_{args.ckpt}_{args.population}.json").write_text(json.dumps(res, indent=1))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
