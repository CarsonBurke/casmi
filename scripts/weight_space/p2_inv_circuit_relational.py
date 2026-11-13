"""Phase-2 inv_circuit job set 2 (predictions F1-F6 in OUT/predictions.md): is the exact-loss attention preference
of the spectrum encoder relational (pairwise) or a key-marginal prior, and does blocking it matter?

Part R: per head, pre-softmax QK logits over peak-peak pairs of a spectrum, double-centred within the spectrum
(row mean, key column mean); exact-minus-control residuals for relation sets MAIN / CHNO / FAKE, per spectrum
(bootstrap-ready), and pooled residual-vs-offset profiles.
Part M: candidate loop with attention between exact-relation pairs blocked (all layers) vs blocked at the same
relations + 0.25 Da; retrieval / cross / sum ranks.
Part C: chance annotatability of peaks after +-20 / +-50 mDa shifts, by intensity-rank bin.

    uv run python -m scripts.weight_space.p2_inv_circuit_relational --ckpt frag --population val
"""

from __future__ import annotations

import argparse
import itertools
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts.weight_space.inverse_common import build_population, load_model, log
from scripts.weight_space.p2_inv_circuit_probe import (AMP, LOSSES, MAIN, OUT, cond_inputs, cross_logits,
                                                       pairs_of, peak_feats, unique_batches)

TOL, CTRL_LO, CTRL_HI = 0.006, 0.03, 0.4
PROF_BIN = 0.004
PROF_NB = int(round(2 * CTRL_HI / PROF_BIN))  # signed offsets -0.4 .. +0.4
CHEM = [k for k in LOSSES if k != "13C"]
SETS = ("MAIN", "CHNO", "FAKE")


def chno_masses(n=200, seed=0) -> np.ndarray:
    M = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956}
    cur = np.array(list(LOSSES.values()) + [LOSSES[k] + 0.25 for k in MAIN])
    out = set()
    for c, h, nn, o in itertools.product(range(0, 13), range(0, 25), range(0, 4), range(0, 7)):
        m = c * M["C"] + h * M["H"] + nn * M["N"] + o * M["O"]
        if not (10 < m < 200) or c + nn + o == 0 or h > 2 * c + nn + 2:
            continue
        if np.abs(cur - m).min() < 0.05:
            continue
        out.add(round(m, 5))
    arr = np.array(sorted(out))
    return np.sort(np.random.default_rng(seed).choice(arr, n, replace=False))


def set_masses() -> dict[str, np.ndarray]:
    return {"MAIN": np.sort([LOSSES[k] for k in MAIN]), "CHNO": chno_masses(),
            "FAKE": np.sort([LOSSES[k] + 0.25 for k in MAIN])}


def spec_forward_blocked(spec, batch, block=None, ablate=None):
    """SpectrumEncoder.encode replica (as p2_inv_circuit_probe.spec_forward) with optional (B, N, N) bool pairs
    whose attention is blocked in every layer and head. Returns the final residual state."""
    seg = batch["tok_spec"].long()
    own = seg.clamp(min=0)
    tok = spec.peak_in(peak_feats(spec, batch, ablate))
    cf, adduct, lib, domain = cond_inputs(spec, batch)
    c = spec.cond(cf) + spec.adduct(adduct) + spec.domain(domain) + spec.lib(lib)
    x = torch.where(batch["tok_cond"][..., None], c[own], tok)
    allowed = seg[:, :, None] == seg[:, None, :]
    if block is not None:
        allowed = allowed & ~block
    allowed = allowed[:, None]
    for layer in spec.layers:
        B, N, d = x.shape
        H = layer.heads
        q, k, v = layer.qkv(layer.ln1(x)).view(B, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).reshape(B, N, d)
        x = x + layer.out(a)
        x = x + layer.ffn(layer.ln2(x))
    return x


def relation_pairs(batch, masses: torch.Tensor, tol=TOL) -> torch.Tensor:
    """(B, N, N) bool: both tokens peaks of the same spectrum, distinct, abs m/z difference within tol of a mass."""
    seg = batch["tok_spec"].long()
    peak = (seg >= 0) & ~batch["tok_cond"]
    mz = batch["tok_mz"].double()
    ad = (mz[:, :, None] - mz[:, None, :]).abs()
    hit = torch.zeros_like(ad, dtype=torch.bool)
    for m in masses.tolist():
        hit |= (ad - m).abs() < tol
    same = (seg[:, :, None] == seg[:, None, :]) & peak[:, :, None] & peak[:, None, :]
    eye = torch.eye(seg.shape[1], dtype=torch.bool, device=seg.device)[None]
    return hit & same & ~eye


@torch.no_grad()
def part_r(model, spectra, specs, shape, device, sets):
    spec = model.spec
    nl, H = len(spec.layers), spec.layers[0].heads
    S = len(specs)
    ns = len(SETS)
    acc = torch.zeros(S, nl * H, ns, 2, 3, device=device, dtype=torch.float64)  # [exact, ctrl] x [sum r, sum logit, n]
    prof = torch.zeros(nl * H, ns, PROF_NB, 2, device=device, dtype=torch.float64)  # pooled residual sum, count
    allm = torch.tensor(np.concatenate([sets[s] for s in SETS] + [np.array(list(LOSSES.values()))]), device=device,
                        dtype=torch.float64)
    sm = {s: torch.tensor(sets[s], device=device, dtype=torch.float64) for s in SETS}
    for a, _n, v in unique_batches(shape, spectra, specs, B=50):
        v = {k: t.to(device) for k, t in v.items()}
        seg = v["tok_spec"].long()
        peak = (seg >= 0) & ~v["tok_cond"]
        Bn, N = seg.shape
        same = (seg[:, :, None] == seg[:, None, :]) & peak[:, :, None] & peak[:, None, :]
        Mpp = same & ~torch.eye(N, dtype=torch.bool, device=device)[None]
        mz = v["tok_mz"].double()
        ad = (mz[:, :, None] - mz[:, None, :]).abs()
        exact_any = torch.zeros_like(Mpp)
        for m in allm.tolist():
            exact_any |= (ad - m).abs() < TOL
        pr, pq, pk = Mpp.nonzero(as_tuple=True)
        sidx = a + seg[pr, pq]
        adp = ad[pr, pq, pk]
        cat = {}
        for j, s in enumerate(SETS):
            ms = sm[s]  # sorted
            j_hi = torch.searchsorted(ms, adp).clamp(max=len(ms) - 1)
            j_lo = (j_hi - 1).clamp(min=0)
            o_hi, o_lo = adp - ms[j_hi], adp - ms[j_lo]
            o = torch.where(o_hi.abs() < o_lo.abs(), o_hi, o_lo)  # signed offset from the nearest mass of the set
            ex = o.abs() < TOL
            ct = (o.abs() >= CTRL_LO) & (o.abs() < CTRL_HI) & ~exact_any[pr, pq, pk]
            inprof = o.abs() < CTRL_HI
            pbin = ((o + CTRL_HI) / PROF_BIN).long().clamp(0, PROF_NB - 1)
            cat[s] = (ex, ct, inprof, pbin)
        cnt_r = Mpp.sum(-1).clamp(min=1).double()  # per query
        cnt_c = Mpp.sum(-2).clamp(min=1).double()  # per key
        cnt_g = Mpp.flatten(1).sum(-1).clamp(min=1).double()
        with torch.autocast("cuda", dtype=AMP):
            x = None
            # replicate the encoder layer by layer to read pre-softmax logits
            own = seg.clamp(min=0)
            tok = spec.peak_in(peak_feats(spec, v))
            cf, adduct, lib, domain = cond_inputs(spec, v)
            c = spec.cond(cf) + spec.adduct(adduct) + spec.domain(domain) + spec.lib(lib)
            x = torch.where(v["tok_cond"][..., None], c[own], tok)
            allowed = (seg[:, :, None] == seg[:, None, :])[:, None]
            for li, layer in enumerate(spec.layers):
                d = x.shape[-1]
                q, k, vv = layer.qkv(layer.ln1(x)).view(Bn, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
                q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
                lg = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // H)  # (B, H, N, N)
                lgm = lg.double() * Mpp[:, None]
                rmean = lgm.sum(-1) / cnt_r[:, None]  # (B, H, N)
                cmean = lgm.sum(-2) / cnt_c[:, None]
                gmean = lgm.flatten(2).sum(-1) / cnt_g[:, None]  # (B, H)
                res = lg.double() - rmean[..., :, None] - cmean[..., None, :] + gmean[..., None, None]
                rp = res.permute(0, 2, 3, 1)[pr, pq, pk]  # (Np, H)
                lp = lg.double().permute(0, 2, 3, 1)[pr, pq, pk]
                for j, s in enumerate(SETS):
                    ex, ct, inprof, pbin = cat[s]
                    for ci_, m_ in enumerate((ex, ct)):
                        mf = m_.double()
                        for h in range(H):
                            jj = li * H + h
                            acc[:, jj, j, ci_, 0].index_add_(0, sidx, rp[:, h] * mf)
                            acc[:, jj, j, ci_, 1].index_add_(0, sidx, lp[:, h] * mf)
                            acc[:, jj, j, ci_, 2].index_add_(0, sidx, mf)
                    for h in range(H):
                        jj = li * H + h
                        prof[jj, j, :, 0].index_add_(0, pbin[inprof], rp[inprof, h])
                        prof[jj, j, :, 1].index_add_(0, pbin[inprof], torch.ones_like(rp[inprof, h]))
                p = torch.softmax(lg.masked_fill(~allowed, -torch.inf), -1)
                aa = (p.to(vv.dtype) @ vv).transpose(1, 2).reshape(Bn, N, d)
                x = x + layer.out(aa)
                x = x + layer.ffn(layer.ln2(x))
                del lg, lgm, res, rp, lp, p
    return {"acc": acc.float().cpu().numpy(), "prof": prof.float().cpu().numpy()}


@torch.no_grad()
def part_m(model, spectra, ev, shape, device):
    spec = model.spec
    # mean-ablation of the three most-energetic fine periods (12.6, 15.9, 20.0 mDa; both banks, sin and cos)
    periods = torch.exp(torch.linspace(math.log(1e-3), math.log(2000.0), 64))
    fine = torch.nonzero((periods > 0.012) & (periods < 0.021)).flatten()
    fs, nt = 0.0, 0
    for _a, _n, v in unique_batches(shape, spectra, ev.specs):
        v = {k: t.to(device) for k, t in v.items()}
        pkm = (v["tok_spec"] >= 0) & ~v["tok_cond"]
        fs = fs + peak_feats(spec, v)[pkm].double().sum(0)
        nt += int(pkm.sum())
    ab_fine = (torch.cat([b * 128 + o + fine for b in (0, 1) for o in (0, 64)]).to(device), (fs / nt).float())
    log(f"fine periods ablated: {periods[fine].tolist()}")
    from torch.utils.data import DataLoader
    C = ev.C
    n = len(ev.cand_spec)
    scores = {}
    blocked = {}
    exact_m = torch.tensor([LOSSES[k] for k in CHEM], device=device, dtype=torch.float64)
    fake_m = exact_m + 0.25
    scale = model.scale().float()
    loader = DataLoader(ev, batch_size=None, shuffle=False, num_workers=12)
    for bno, item in enumerate(loader):
        v = dict(shape.views(item["buf"].to(device)))
        units = ev.units[ev.plans[item["index"]]]
        u, c, dest = pairs_of(units, C, device)
        slot = u * C + c
        seg = v["tok_spec"].long()
        peak = (seg >= 0) & ~v["tok_cond"]
        same = (seg[:, :, None] == seg[:, None, :]) & peak[:, :, None] & peak[:, None, :]
        with torch.autocast("cuda", dtype=AMP):
            mol, states, valid = model.molecules(v)
            m_pair = mol.float()[slot]
            ctok = v["spec_tok"].long()
            for arm, ms in (("base", None), ("block_exact", exact_m), ("block_fake", fake_m), ("fine", None)):
                blk = None if ms is None else relation_pairs(v, ms)
                if blk is not None:
                    st = blocked.setdefault(arm, [0.0, 0.0])
                    st[0] += float(blk.sum())
                    st[1] += float(same.sum() - same.diagonal(dim1=1, dim2=2).sum())
                x = spec_forward_blocked(spec, v, blk, ab_fine if arm == "fine" else None)
                tf = spec.ln(x).flatten(0, 1)
                emb = F.normalize(spec.out(tf[ctok]).float(), dim=-1)
                ret = scale * (emb[u] * m_pair).sum(-1)
                cr = cross_logits(model, v, tf, states, valid)[u, c]
                for nm, val in (("ret", ret), ("cross", cr)):
                    key = f"{nm}_{arm}"
                    if key not in scores:
                        scores[key] = torch.full((n,), float("nan"), device=device)
                    scores[key][dest] = val.float()
        if bno % 20 == 0:
            log(f"part M batch {bno}/{len(ev)}")
    for arm in ("base", "block_exact", "block_fake", "fine"):
        scores[f"sum_{arm}"] = scores[f"ret_{arm}"] + scores[f"cross_{arm}"]
    rr = {}
    for prefix in ("val", "val_hard"):
        among = ev.among(prefix, device)
        for name, sc in scores.items():
            r_, _ = ev.ranks(torch.nan_to_num(sc, nan=-1e9), among, device)
            rr[f"{prefix}|{name}"] = r_.cpu().numpy().astype(np.float32)
    return rr, {k: v[0] / max(v[1], 1) for k, v in blocked.items()}


def part_c(spectra, specs, mols, cross_peaks, max_peaks):
    from casmi.inverse.annotate import A_MATCHED, N_ANN, annotate, ion_deltas
    from casmi.inverse.train import OWNER
    form = mols.formulas[OWNER][spectra.mol_id[specs]]
    shifts = (0.0, 0.02, -0.02, 0.05, -0.05)
    bins = ((0, cross_peaks), (cross_peaks, max_peaks), (max_peaks, 10 ** 9))
    out = np.zeros((len(specs), len(shifts), len(bins), 2))  # annotated, total
    for k, s in enumerate(specs.tolist()):
        m, i = spectra.peaks(s)
        m, i = np.asarray(m, np.float64), np.asarray(i, np.float64)
        a = int(spectra.adduct_id[s])
        if a < 0 or not len(m):
            continue
        deltas = ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a]))
        order = np.argsort(-i, kind="stable")
        rk = np.empty(len(m), np.int64)
        rk[order] = np.arange(len(m))
        for si, sh in enumerate(shifts):
            res = np.zeros((len(m), N_ANN), np.int16)
            annotate(np.asarray(form[k], np.int64), m + sh, deltas, res)
            matched = res[:, A_MATCHED] > 0
            for bi, (lo, hi) in enumerate(bins):
                sel = (rk >= lo) & (rk < hi)
                out[k, si, bi] = [matched[sel].sum(), sel.sum()]
    return out, np.array(shifts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--population", required=True, choices=("val", "npx"))
    ap.add_argument("--parts", default="RMC")
    ap.add_argument("--limit", type=int, default=0, help="smoke: spectra for R/C, batches ignored")
    args = ap.parse_args()
    from casmi.cuda_graph import use_expandable_segments
    use_expandable_segments()
    out = OUT / "smoke" if args.limit else OUT
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    spectra, mols, ev, shape = build_population(cfg, population=args.population)
    specs = ev.specs[:args.limit] if args.limit else ev.specs
    sets = set_masses()
    tag = f"{args.ckpt}_{args.population}"
    log(f"{tag}: {len(specs)} spectra ({time.time() - t0:.0f}s)")
    if "R" in args.parts:
        r = part_r(model, spectra, specs, shape, device, sets)
        np.savez_compressed(out / f"rel_{tag}.npz", spec_mol=spectra.mol_id[specs], sets=np.array(SETS),
                            prof_bin=PROF_BIN, ctrl_hi=CTRL_HI, **{f"mass_{k}": v for k, v in sets.items()}, **r)
        log(f"part R done ({time.time() - t0:.0f}s)")
    if "C" in args.parts and args.ckpt == "frag":  # data-only; identical for both checkpoints
        cc, shifts = part_c(spectra, specs, mols, cfg["model"]["cross_peaks"], cfg["max_peaks"])
        np.savez_compressed(out / f"chance_ann_{args.population}.npz", ann=cc, shifts=shifts,
                            spec_mol=spectra.mol_id[specs])
        log(f"part C done ({time.time() - t0:.0f}s)")
    if "M" in args.parts and not args.limit:
        rr, frac = part_m(model, spectra, ev, shape, device)
        from casmi.inverse.train import ISOMER_SETS
        n_iso = {f"n_iso|{p}": np.bincount(ev.cand_spec[np.isin(ev.cand_src, ISOMER_SETS[p])], minlength=len(ev.specs))
                 for p in ("val", "val_hard")}
        np.savez_compressed(out / f"block_{tag}.npz", spec_mol=spectra.mol_id[ev.specs],
                            lib_id=np.asarray(spectra.lib_id)[ev.specs], **n_iso,
                            frac_block_exact=frac["block_exact"], frac_block_fake=frac["block_fake"], **rr)
        log(f"part M done ({time.time() - t0:.0f}s): blocked pair fractions {frac}; "
            + ", ".join(f"{k} {v.mean():.4f}" for k, v in rr.items() if k.startswith("val|")))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
