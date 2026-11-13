"""Phase-2 obs: inverse spectrum-encoder activations and input Jacobians by population (GPU, BF16).

Populations are those of `p2_obs_survey.populations` (training strata, val, eval pools, npx) plus the visible
test placeholder. The training strata are split by structure into a reference half (the "training
distribution") and a control half (in-distribution spectra of structures absent from the reference).

Per spectrum, under two conditionings (`native`: as scoring conditions it, i.e. unseen libraries -> unknown;
`unk`: every spectrum as the unknown library): the raw 512-d output (pre-normalisation), the residual norms
of the condition token and the mean peak token after each layer. The spectrum encoder runs eagerly under
BF16 autocast, as `casmi.inverse.score.embed_spectra` does.

Input Jacobians (subset per group): with random Gaussian probes v, E ||d(v . e)/dx_c||^2 = ||J_c||_F^2 of the unit
embedding e w.r.t. each input channel c of `spec.peak_in` (m/z band k, loss band k, sqrt intensity, log
intensity), `spec.cond` (precursor band k, CE has / mean / spread, precursor scalar) and the condition embedding
vectors (adduct, domain, library). Also the first-order contribution energy sum_tokens (g_c . (x_c - mean_c))^2.

    uv run python -m scripts.weight_space.p2_obs_act --ckpt frag
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/weight_space"))
from inverse_common import load_model, log  # noqa: E402

from scripts.weight_space.p2_obs_survey import populations  # noqa: E402

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
N_F = 64
MAX_PEAKS, ROW_LEN = 128, 136
JAC_N = 384
PROBES = 4


def all_populations(store):
    pops = populations(store)
    mol = np.asarray(store.mol_id)
    out = {}
    for k, v in pops.items():
        if k.startswith("train|"):
            # structure-level split: one bit of a multiplicative hash of mol_id (int64 arithmetic)
            ref = ((mol[v].astype(np.int64) * 2654435761) % 2**32 >> 16) & 1 == 0
            out[k + "|ref"], out[k + "|ctl"] = v[ref], v[~ref]
        else:
            out[k] = v
    return out


class Recorder:
    """Per-layer residual norms at each spectrum's condition token and averaged over its peak tokens."""

    def __init__(self, spec):
        self.spec, self.norms, self.h = spec, [], []
        for layer in spec.layers:
            self.h.append(layer.register_forward_hook(lambda m, i, o: self.norms.append(o.float().norm(dim=-1))))

    def close(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def encode(model, store, ids: np.ndarray, device, chunk: int = 1024) -> dict[str, np.ndarray]:
    from casmi.inverse.data import collate_spectra
    spec = model.spec
    rec = Recorder(spec)
    raws, cond_n, peak_n = [], [], []
    for a in range(0, len(ids), chunk):
        part = ids[a:a + chunk].tolist()
        b = {k: v.to(device) for k, v in collate_spectra(store, part, MAX_PEAKS, ROW_LEN).items()}
        rec.norms.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, raw = spec.encode(b, return_raw=True)
        raws.append(raw.float().cpu())
        seg = b["tok_spec"].long()
        peak = (seg >= 0) & ~b["tok_cond"]
        n = len(part)
        flat_seg = torch.where(peak, seg, n).flatten()
        cnt = torch.bincount(flat_seg, minlength=n + 1)[:n].clamp(min=1).float()
        cn, pn = [], []
        for nm in rec.norms:  # (R, L)
            cn.append(nm.flatten()[b["spec_tok"].long()])
            pn.append(torch.zeros(n + 1, device=device).index_add_(0, flat_seg, nm.flatten())[:n] / cnt)
        cond_n.append(torch.stack(cn, 1).cpu())
        peak_n.append(torch.stack(pn, 1).cpu())
    rec.close()
    return {"raw": torch.cat(raws).numpy(), "cond_norm": torch.cat(cond_n).numpy(), "peak_norm": torch.cat(peak_n).numpy()}


def jacobians(model, store, ids: np.ndarray, device, peak_mean: torch.Tensor, cond_mean: torch.Tensor,
              chunk: int = 96) -> dict[str, np.ndarray]:
    """Per spectrum: ||J_c||_F^2 and first-order contribution energy for every input channel group."""
    from casmi.inverse.data import collate_spectra
    spec = model.spec
    cap = {}

    def pre(name):
        def f(m, inp):
            x = inp[0].detach().float().requires_grad_(True)
            cap[name] = x
            return (x,)
        return f

    def post(name):
        def f(m, inp, out):
            out = out.detach().float().requires_grad_(True)
            cap[name] = out
            return out
        return f

    hs = [spec.peak_in.register_forward_pre_hook(pre("peak")), spec.cond.register_forward_pre_hook(pre("cond"))]
    hs += [getattr(spec, e).register_forward_hook(post(e)) for e in ("adduct", "domain", "lib")]
    names = ([f"mz{k}" for k in range(N_F)] + [f"loss{k}" for k in range(N_F)] + ["sqrt_int", "log_int"]
             + [f"prec{k}" for k in range(N_F)] + ["ce_has", "ce_mean", "ce_spread", "prec_scalar"]
             + ["adduct", "domain", "lib"])
    pcols = [np.r_[k, N_F + k] for k in range(N_F)] + [np.r_[2 * N_F + k, 3 * N_F + k] for k in range(N_F)] + [
        np.r_[4 * N_F], np.r_[4 * N_F + 1]]
    ccols = [np.r_[k, N_F + k] for k in range(N_F)] + [np.r_[2 * N_F + j] for j in range(4)]
    J = np.zeros((len(ids), len(names)))
    G = np.zeros((len(ids), len(names)))
    gen = torch.Generator(device=device).manual_seed(0)
    try:
        for a in range(0, len(ids), chunk):
            part = ids[a:a + chunk].tolist()
            n = len(part)
            b = {k: v.to(device) for k, v in collate_spectra(store, part, MAX_PEAKS, ROW_LEN).items()}
            seg = b["tok_spec"].long()
            peak = ((seg >= 0) & ~b["tok_cond"]).flatten()
            fseg = torch.where(peak, seg.flatten(), n)
            for _ in range(PROBES):
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = spec(b).float()
                v = torch.randn(e.shape, generator=gen, device=device)
                xs = [cap["peak"], cap["cond"], cap["adduct"], cap["domain"], cap["lib"]]
                grads = torch.autograd.grad((e * v).sum(), xs)
                gp = grads[0].reshape(-1, grads[0].shape[-1])
                xp = cap["peak"].detach().reshape(-1, gp.shape[-1]) - peak_mean
                gc, xc = grads[1], cap["cond"].detach() - cond_mean
                j = 0
                for cols in pcols:
                    c = torch.as_tensor(cols, device=device)
                    g2 = (gp[:, c] ** 2).sum(1)
                    gx = ((gp[:, c] * xp[:, c]).sum(1)) ** 2
                    J[a:a + n, j] += (torch.zeros(n + 1, device=device).index_add_(0, fseg, g2)[:n] / PROBES).cpu().numpy()
                    G[a:a + n, j] += (torch.zeros(n + 1, device=device).index_add_(0, fseg, gx)[:n] / PROBES).cpu().numpy()
                    j += 1
                for cols in ccols:
                    c = torch.as_tensor(cols, device=device)
                    J[a:a + n, j] += ((gc[:, c] ** 2).sum(1) / PROBES).cpu().numpy()
                    G[a:a + n, j] += (((gc[:, c] * xc[:, c]).sum(1)) ** 2 / PROBES).cpu().numpy()
                    j += 1
                for k, nm in enumerate(("adduct", "domain", "lib")):
                    g = grads[2 + k]
                    x = cap[nm].detach()
                    J[a:a + n, j] += ((g ** 2).sum(1) / PROBES).cpu().numpy()
                    G[a:a + n, j] += (((g * x).sum(1)) ** 2 / PROBES).cpu().numpy()
                    j += 1
    finally:
        for h in hs:
            h.remove()
    return {"names": np.array(names), "J": J, "G": G}


@torch.no_grad()
def feature_means(model, store, ids: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean peak_in and cond inputs over these spectra's peaks / spectra (the contribution baseline)."""
    from casmi.inverse.data import collate_spectra
    spec = model.spec
    cap = {}
    hs = [spec.peak_in.register_forward_pre_hook(lambda m, i: cap.__setitem__("peak", i[0].float())),
          spec.cond.register_forward_pre_hook(lambda m, i: cap.__setitem__("cond", i[0].float()))]
    ps, cs, npk, nc = 0, 0, 0, 0
    for a in range(0, len(ids), 1024):
        b = {k: v.to(device) for k, v in collate_spectra(store, ids[a:a + 1024].tolist(), MAX_PEAKS, ROW_LEN).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            spec(b)
        seg = b["tok_spec"].long()
        peak = ((seg >= 0) & ~b["tok_cond"])
        ps = ps + cap["peak"][peak].double().sum(0)
        npk += int(peak.sum())
        cs = cs + cap["cond"].double().sum(0)
        nc += cap["cond"].shape[0]
    for h in hs:
        h.remove()
    return (ps / npk).float(), (cs / nc).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    from casmi.spectra import SpectrumStore
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    model.eval()
    store = SpectrumStore()
    test = SpectrumStore(ROOT / "data/test/spectra_store")
    pops = all_populations(store)
    pops_items = [(k, store, v) for k, v in pops.items()] + [("test_placeholder", test, np.arange(len(test)))]
    log({k: len(v) for k, _, v in pops_items})
    seen = model.spec.lib_seen.clone()
    rows = []
    arrays = {}
    for cond in ("native", "unk"):
        if cond == "unk":
            model.spec.condition_all_as_unseen()
        for name, st, ids in pops_items:
            r = encode(model, st, ids, device)
            arrays[f"{cond}|{name}|raw"] = r["raw"].astype(np.float16)
            arrays[f"{cond}|{name}|cond_norm"] = r["cond_norm"].astype(np.float32)
            arrays[f"{cond}|{name}|peak_norm"] = r["peak_norm"].astype(np.float32)
            if cond == "native":
                rows.append(pl.DataFrame({"pop": name, "row": ids.astype(np.int64)}))
        model.spec.lib_seen.copy_(seen)
        log(f"encoded {cond} ({time.time() - t0:.0f}s)")
    pl.concat(rows).write_parquet(OUT / f"act_index_{args.ckpt}.parquet")
    np.savez(OUT / f"act_{args.ckpt}.npz", **arrays)
    # Jacobians, native conditioning, on subsets.
    ref_ids = np.concatenate([v for k, v in pops.items() if k.endswith("|ref")])
    pm, cm = feature_means(model, store, ref_ids[:: max(1, len(ref_ids) // 20000)], device)
    rng = np.random.default_rng(0)
    groups = {"train_e180": pops["train|enveda-180|timstof|ctl"],
              "train_orbitrap": np.concatenate([v for k, v in pops.items() if k.endswith("orbitrap|ctl")]),
              "train_qtof": np.concatenate([v for k, v in pops.items() if k.endswith("qtof|ctl")]),
              "val": pops["val"], "npx": pops["npx"], "pool_pub": pops["pool|pub"], "pool_np": pops["pool|np"]}
    jac = {}
    for g, ids in groups.items():
        sel = np.sort(rng.choice(ids, min(JAC_N, len(ids)), replace=False))
        r = jacobians(model, store, sel, device, pm, cm)
        jac[f"{g}|ids"], jac[f"{g}|J"], jac[f"{g}|G"] = sel, r["J"], r["G"]
        jac["names"] = r["names"]
        log(f"jacobian {g} ({time.time() - t0:.0f}s)")
    np.savez(OUT / f"jac_{args.ckpt}.npz", **jac)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
