"""Held-out isomer ranking of an inverse checkpoint under in-place weight/buffer edits ("arms").

Uses the training validation population and ranking code (`IsomerEval`, `rank_true`), the compiled
static forward and CUDA graph replay in native BF16 autocast, as `casmi.inverse.train` evaluates.
Every arm is applied to the same collated batch (collation dominates cost), then exactly restored.

Outputs (OUT/eval_<ckpt>.npz, .json): per-spectrum reciprocal ranks per arm x candidate set x score
(retrieval `isomer`, `cross`, `sum`), per-candidate baseline scores, and baseline embedding statistics.

    uv run python scripts/weight_space/inverse_eval.py --ckpt frag --arms baseline,lib_unknown
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from inverse_common import LOGGED, OUT, load_model, build_population, log

N_F = 64
PERIODS = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), N_F))
BANDS = {"fine": PERIODS < 0.1, "nominal": (PERIODS >= 0.1) & (PERIODS < 3), "mid": (PERIODS >= 3) & (PERIODS < 100),
         "coarse": PERIODS >= 100}
FP_BLOCKS = {"morgan": (0, 4096), "pair": (4096, 6144), "torsion": (6144, 7168)}


def bank_cols(bank: int, sel: np.ndarray) -> np.ndarray:
    """peak_in input columns of Fourier bank 0 (peak m/z) or 1 (neutral loss) at selected frequencies."""
    k = np.flatnonzero(sel)
    return np.r_[bank * 2 * N_F + k, bank * 2 * N_F + N_F + k]


class Arms:
    """Named in-place edits. Each returns the state names it touched; `restore` copies them back."""

    def __init__(self, model, ctx: dict):
        self.m, self.ctx = model, ctx
        self.orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.named = dict(model.state_dict())  # live references (params and buffers)

    def restore(self, names):
        with torch.no_grad():
            for n in names:
                self.named[n].copy_(self.orig[n])

    def _mean_ablate(self, lin: str, cols: np.ndarray, mean: np.ndarray) -> list[str]:
        W, b = self.named[f"{lin}.weight"], self.named[f"{lin}.bias"]
        c = torch.as_tensor(cols, device=W.device)
        mu = torch.as_tensor(mean[cols], device=W.device, dtype=W.dtype)
        b.add_(W[:, c] @ mu)
        W[:, c] = 0
        return [f"{lin}.weight", f"{lin}.bias"]

    def _zero(self, *names) -> list[str]:
        for n in names:
            self.named[n].zero_()
        return list(names)

    @torch.no_grad()
    def apply(self, arm: str) -> list[str]:
        ctx, N = self.ctx, self.named
        if arm == "baseline":
            return []
        if "&" in arm:  # composite: a&b applies both edits (e.g. test conditioning plus a domain swap)
            return [n for part in arm.split("&") for n in self.apply(part)]
        if arm == "lib_unknown":  # every spectrum conditioned as the unseen-library slot, as a test spectrum is
            N["spec.lib_seen"].zero_()
            return ["spec.lib_seen"]
        if arm == "unseen_as_e180":  # unseen-library spectra conditioned as enveda-180 (condition_unseen_as)
            from casmi.spectra import LIB_INDEX
            N["spec.unseen_lib"].fill_(LIB_INDEX["enveda-180"])
            return ["spec.unseen_lib"]
        if arm.startswith("dom_") and "_as_" in arm:  # dom_<src>_as_<dst>: the src domain row replaced by dst's
            from casmi.data.domains import DOMAIN_INDEX  # (dst "zero": a zero row; "meanhr": mean of qtof/orbitrap/itft)
            src, dst = arm[len("dom_"):].split("_as_")
            w = N["spec.domain.weight"]
            if dst == "zero":
                row = torch.zeros_like(w[0])
            elif dst == "meanhr":
                row = w[[DOMAIN_INDEX[d] for d in ("qtof", "orbitrap", "itft")]].mean(0)
            else:
                row = w[DOMAIN_INDEX[dst]].clone()
            for d in src.split("+"):
                w[DOMAIN_INDEX[d]] = row
            return ["spec.domain.weight"]
        if arm == "cond_prec_fourier":  # precursor Fourier features of the condition MLP, mean-ablated
            return self._mean_ablate("spec.cond.0", np.arange(2 * N_F), ctx["cond_mean"])
        if arm == "cond_prec_all":  # also the precursor/1000 scalar: the condition token gets no precursor mass
            return self._mean_ablate("spec.cond.0", np.r_[np.arange(2 * N_F), 2 * N_F + 3], ctx["cond_mean"])
        if arm.startswith("band_"):  # band_<name>: that Fourier band of peak m/z and neutral loss, mean-ablated
            sel = BANDS[arm[5:]]
            return self._mean_ablate("spec.peak_in.0", np.r_[bank_cols(0, sel), bank_cols(1, sel)], ctx["peak_mean"])
        if arm == "loss_bank":  # the whole neutral-loss bank (precursor-relative coordinates)
            return self._mean_ablate("spec.peak_in.0", bank_cols(1, np.ones(N_F, bool)), ctx["peak_mean"])
        if arm.startswith("spec_pc"):  # spec_pc<k>: top-k centred principal directions of the raw embedding removed
            k = int(arm[7:])
            U = torch.as_tensor(ctx["spec_pcs"][:, :k], device=N["spec.out.weight"].device)
            mu = torch.as_tensor(ctx["spec_raw_mean"], device=U.device)
            W, b = N["spec.out.weight"], N["spec.out.bias"]
            P = torch.eye(U.shape[0], device=U.device) - U @ U.T
            W.copy_(P @ W)
            b.copy_(P @ b + U @ (U.T @ mu))
            return ["spec.out.weight", "spec.out.bias"]
        if arm.startswith("fp_rare"):  # fp_rare<e>: rows of bits in < 10^-e of training owner structures zeroed
            freq = np.load(OUT / "fp_bit_owner_freq.npy")
            rows = torch.as_tensor(np.flatnonzero(freq < 10.0 ** -int(arm[7:])), device=N["mol.fp.fp_weight"].device)
            N["mol.fp.fp_weight"][rows] = 0
            return ["mol.fp.fp_weight"]
        if arm.startswith("fp_") and arm[3:-5] in FP_BLOCKS:  # fp_<block>_zero
            a, b = FP_BLOCKS[arm[3:-5]]
            N["mol.fp.fp_weight"][a:b] = 0
            return ["mol.fp.fp_weight"]
        if arm == "glob_zero":  # graph global token starts from zero for every molecule: no fingerprint input
            return self._zero("mol.fp.net.6.weight", "mol.fp.net.6.bias")
        if arm == "graph_off":  # every graph-tower block made the identity: embedding from LN(fingerprint MLP)
            names = []
            for i in range(6):
                names += self._zero(*(f"mol.graph.layers.{i}.{p}" for p in ("out.weight", "out.bias", "ffn.2.weight",
                                                                                "ffn.2.bias")))
            return names
        if arm == "x_ann69":  # signed mass error column
            N["cross.ann_in.weight"][:, 69] = 0
            return ["cross.ann_in.weight"]
        if arm == "x_ann":  # every annotation feature (bias kept)
            return self._zero("cross.ann_in.weight")
        if arm == "x_frag_code":
            return self._zero("cross.frag_in.weight")
        if arm == "x_frag_states":  # pooled matched-fragment / complement atom states
            return self._zero("cross.frag_states.weight", "cross.frag_states.bias")
        if arm == "x_qin":  # the spectrum encoder's token states into the cross queries (bias kept)
            return self._zero("cross.q_in.weight")
        if arm.startswith("x_crossattn"):  # x_crossattn<i>: peak -> atom attention of cross layer i
            i = int(arm[11:])
            return self._zero(f"cross.cross.{i}.out.weight", f"cross.cross.{i}.out.bias")
        if arm.startswith("spec_attn"):
            i = int(arm[9:])
            return self._zero(f"spec.layers.{i}.out.weight", f"spec.layers.{i}.out.bias")
        raise ValueError(arm)


@torch.no_grad()
def feature_context(model, spectra, specs, shape, device) -> dict:
    """Mean-ablation targets and raw-embedding principal directions over the population's unique spectra."""
    spec = model.spec
    f1, c1, raws, nt = 0.0, 0.0, [], 0
    for a in range(0, len(specs), 200):
        ids = specs[a:a + 200].tolist()
        buf, _ = shape.collate(spectra, ids, None)
        v = dict(shape.views(buf.to(device)))
        n = len(ids)
        for k in ("spec_tok", "adduct_id", "domain_id", "lib_id", "precursor_mz", "ce"):
            v[k] = v[k][:n]
        mz, inten, seg = v["tok_mz"], v["tok_int"], v["tok_spec"].long()
        prec = v["precursor_mz"]
        feats = torch.cat([spec.fourier(mz), spec.fourier(prec[seg.clamp(min=0)] - mz), inten[..., None],
                           torch.log(inten.clamp(min=1e-4))[..., None] / 10], -1)
        peak = (seg >= 0) & ~v["tok_cond"]
        f1 = f1 + feats[peak].double().sum(0)
        nt += int(peak.sum())
        ce = v["ce"]
        known = torch.isfinite(ce)
        has = known.any(1, keepdim=True).float()
        mean = torch.where(known, ce, torch.zeros_like(ce)).sum(1, keepdim=True) / known.sum(1, keepdim=True).clamp(min=1)
        spread = (torch.where(known, ce, -torch.inf).amax(1, keepdim=True) - torch.where(known, ce, torch.inf).amin(1, keepdim=True))
        spread = torch.where(has > 0, spread, torch.zeros_like(spread))
        cf = torch.cat([spec.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()], -1)
        c1 = c1 + cf.double().sum(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raws.append(spec.encode(v, return_raw=True)[2].float())
    raw = torch.cat(raws).double()
    Xc = raw - raw.mean(0)
    _, vecs = torch.linalg.eigh(Xc.T @ Xc / len(raw))
    return {"peak_mean": (f1 / nt).cpu().numpy(), "cond_mean": (c1 / len(specs)).cpu().numpy(),
            "spec_pcs": vecs.flip(1)[:, :32].float().cpu().numpy(), "spec_raw_mean": raw.mean(0).float().cpu().numpy()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arms", default="baseline")
    ap.add_argument("--limit", type=int, default=0, help="batches (0: all)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--population", default="val", choices=("val", "npx"))
    args = ap.parse_args()
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.inverse.train import DECOY, FOREIGN, HARD, ISOMER_SETS, OWNER

    use_expandable_segments()
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg, init_sd = load_model(args.ckpt, device, init=True)
    spectra, mols, ev, shape = build_population(cfg, population=args.population)
    log(f"population: {len(ev.specs)} spectra, {len(ev.cand_spec)} candidates, {len(ev)} batches "
        f"({time.time() - t0:.0f}s)")
    ctx = feature_context(model, spectra, ev.specs, shape, device)
    W, W0 = model.state_dict()["mol.fp.fp_weight"].cpu(), init_sd["mol.fp.fp_weight"]
    ctx["untrained_rows"] = np.flatnonzero((W == W0).all(1).numpy())
    log(f"untrained fingerprint rows: {len(ctx['untrained_rows'])} / {W.shape[0]}")
    arms = args.arms.split(",")
    editor = Arms(model, ctx)
    fwd = GraphedForward(model, compile_static(model, cfg["compile_mode"]), StaticBatch(shape, device), torch.bfloat16)
    scale = model.scale().item()
    n, C = len(ev.cand_spec), ev.C
    bi = {a: torch.empty(n, device=device) for a in arms}
    xe = {a: torch.empty(n, device=device) for a in arms}
    S = len(ev.specs)
    spec_emb = torch.zeros(S, 512, device=device)
    mol_sum = {k: torch.zeros(S, 512, device=device, dtype=torch.float64) for k in (OWNER, DECOY, FOREIGN, HARD)}
    mol_cnt = {k: torch.zeros(S, device=device, dtype=torch.float64) for k in (OWNER, DECOY, FOREIGN, HARD)}
    mol_outer = torch.zeros(512, 512, device=device, dtype=torch.float64)
    cand_src = torch.from_numpy(ev.cand_src).to(device)
    cand_spec_t = torch.from_numpy(ev.cand_spec).to(device)
    loader = DataLoader(ev, batch_size=None, shuffle=False, num_workers=12, pin_memory=False)
    t1, waits, gpu = time.time(), 0.0, 0.0
    tw = time.time()
    for bno, item in enumerate(loader):
        if args.limit and bno >= args.limit:
            break
        waits += time.time() - tw
        tg = time.time()
        units = ev.units[ev.plans[item["index"]]]
        u = torch.from_numpy(np.repeat(np.arange(len(units)), units[:, 2] - units[:, 1])).to(device)
        c = torch.from_numpy(np.concatenate([np.arange(b - a) for _, a, b in units])).to(device)
        dest = torch.from_numpy(np.concatenate([np.arange(a, b) for _, a, b in units])).to(device)
        for arm in arms:
            touched = editor.apply(arm)
            out = fwd(item["buf"])
            bi[arm][dest] = scale * (out["spec"][u].float() * out["mol"][u * C + c].float()).sum(-1)
            xe[arm][dest] = out["cross"][u, c].float()
            if arm == "baseline":
                sp, mo = out["spec"][u].float(), out["mol"][u * C + c].float()
                k = cand_spec_t[dest]
                spec_emb[k] = sp
                for src in (OWNER, DECOY, FOREIGN, HARD):
                    sel = cand_src[dest] == src
                    mol_sum[src].index_add_(0, k[sel], mo[sel].double())
                    mol_cnt[src].index_add_(0, k[sel], torch.ones_like(k[sel], dtype=torch.float64))
                mol_outer += mo.double().T @ mo.double()
            editor.restore(touched)
        torch.cuda.synchronize()
        gpu += time.time() - tg
        tw = time.time()
        if bno % 20 == 0:
            log(f"batch {bno}/{len(ev)} wait {waits:.0f}s gpu {gpu:.0f}s")
    log(f"scored in {time.time() - t1:.0f}s (loader wait {waits:.0f}s, gpu {gpu:.0f}s)")
    res, rr_out = {"ckpt": args.ckpt, "n_spectra": S, "n_candidates": n, "scale": scale,
                   "n_structures": int(len(np.unique(spectra.mol_id[ev.specs]))), "arms": {}}, {}
    for arm in arms:
        m = {}
        for prefix in ISOMER_SETS:
            among = ev.among(prefix, device)
            for kind, score in (("isomer", bi[arm]), ("cross", xe[arm]), ("sum", bi[arm] + xe[arm])):
                rr, ce = ev.ranks(score, among, device)
                m[f"{prefix}_{kind}_mrr"] = rr.mean().item()
                m[f"{prefix}_{kind}_ce"] = ce.mean().item()
                rr_out[f"{arm}|{prefix}|{kind}"] = rr.cpu().numpy().astype(np.float32)
        res["arms"][arm] = m
        log(arm, {k: round(v, 4) for k, v in m.items() if k.endswith("mrr")})
    res["population"] = args.population
    if "baseline" in arms and args.population == "val":
        res["logged"] = LOGGED[args.ckpt]
        res["repro_delta"] = {k: res["arms"]["baseline"][k] - v for k, v in LOGGED[args.ckpt].items() if k != "step"}
        log("reproduction delta vs logged:", {k: round(v, 5) for k, v in res["repro_delta"].items()})
        extra = {"bi": bi["baseline"].cpu().numpy(), "xe": xe["baseline"].cpu().numpy(), "spec_emb": spec_emb.cpu().numpy(),
                 "mol_outer": mol_outer.cpu().numpy()}
        for src, name in ((OWNER, "owner"), (DECOY, "decoy"), (FOREIGN, "foreign"), (HARD, "hard")):
            extra[f"mol_sum_{name}"] = mol_sum[src].cpu().numpy().astype(np.float32)
            extra[f"mol_cnt_{name}"] = mol_cnt[src].cpu().numpy()
    elif "baseline" in arms:
        extra = {"bi": bi["baseline"].cpu().numpy(), "xe": xe["baseline"].cpu().numpy(), "spec_emb": spec_emb.cpu().numpy()}
    else:
        extra = {}
    for arm in arms:
        if arm != "baseline":
            extra[f"bi|{arm}"] = bi[arm].cpu().numpy()
            extra[f"xe|{arm}"] = xe[arm].cpu().numpy()
    tag = (f"_{args.population}" if args.population != "val" else "") + (f"_{args.tag}" if args.tag else "")
    np.savez_compressed(OUT / f"eval_{args.ckpt}{tag}.npz", specs=ev.specs, cand_src=ev.cand_src, cand_row=ev.cand_row,
                        cand_spec=ev.cand_spec, spec_mol=spectra.mol_id[ev.specs], **rr_out, **extra)
    (OUT / f"eval_{args.ckpt}{tag}.json").write_text(json.dumps(res, indent=1))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
