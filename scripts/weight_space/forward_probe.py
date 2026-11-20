"""Forward v2 activation probes and a small set of interpretive interventions on the frozen same-formula W1
development lists (data/tmp/fcp: 415 queries, ~390 same-formula candidates each). GPU job via mlq.

The model's forward is re-expressed as two compiled pieces (BF16 autocast, the same numerics as
`ForwardModel._forward_tensor`): `encode` (graph transformer + fragment pooling inputs) and `head`
(fragment MLP, FiLM, item logits, noise gate, mixture likelihood). Every arm feeds `head` tensors of the
same shapes, so one compiled graph serves all arms; arms differ only in tensor inputs:

  base                 unchanged (checked against model._forward_tensor on the first batches)
  pool_uniform[_hP]    attention pooling replaced by the uniform mean of the pooled values (all heads / head P)
  meanabl_<block>      one frag_mlp input block replaced by its mean over the batch's real fragment slots
  item_bias_only       item logits = item_out bias only (fragment states ignored; reachability remains)
  item_common_only     item_out rows all replaced by their mean row (one propensity per fragment, no ion contrasts)
  item_centered_only   item_out rows minus their mean row (ion contrasts only, shared propensity removed)
  no_multiplicity      same-formula fragment LSE replaced by log-mean-exp (no bonus for many isomeric fragments)
  lib_<id>, ce_none    acquisition condition inputs swapped (library / no collision energy)
  sigma_x2, sigma_half, offset_zero   measurement model perturbations

Exports (base arm) per real peak: gate-free density d = log(item density / uniform), weight, owner; per
spectrum: gate logit t, explained, owner. Activation statistics on the first --stats batches.

    uv run python scripts/weight_space/forward_probe.py [--start 0 --stop 1912 --stats 40 --part 0]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.cuda_graph import use_expandable_segments
from casmi.forward.data import ITEMS, N_BOND_CODES, SPD_GLOBAL_IN, SPD_SELF, BatchShape
from casmi.forward.likelihood import mixture_likelihood, scatter_lse
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, NOISE_GATE_BOUND, embed_sum, multi_hot
from casmi.forward.score import load_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/forward/probe"
PREP = ROOT / "data/tmp/fcp/batches.json"
BLOCKS = ("mean_in", "attn_in", "mean_out", "cut", "form", "glob")


def encode(model, b):
    """fragment_states up to the frag_mlp input blocks (non-query-pooling branch), plus pooling internals."""
    atom = b["tok_kind"] == 2
    atom_h, glob = model.mol(b["tok_feat"], b["tok_kind"], b["pair_code"], b["mol_tok"])
    atom_h = atom_h * atom[:, None].to(atom_h.dtype)
    T, d = atom_h.shape
    rows, L = b["pair_code"].shape[:2]
    C = b["chunk_row"].shape[0]
    lo, hi = b["frag_lo"], b["frag_hi"]
    SL = lo.shape[0]
    fm = b["frag_mol"]
    j = torch.arange(L, device=lo.device) - b["frag_base"].view(C, -1, 1)
    word = torch.where(j < 64, lo.view(C, -1, 1), hi.view(C, -1, 1))
    member = (((word >> (j & 63)) & 1) == 1) & (j >= 0) & (j < 128)
    with torch.autocast(atom_h.device.type, enabled=False):
        h32 = atom_h.float()
        base = 10 * torch.tanh(model.pool_q(h32) / 10)
        P = base.shape[-1]
        value = model.pool_v(h32).view(T, P, d // P)
        to_chunk = (b["chunk_row"][:, None] == torch.arange(rows, device=lo.device)).float()
        dense = member.float()
        w = torch.exp(base) * atom[:, None]
        wv = (w[..., None] * value).view(T, d)
        cols = (to_chunk @ torch.cat([h32, wv, w], -1).view(rows, -1)).view(C, L, -1)
        sum_in, num, den = torch.bmm(dense, cols).view(SL, -1).split([d, d, P], -1)
        attn_in = (num.view(SL, P, -1) / den[..., None].clamp_min(torch.finfo(torch.float32).tiny)).reshape(SL, d)
        n_in = dense.sum(-1).view(SL, 1)
        mol_sum = h32.new_zeros(glob.shape[0], d).index_add_(0, b["tok_mol"], h32)
        n_out = b["mol_atoms"][fm, None] - n_in
        mean_in = sum_in / n_in.clamp(min=1)
        mean_out = (mol_sum[fm] - sum_in) / n_out.clamp(min=1)
        value_mean = F.linear(mean_in, model.pool_v.weight, model.pool_v.bias)  # uniform pooling of the values
    dev = atom_h.device.type
    act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else atom_h.dtype
    cb = b["frag_cut_bonds"]
    valid = cb >= 0
    cbs = cb.clamp(min=0)
    bu = b["bond_u"][cbs]
    u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
    tu, tv = b["bond_tok"][cbs, 0], b["bond_tok"][cbs, 1]
    a_in, a_out = torch.where(u_in, tu, tv), torch.where(u_in, tv, tu)
    first, second = model.cut_mlp[0], model.cut_mlp[2]
    w_in, w_out, w_bond = first.weight.split(d, 1)
    tok = F.linear(atom_h.to(act), torch.cat([w_in, w_out]).to(act))
    bond_table = torch.cat([e.weight for e in model.bond_feat_emb]) @ w_bond.T
    bond = multi_hot(b["bond_feat"][cbs], [e.num_embeddings for e in model.bond_feat_emb]).to(act) @ bond_table.to(act)
    g = model.cut_mlp[1](tok[a_in, :d] + tok[a_out, d:] + bond + first.bias.to(act))
    cut = F.linear((g * valid[..., None]).sum(1), second.weight) + second.bias * valid.sum(1, keepdim=True)
    fv = b["formula_vec"][b["frag_formula"]].float()
    form = model.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], -1))
    w_cuts = model.frag_mlp[0].weight.split(d, 1)[5]
    cuts_table = (model.cuts_emb.weight @ w_cuts.T).to(act)
    cuts_term = multi_hot(b["frag_cuts"][:, None], [model.cuts_emb.num_embeddings]).to(act) @ cuts_table
    blocks = [v.to(act) for v in (mean_in, attn_in, mean_out, cut, form, glob[fm])]
    return {"blocks": blocks, "cuts_term": cuts_term, "glob": glob, "value_mean": value_mean.to(act), "n_in": n_in,
            "atom_h": atom_h, "base": base, "w": w, "den": den, "member": member, "a_in": a_in, "valid_cut": valid}


def head(model, b, blocks, cuts_term, glob_noise, cond, w_out, b_out, row_corr, offset, lsp, lsa):
    """frag_mlp .. likelihood from the given inputs; returns spec_ll, t, explained, gate-free peak density."""
    first = model.frag_mlp[0]
    dev = cond.device.type
    act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else cond.dtype
    W = first.weight.split(model.cfg.d_model, 1)
    Wcat = torch.cat([W[0], W[1], W[2], W[3], W[4], W[6]], 1).to(act)
    h = F.linear(torch.cat(blocks, -1), Wcat, first.bias.to(act))
    frag = model.frag_mlp[1:](h + cuts_term)
    row_spec = b["row_spec"]
    pair_spec = row_spec[b["pair_row"]]
    gamma, beta = model.film(cond).chunk(2, -1)
    projected = model.frag_proj(frag)
    hh = projected[b["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
    hidden = model.item_hidden(hh)
    with torch.autocast(dev, enabled=False):
        raw = F.linear(hidden.float(), w_out, b_out)
        logits = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
    R = row_spec.shape[0]
    row_logits = scatter_lse(logits, b["pair_row"], R) + row_corr[:, None]
    raw_t = model.noise_head(torch.cat([glob_noise[b["spec_mol"]], cond], -1)).float().squeeze(-1)
    t = NOISE_GATE_BOUND * torch.tanh(raw_t / NOISE_GATE_BOUND)
    out = mixture_likelihood(b, row_logits, t, offset, lsp, lsa)
    # Gate-free density relative to uniform (casmi.forward.transfer.gate_free_density).
    peak_spec = b["peak_spec"]
    e_peak = b["e_peak"]
    e_spec = peak_spec[e_peak]
    dom, mode = b["domain_id"][e_spec], b["mode"][e_spec]
    mz = b["e_mz"]
    dmz = b["e_dmz"] - offset[dom, mode] * mz * 1e-6
    var = (lsp[dom].exp() * mz * 1e-6).square() + lsa.exp().square()
    gauss = -.5 * dmz.square() / var - .5 * torch.log(2 * torch.pi * var)
    log_dist = out["log_item"] + F.softplus(t)[row_spec, None]  # remove log(1 - sigmoid(t)) = -softplus(t)
    edge = log_dist.reshape(-1)[b["e_item"]] + gauss
    dens = scatter_lse(edge, e_peak, peak_spec.shape[0]) + b["log_range"][peak_spec]
    return out["spec_ll"], t, out["explained"], dens, raw, gamma, hidden, hh, projected, frag


class Cov:
    """Streaming covariance for participation ratio / effective rank."""

    def __init__(self):
        self.n, self.s, self.ss = 0, None, None

    def add(self, x: torch.Tensor, cap: int = 20000):
        x = x.detach().double()
        if len(x) > cap:
            x = x[torch.randperm(len(x), device=x.device)[:cap]]
        if self.s is None:
            self.s = x.sum(0)
            self.ss = x.T @ x
        else:
            self.s += x.sum(0)
            self.ss += x.T @ x
        self.n += len(x)

    def summary(self) -> dict:
        mu = self.s / self.n
        cov = self.ss / self.n - torch.outer(mu, mu)
        ev = torch.linalg.eigvalsh(cov).clamp(min=0).flip(0).cpu().numpy()
        p = ev / ev.sum()
        return {"n": self.n, "dim": len(ev), "participation": float(ev.sum() ** 2 / (ev ** 2).sum()),
                "entropy_rank": float(np.exp(-(p * np.log(p + 1e-300)).sum())),
                "n90": int(np.searchsorted(np.cumsum(p), .9) + 1), "n99": int(np.searchsorted(np.cumsum(p), .99) + 1),
                "top_share": float(p[0]), "mean_norm": float(mu.norm()), "total_var": float(ev.sum())}


def mean_rows(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = (x.float() * mask[:, None]).sum(0) / mask.sum().clamp(min=1)
    return torch.where(mask[:, None], m.to(x.dtype)[None], x)


@torch.no_grad()
def layer_stats(model, b, S: dict, n_batch: int):
    """Residual-stream, attention and FFN statistics of the molecule encoder on atom tokens."""
    enc = model.mol
    rows, L, _ = b["pair_code"].shape
    x = embed_sum(b["tok_feat"], enc.atom_emb)
    x = torch.where((b["tok_kind"] == 1)[:, None], enc.global_tok.view(1, -1).to(x.dtype), x).view(rows, L, -1)
    bias = enc.attention_bias(b["pair_code"], torch.float32)  # (rows, H, L, L)
    atom = (b["tok_kind"] == 2).view(rows, L)
    spd = (b["pair_code"] // N_BOND_CODES)
    H = enc.heads
    for li, layer in enumerate(enc.layers):
        key = f"L{li}"
        st = S.setdefault(key, {"resid": [], "attn_out": [], "ffn_out": [], "cov": Cov(), "ffn_on": None, "ffn_sq": None,
                                "head": {k: torch.zeros(H, dtype=torch.float64, device=x.device) for k in
                                         ("n", "entropy", "self", "glob", "d1", "d2", "d3", "d4_6", "d7p", "bias_sd", "content_sd")}})
        hN = layer.ln1(x)
        B_, N, d = hN.shape
        q, k, v = layer.qkv(hN).view(B_, N, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        content = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // H)
        logits = content + bias
        p = torch.softmax(logits, -1)  # (rows, H, L, L)
        a = (p.to(v.dtype) @ v)
        ao = layer.out(a.transpose(1, 2).reshape(B_, N, d))
        x = x + ao
        pre = layer.ffn[0](layer.ln2(x))
        fo = layer.ffn[2](F.relu(pre).square())
        x = x + fo
        am = atom
        st["resid"].append(x[am].float().norm(dim=-1).mean().item())
        st["attn_out"].append(ao[am].float().norm(dim=-1).mean().item())
        st["ffn_out"].append(fo[am].float().norm(dim=-1).mean().item())
        st["cov"].add(x[am].float())
        on = (pre[am] > 0).double().sum(0)
        sq = F.relu(pre[am]).float().square().double().sum(0)
        st["ffn_on"] = on if st["ffn_on"] is None else st["ffn_on"] + on
        st["ffn_sq"] = sq if st["ffn_sq"] is None else st["ffn_sq"] + sq
        st["n_atoms"] = st.get("n_atoms", 0) + int(am.sum())
        # Attention by key category, for atom queries.
        qm = am[:, None, :, None].expand(-1, H, -1, L)  # (rows,H,L,L) query mask
        valid_key = torch.isfinite(bias)
        ent = -(p * torch.where(p > 0, p.log(), torch.zeros_like(p))).sum(-1)  # (rows,H,L)
        hd = st["head"]
        amq = am[:, None, :].expand(-1, H, -1)
        hd["n"] += amq.double().sum((0, 2))
        hd["entropy"] += (ent * amq).double().sum((0, 2))
        codes = {"self": spd == SPD_SELF, "glob": spd == SPD_GLOBAL_IN, "d1": spd == 1, "d2": spd == 2, "d3": spd == 3,
                 "d4_6": (spd >= 4) & (spd <= 6), "d7p": (spd >= 7) & (spd <= 17)}
        for name, m in codes.items():
            hd[name] += (p * m[:, None]).sum(-1).mul(amq).double().sum((0, 2))
        # Spread over keys of the content part vs the structural-bias part of the logits.
        vk = valid_key & qm
        cnt = vk.sum(-1).clamp(min=1)
        for name, part in (("content_sd", content), ("bias_sd", torch.where(valid_key, bias, 0.0))):
            mu = (part * vk).sum(-1) / cnt
            var = ((part - mu[..., None]).square() * vk).sum(-1) / cnt
            hd[name] += (var.sqrt() * amq).double().sum((0, 2))
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=10 ** 9)
    ap.add_argument("--stats", type=int, default=40)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    use_expandable_segments()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model, cfg = load_model(ROOT / "runs/forward/v2/best.pt", dev)
    model.eval()
    prep = json.loads(PREP.read_text())
    shape = BatchShape(**prep["shape"])
    batches = prep["batches"][args.start:args.stop]
    n_items = prep["n_items"]
    enc_c = torch.compile(lambda b: encode(model, b), dynamic=False)
    head_c = torch.compile(lambda *a: head(model, *a), dynamic=False)

    W, bo = model.item_out.weight.detach().float(), model.item_out.bias.detach().float()
    Wm = W.mean(0, keepdim=True).expand_as(W).contiguous()
    meas = (model.offset_ppm.detach(), model.log_sigma_ppm.detach(), model.log_sigma_abs.detach())
    LN2 = math.log(2.0)
    arms = (["base", "pool_uniform"] + [f"pool_uniform_h{p}" for p in range(4)]
            + [f"meanabl_{n}" for n in ("mean_in", "mean_out", "cut", "form", "cuts", "glob")]
            + ["item_bias_only", "item_common_only", "item_centered_only", "no_multiplicity",
               "lib_0", "lib_1", "lib_11", "ce_none", "sigma_x2", "sigma_half", "offset_zero"])
    ll = {a: torch.zeros(n_items, dtype=torch.float64, device=dev) for a in arms}
    exp_peaks = {"d": [], "w": [], "owner": [], "spec_local": [], "peak_j": [], "spec_idx": []}
    n_spec_seen = 0
    exp_spec = {"t": [], "owner": [], "explained": [], "spec_ll": [], "n_frag": [], "n_rows": [], "lib": [], "domain": [],
                "n_atoms": [], "t_lib0": [], "t_lib1": [], "t_lib11": []}
    spec_counter = np.zeros(n_items, np.int64)
    stats: dict = {}
    covs = {k: Cov() for k in ("glob", "frag", "projected", "hh", "hidden", "raw_logits", "cond", "atom_final")}
    agg = {"raw_abs_hist": torch.zeros(64, dtype=torch.float64, device=dev), "gamma_abs_hist": torch.zeros(50, dtype=torch.float64, device=dev),
           "block_contrib_rms": torch.zeros(7, dtype=torch.float64, device=dev), "block_contrib_centered_rms": torch.zeros(7, dtype=torch.float64, device=dev),
           "n_slots": 0, "logit_common_var": 0.0, "logit_centered_var": 0.0, "n_pairs": 0,
           "pool_entropy_norm": torch.zeros(4, dtype=torch.float64, device=dev), "pool_cut_mass": torch.zeros(4, dtype=torch.float64, device=dev),
           "pool_cut_uniform": 0.0, "pool_n": 0, "pool_maxshare": torch.zeros(4, dtype=torch.float64, device=dev),
           "pool_att_by": {}, "pool_uni_by": {}, "base_by_elem": {}, "cond_dist": {}, "film_dist": {}, "n_cond": 0}
    check = []
    t0 = time.time()
    for bi, rec in enumerate(batches):
        host = torch.from_numpy(np.load(ROOT / rec["buffer"]).copy())
        owner = torch.from_numpy(np.load(ROOT / rec["owner"])).to(dev)
        buf = host.to(dev, non_blocking=True)
        views = shape.views(buf)
        b = {k: v.long() if k in INDEX_FIELDS else v for k, v in views.items()}
        n_s = rec["n_spectra"]
        real_spec = torch.zeros(b["spec_mol"].shape[0], dtype=torch.bool, device=dev)
        real_spec[:n_s] = True
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            E = enc_c(b)
            real_slot = (E["n_in"][:, 0] > 0)
            cond0 = model.cond(b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])
            zero_corr = torch.zeros(b["row_spec"].shape[0], device=dev)

            def run(blocks=None, cuts_term=None, cond=None, w_out=W, b_out=bo, row_corr=zero_corr, m=meas):
                return head_c(b, blocks if blocks is not None else E["blocks"],
                              cuts_term if cuts_term is not None else E["cuts_term"], E["glob"],
                              cond if cond is not None else cond0, w_out, b_out, row_corr, *m)

            def acc(arm, out):
                ll[arm].index_add_(0, owner, out[0][:n_s].double())

            base = run()
            acc("base", base)
            if bi < 3:  # numerical identity with the model's own forward
                ref = model._forward_tensor(views)
                check.append(float((ref["spec_ll"][:n_s] - base[0][:n_s]).abs().max()))
            # pooling
            blk = list(E["blocks"])
            acc("pool_uniform", run(blocks=[blk[0], E["value_mean"]] + blk[2:]))
            d, P = model.cfg.d_model, model.cfg.attn_pool_heads
            for p in range(P):
                a2 = blk[1].clone()
                sl = slice(p * d // P, (p + 1) * d // P)
                a2[:, sl] = E["value_mean"][:, sl]
                acc(f"pool_uniform_h{p}", run(blocks=[blk[0], a2] + blk[2:]))
            for name, idx in (("mean_in", 0), ("mean_out", 2), ("cut", 3), ("form", 4), ("glob", 5)):
                nb = list(blk)
                nb[idx] = mean_rows(blk[idx], real_slot)
                acc(f"meanabl_{name}", run(blocks=nb))
            acc("meanabl_cuts", run(cuts_term=mean_rows(E["cuts_term"], real_slot)))
            acc("item_bias_only", run(w_out=torch.zeros_like(W)))
            acc("item_common_only", run(w_out=Wm))
            acc("item_centered_only", run(w_out=(W - Wm).contiguous()))
            cnt = torch.zeros(b["row_spec"].shape[0], device=dev).index_add_(0, b["pair_row"], torch.ones_like(b["pair_row"], dtype=torch.float32))
            acc("no_multiplicity", run(row_corr=-torch.log(cnt.clamp(min=1))))
            conds = {}
            for lib in (0, 1, 11):
                lid = torch.where(real_spec, torch.full_like(b["lib_id"], lib), b["lib_id"])
                conds[lib] = model.cond(b["adduct_id"], lid, b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])
                o = run(cond=conds[lib])
                acc(f"lib_{lib}", o)
                exp_spec[f"t_lib{lib}"].append(o[1][:n_s].float().cpu().numpy())
            ce_nan = torch.where(real_spec[:, None], torch.full_like(b["ce"], float("nan")), b["ce"])
            acc("ce_none", run(cond=model.cond(b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], ce_nan, b["precursor_mz"])))
            acc("sigma_x2", run(m=(meas[0], meas[1] + LN2, meas[2] + LN2)))
            acc("sigma_half", run(m=(meas[0], meas[1] - LN2, meas[2] - LN2)))
            acc("offset_zero", run(m=(torch.zeros_like(meas[0]), meas[1], meas[2])))

        # Exports (base arm).
        spec_ll, t, expl, dens = base[0], base[1], base[2], base[3]
        own_np = owner.cpu().numpy()
        spec_local = np.empty(n_s, np.int64)
        for s in range(n_s):  # order of a candidate's spectra = order of its query's spectra
            spec_local[s] = spec_counter[own_np[s]]
            spec_counter[own_np[s]] += 1
        ps = b["peak_spec"]
        real_peak = ps < n_s
        n_p = int(real_peak.sum())
        ps_np = ps[:n_p].cpu().numpy()
        first = np.searchsorted(ps_np, np.arange(n_s))
        if not args.no_export:
            exp_peaks["d"].append(dens[:n_p].float().cpu().numpy())
            exp_peaks["w"].append(b["peak_w"][:n_p].float().cpu().numpy())
            exp_peaks["owner"].append(own_np[ps_np].astype(np.int32))
            exp_peaks["spec_local"].append(spec_local[ps_np].astype(np.int16))
            exp_peaks["peak_j"].append((np.arange(n_p) - first[ps_np]).astype(np.int16))
            exp_peaks["spec_idx"].append((ps_np + n_spec_seen).astype(np.int32))
        n_spec_seen += n_s
        exp_spec["t"].append(t[:n_s].float().cpu().numpy())
        exp_spec["owner"].append(own_np.astype(np.int32))
        exp_spec["explained"].append(expl[:n_s].float().cpu().numpy())
        exp_spec["spec_ll"].append(spec_ll[:n_s].double().cpu().numpy())
        fm_np = b["frag_mol"][real_slot].cpu().numpy()
        nfrag = np.bincount(fm_np, minlength=b["spec_mol"].shape[0])
        sm = b["spec_mol"][:n_s].cpu().numpy()
        exp_spec["n_frag"].append(nfrag[sm].astype(np.int32))
        rs = b["row_spec"].cpu().numpy()
        exp_spec["n_rows"].append(np.bincount(rs, minlength=b["spec_mol"].shape[0])[:n_s].astype(np.int32))
        exp_spec["lib"].append(b["lib_id"][:n_s].cpu().numpy().astype(np.int8))
        exp_spec["domain"].append(b["domain_id"][:n_s].cpu().numpy().astype(np.int8))
        exp_spec["n_atoms"].append(b["mol_atoms"][b["spec_mol"][:n_s]].cpu().numpy().astype(np.int16))

        if args.stats and bi % max(1, len(batches) // args.stats) == 0 and bi // max(1, len(batches) // args.stats) < args.stats:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                xL = layer_stats(model, b, stats, bi)
                spec_ll2, t2, _, _, raw, gamma, hidden, hh, projected, frag = head(model, b, E["blocks"], E["cuts_term"], E["glob"], cond0, W, bo, zero_corr, *meas)
                pair_real = b["pair_row"] < (b["row_spec"].shape[0] - 1)
                atom = b["tok_kind"] == 2
                covs["atom_final"].add(E["atom_h"][atom].float())
                mol_real = torch.zeros(E["glob"].shape[0], dtype=torch.bool, device=dev)
                mol_real[b["spec_mol"][:n_s]] = True
                covs["glob"].add(E["glob"][mol_real].float())
                covs["frag"].add(frag[real_slot].float())
                covs["projected"].add(projected[real_slot].float())
                covs["hh"].add(hh[pair_real].float())
                covs["hidden"].add(hidden[pair_real].float())
                covs["raw_logits"].add(raw[pair_real].float())
                covs["cond"].add(cond0[:n_s].float())
                rp = raw[pair_real]
                agg["raw_abs_hist"] += torch.histc(rp.abs().float(), 64, 0, 32).double()
                g = torch.tanh(gamma[:n_s].float()).abs()
                agg["gamma_abs_hist"] += torch.histc(g, 50, 0, 1).double()
                cm = rp.mean(1, keepdim=True)
                agg["logit_common_var"] += float(cm.var() * len(cm))
                agg["logit_centered_var"] += float((rp - cm).var(1).sum())
                agg["n_pairs"] += int(len(rp))
                # frag_mlp block contributions on real slots
                Wb = model.frag_mlp[0].weight.split(d, 1)
                order = [0, 1, 2, 3, 4, 6]
                for i, bl in enumerate(E["blocks"]):
                    c = F.linear(bl[real_slot].float(), Wb[order[i]].float())
                    agg["block_contrib_rms"][i] += c.square().sum(1).sum().double()
                    agg["block_contrib_centered_rms"][i] += (c - c.mean(0)).square().sum(1).sum().double()
                c = E["cuts_term"][real_slot].float()
                agg["block_contrib_rms"][6] += c.square().sum(1).sum().double()
                agg["block_contrib_centered_rms"][6] += (c - c.mean(0)).square().sum(1).sum().double()
                agg["n_slots"] += int(real_slot.sum())
                # condition swaps: distance of cond / FiLM from the original
                for lib, cv in conds.items():
                    dd = (cv[:n_s].float() - cond0[:n_s].float()).norm(dim=1)
                    agg["cond_dist"].setdefault(lib, []).append(dd.cpu().numpy())
                    g0, b0 = model.film(cond0[:n_s]).float().chunk(2, -1)
                    g1, b1 = model.film(cv[:n_s]).float().chunk(2, -1)
                    agg["film_dist"].setdefault(lib, []).append(((torch.tanh(g1) - torch.tanh(g0)).norm(dim=1) / torch.tanh(g0).norm(dim=1).clamp(min=1e-6)).cpu().numpy())
                perm = torch.randperm(n_s, device=dev)
                agg["cond_dist"].setdefault("random_pair", []).append((cond0[:n_s].float() - cond0[:n_s][perm].float()).norm(dim=1).cpu().numpy())
                # pooling heads: entropy, mass on cut endpoints, enrichment by atom category
                member = E["member"].float()  # (C,K,L)
                C_, K_, L_ = member.shape
                den = E["den"].view(C_, K_, -1)
                w_tok = E["w"].float()  # (T,P)
                rows_ = b["pair_code"].shape[0]
                to_chunk = (b["chunk_row"][:, None] == torch.arange(rows_, device=dev)).float()
                wc = (to_chunk @ w_tok.view(rows_, -1)).view(C_, L_, -1)  # chunk-row token weights
                basec = (to_chunk @ E["base"].float().view(rows_, -1)).view(C_, L_, -1)
                nin = member.sum(-1)  # (C,K)
                ok = nin > 1
                share_num = torch.bmm(member, wc * basec)  # sum_a w_a base_a
                ent = torch.log(den.clamp_min(1e-30)) - share_num / den.clamp_min(1e-30)
                agg["pool_entropy_norm"] += (ent / torch.log(nin.clamp(min=2))[..., None] * ok[..., None]).sum((0, 1)).double()
                agg["pool_n"] += int(ok.sum())
                # max share
                mx = (member[..., None] * wc[:, None]).amax(2)  # (C,K,P)
                agg["pool_maxshare"] += ((mx / den.clamp_min(1e-30)) * ok[..., None]).sum((0, 1)).double()
                # cut endpoint mass
                a_in = E["a_in"]  # (SL,3) token idx
                vc = E["valid_cut"]
                wa = w_tok[a_in] * vc[..., None]  # (SL,3,P)
                dn = E["den"].float()
                okf = ok.view(-1)
                agg["pool_cut_mass"] += ((wa.sum(1) / dn.clamp_min(1e-30)) * okf[:, None]).sum(0).double()
                agg["pool_cut_uniform"] += float(((vc.sum(1).float() / E["n_in"][:, 0].clamp(min=1)) * okf).sum())
                # enrichment: per token, sum over fragments of share vs uniform share
                inv_den = (1 / den.clamp_min(1e-30)) * ok[..., None]
                att_tok = torch.bmm(member.transpose(1, 2), inv_den) * wc  # (C,L,P)
                uni_tok = torch.bmm(member.transpose(1, 2), (ok / nin.clamp(min=1))[..., None])  # (C,L,1)
                # back to tokens: chunks of the same row add
                att_row = (to_chunk.T @ att_tok.reshape(C_, -1)).view(rows_ * L_, -1)
                uni_row = (to_chunk.T @ uni_tok.reshape(C_, -1)).view(rows_ * L_)
                feat = b["tok_feat"]
                cats = {"elem": feat[:, 0], "arom": feat[:, 4], "nH": feat[:, 2], "degree": feat[:, 1], "hyb": feat[:, 7],
                        "rings": feat[:, 5]}
                for cname, cv in cats.items():
                    for val in torch.unique(cv[atom]).tolist():
                        msk = atom & (cv == val)
                        agg["pool_att_by"].setdefault(cname, {}).setdefault(val, np.zeros(4))
                        agg["pool_uni_by"].setdefault(cname, {}).setdefault(val, 0.0)
                        agg["pool_att_by"][cname][val] += att_row[msk].sum(0).double().cpu().numpy()
                        agg["pool_uni_by"][cname][val] += float(uni_row[msk].sum())
                for val in torch.unique(feat[atom, 0]).tolist():
                    msk = atom & (feat[:, 0] == val)
                    agg["base_by_elem"].setdefault(val, []).append(E["base"][msk].float().mean(0).cpu().numpy())
        if bi % 100 == 0:
            print(f"batch {bi}/{len(batches)} {time.time() - t0:.0f}s check={check}", flush=True)

    part = OUT / f"part{args.part}"
    part.mkdir(parents=True, exist_ok=True)
    np.savez(part / "arm_ll.npz", **{a: v.cpu().numpy() for a, v in ll.items()})
    if not args.no_export:
        np.savez(part / "peaks.npz", **{k: np.concatenate(v) for k, v in exp_peaks.items() if v})
    np.savez(part / "spectra.npz", **{k: np.concatenate(v) for k, v in exp_spec.items() if v})
    summ = {"check_max_abs_spec_ll_diff_vs_model_forward": check, "seconds": time.time() - t0,
            "batches": [args.start, args.start + len(batches)], "stats_stride": max(1, len(batches) // max(args.stats, 1))}
    if stats:
        lay = {}
        for k, st in stats.items():
            hd = {n: (v / st["head"]["n"]).cpu().numpy().tolist() for n, v in st["head"].items() if n != "n"}
            on = (st["ffn_on"] / st["n_atoms"]).cpu().numpy()
            lay[k] = {"resid_norm": float(np.mean(st["resid"])), "attn_out_norm": float(np.mean(st["attn_out"])),
                      "ffn_out_norm": float(np.mean(st["ffn_out"])), "rank": st["cov"].summary(), "head": hd,
                      "ffn_dead_frac(<1e-4)": float((on < 1e-4).mean()), "ffn_rare_frac(<1e-2)": float((on < 1e-2).mean()),
                      "ffn_always_frac(>0.99)": float((on > .99).mean()), "ffn_on_quantiles": np.quantile(on, [0, .1, .5, .9, 1]).tolist()}
        summ["layers"] = lay
        summ["covs"] = {k: c.summary() for k, c in covs.items() if c.n}
        n = agg["n_slots"]
        summ["frag_mlp_block_rms"] = dict(zip(list(BLOCKS) + ["cuts"], (agg["block_contrib_rms"] / n).sqrt().cpu().numpy().tolist(), strict=True))
        summ["frag_mlp_block_centered_rms"] = dict(zip(list(BLOCKS) + ["cuts"], (agg["block_contrib_centered_rms"] / n).sqrt().cpu().numpy().tolist(), strict=True))
        summ["raw_logit_abs_hist_0_32"] = agg["raw_abs_hist"].cpu().numpy().tolist()
        summ["film_tanh_gamma_abs_hist"] = agg["gamma_abs_hist"].cpu().numpy().tolist()
        summ["logit_var_common_vs_centered"] = [agg["logit_common_var"] / agg["n_pairs"], agg["logit_centered_var"] / agg["n_pairs"]]
        pn = agg["pool_n"]
        summ["pool"] = {"entropy_over_log_n": (agg["pool_entropy_norm"] / pn).cpu().numpy().tolist(),
                        "max_share": (agg["pool_maxshare"] / pn).cpu().numpy().tolist(),
                        "cut_endpoint_mass": (agg["pool_cut_mass"] / pn).cpu().numpy().tolist(),
                        "cut_endpoint_uniform_share": agg["pool_cut_uniform"] / pn, "n_fragments": pn,
                        "enrichment": {c: {int(v): (agg["pool_att_by"][c][v] / max(agg["pool_uni_by"][c][v], 1e-9)).tolist()
                                           for v in agg["pool_att_by"][c]} for c in agg["pool_att_by"]},
                        "uniform_mass": {c: {int(v): agg["pool_uni_by"][c][v] for v in agg["pool_uni_by"][c]} for c in agg["pool_uni_by"]},
                        "base_by_elem": {int(k): np.mean(v, 0).tolist() for k, v in agg["base_by_elem"].items()}}
        summ["cond_swap"] = {str(k): {"median_cond_dist": float(np.median(np.concatenate(v)))} for k, v in agg["cond_dist"].items()}
        for k, v in agg["film_dist"].items():
            summ["cond_swap"][str(k)]["median_rel_tanh_gamma_change"] = float(np.median(np.concatenate(v)))
    (part / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({"check": check, "seconds": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
