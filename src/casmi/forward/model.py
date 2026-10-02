"""Fragment-grounded forward model: log P(spectrum | molecule, conditions)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.forward.data import ITEMS, MAX_SPD
from casmi.spectra import LIBS, MAX_CE_VALUES

ATOM_VOCAB = (len(ELEMENTS), 7, 5, 5, 2, 4, 10, 5, 7)


@dataclass
class ForwardConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    n_adducts: int = 64
    attn_pool_heads: int = 4
    d_pair: int = 128
    # Transformer recipe (modded-nanogpt): RMS-normalised queries and keys, zero-initialised residual
    # output projections (each block starts as the identity), and ReLU^2 MLPs.
    qk_norm: bool = False
    zero_init: bool = False
    relu2: bool = False


NOISE_GATE_BOUND = 6.0  # noise share within sigmoid(+-6) = 0.25 % .. 99.75 %


def scatter_lse(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """log-sum-exp of `src` rows grouped by `index` (dim 0); empty groups give -inf."""
    shape = (size, *src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    m = torch.full(shape, -torch.inf, device=src.device, dtype=src.dtype)
    m = m.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    s = torch.zeros(shape, device=src.device, dtype=src.dtype).index_add_(0, index, torch.exp(src - m_safe[index]))
    return torch.log(s) + m_safe


class ReLU2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class GraphormerLayer(nn.Module):
    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.qk_norm = cfg.qk_norm
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_mult * d), ReLU2() if cfg.relu2 else nn.GELU(), nn.Linear(cfg.ffn_mult * d, d))
        if cfg.zero_init:
            for lin in (self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, d))
        return x + self.ffn(self.ln2(x))


class MoleculeEncoder(nn.Module):
    """Dense graph transformer over heavy atoms with shortest-path and bond-type attention biases,
    plus a virtual global token."""

    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.atom_emb = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.spd_bias = nn.Embedding(MAX_SPD + 2, h)  # 0..MAX_SPD, unreachable
        self.bond_bias = nn.Embedding(5, h)
        self.virtual_bias = nn.Parameter(torch.zeros(2, h))
        self.global_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList(GraphormerLayer(cfg) for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(d)
        self.heads = h

    def forward(self, atom_feat: torch.Tensor, atom_mask: torch.Tensor, bond_type: torch.Tensor, spd: torch.Tensor):
        B, N, _ = atom_feat.shape
        x = sum(emb(atom_feat[..., i]) for i, emb in enumerate(self.atom_emb))
        bias = self.spd_bias(spd) + self.bond_bias(bond_type)  # (B,N,N,H)
        full = torch.zeros(B, N + 1, N + 1, self.heads, device=x.device, dtype=bias.dtype)
        full[:, 1:, 1:] = bias
        full[:, 0, 1:] = self.virtual_bias[0]
        full[:, 1:, 0] = self.virtual_bias[1]
        key_ok = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), atom_mask], 1)
        full = full.masked_fill(~key_ok[:, None, :, None], -torch.inf).permute(0, 3, 1, 2).contiguous()
        x = torch.cat([self.global_tok.expand(B, 1, -1), x], 1)
        full = full.to(x.dtype)
        for layer in self.layers:
            x = layer(x, full)
        x = self.ln(x)
        return x[:, 1:], x[:, 0]


class ConditionEncoder(nn.Module):
    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d = cfg.d_model
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.lib = nn.Embedding(len(LIBS), d)
        self.domain = nn.Embedding(len(DOMAINS), d)
        self.mode = nn.Embedding(2, d)
        self.ce = nn.Sequential(nn.Linear(6 + 16, d), nn.GELU(), nn.Linear(d, d))
        # Normalised output: the condition scales FiLM and the noise gate, so its magnitude must not drift.
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, adduct_id, lib_id, domain_id, mode, ce, precursor_mz):
        known = torch.isfinite(ce)
        n = known.sum(1, keepdim=True).clamp(min=1)
        vals = torch.where(known, ce, torch.zeros_like(ce))
        has = (known.sum(1, keepdim=True) > 0).float()
        mean = vals.sum(1, keepdim=True) / n
        lo = torch.where(known, ce, torch.full_like(ce, 1e4)).amin(1, keepdim=True) * has
        hi = torch.where(known, ce, torch.full_like(ce, -1e4)).amax(1, keepdim=True) * has
        freqs = torch.exp(torch.linspace(0, math.log(100.0), 8, device=ce.device))
        ang = mean / 100.0 * freqs * math.pi
        feats = torch.cat([has, mean / 100, lo / 100, hi / 100, n.float() / MAX_CE_VALUES, precursor_mz[:, None] / 1000,
                           torch.sin(ang) * has, torch.cos(ang) * has], 1)
        adduct = torch.where(adduct_id >= 0, adduct_id, torch.full_like(adduct_id, self.adduct.num_embeddings - 1))
        h = self.adduct(adduct) + self.lib(lib_id) + self.domain(domain_id) + self.mode(mode) + self.ce(feats)
        return self.out(h)


class ForwardModel(nn.Module):
    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.mol = MoleculeEncoder(cfg)
        self.cond = ConditionEncoder(cfg)
        self.pool_q = nn.Linear(d, cfg.attn_pool_heads)
        self.pool_v = nn.Linear(d, d)
        self.bond_feat_emb = nn.ModuleList(nn.Embedding(v, d) for v in (5, 2, 2))
        self.cut_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.formula_lin = nn.Linear(len(ELEMENTS) * 2, d)
        self.cuts_emb = nn.Embedding(4, d)
        self.frag_mlp = nn.Sequential(nn.Linear(7 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        # Per (spectrum, fragment) pairs dominate the cost, so the condition-dependent head is narrow:
        # fragment features are projected once, modulated per spectrum (FiLM) and decoded to item logits.
        dp = cfg.d_pair
        self.frag_proj = nn.Linear(d, dp)
        self.film = nn.Linear(d, 2 * dp)  # bounded scale 1 + tanh(gamma); zero-init = identity modulation
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden = nn.Sequential(nn.GELU(), nn.Linear(dp, dp), nn.LayerNorm(dp), nn.GELU())
        # Final projection in float32: bf16 logits are quantised at ~0.05 nats, comparable to the
        # likelihood gaps between close isomers.
        self.item_out = nn.Linear(dp, ITEMS)
        self.noise_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        # Measurement model: per (domain, mode) calibration offset and per-domain accuracy.
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))

    def fragment_states(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        atom_mask = batch["atom_mask"]
        atom_h, glob = self.mol(batch["atom_feat"], atom_mask, batch["bond_type"], batch["spd"])
        # Padded atom states are not zero (padded queries still attend); zero them so nothing a fragment
        # sees depends on what else is in the batch.
        atom_h = atom_h * atom_mask[..., None].to(atom_h.dtype)
        B, N, d = atom_h.shape
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        bits = torch.arange(N, device=lo.device)
        word = torch.where(bits[None] < 64, lo[:, None], hi[:, None])
        shift = torch.where(bits < 64, bits, bits - 64)
        member = ((word >> shift[None]) & 1).bool()  # (F, N)
        fm, fp = batch["frag_mol"], batch["frag_pos"]
        Fmax = batch["frag_max"]
        # Pooling in float32: complements of large fragments cancel badly in bf16.
        with torch.autocast(atom_h.device.type, enabled=False):
            h32 = atom_h.float()
            dense = torch.zeros(B, Fmax, N, device=lo.device, dtype=torch.float32)
            dense[fm, fp] = member.float()
            outside = atom_mask.float()[:, None, :] - dense
            mean_in = torch.bmm(dense, h32) / dense.sum(-1, keepdim=True).clamp(min=1)
            mean_out = torch.bmm(outside, h32) / outside.sum(-1, keepdim=True).clamp(min=1)
            # Multi-head attention pooling over the fragment's atoms. Scores are bounded (|s| <= 10) so
            # that weights relative to the molecule-wide max never underflow for any fragment.
            scores = 10 * torch.tanh(self.pool_q(h32) / 10)  # (B,N,P)
            scores = scores.masked_fill(~atom_mask[..., None], -torch.inf)
            P = scores.shape[-1]
            w = torch.exp(scores - scores.amax(1, keepdim=True))  # (B,N,P), 0 on padding
            v = self.pool_v(h32).view(B, N, P, d // P)
            num = torch.bmm(dense, (w[..., None] * v).reshape(B, N, d)).view(B, Fmax, P, d // P)
            den = torch.bmm(dense, w)[..., None].clamp_min(torch.finfo(torch.float32).tiny)
            attn_in = (num / den).reshape(B, Fmax, d)
        mean_in, mean_out, attn_in = (x[fm, fp].to(atom_h.dtype) for x in (mean_in, mean_out, attn_in))
        # Cleaved bonds: endpoint inside the fragment, endpoint outside, bond type.
        cb = batch["frag_cut_bonds"]
        valid = cb >= 0
        cbs = cb.clamp(min=0)
        bonds = batch["bonds"]  # (nb, 3): mol, u, v
        if bonds.shape[0] == 0:  # single-atom molecules only: no cleavable bonds anywhere
            bonds = torch.zeros(1, 3, dtype=bonds.dtype, device=bonds.device)
            valid = torch.zeros_like(valid)
        bm, bu, bv = bonds[cbs, 0], bonds[cbs, 1], bonds[cbs, 2]
        u_in = member.gather(1, bu.clamp(max=N - 1))
        a_in = torch.where(u_in, bu, bv)
        a_out = torch.where(u_in, bv, bu)
        bond_feat = batch["bond_feat"]
        if bond_feat.shape[0] == 0:
            bond_feat = torch.zeros(1, 3, dtype=bond_feat.dtype, device=bond_feat.device)
        bf = bond_feat[cbs]
        bemb = sum(emb(bf[..., i]) for i, emb in enumerate(self.bond_feat_emb))
        cut = self.cut_mlp(torch.cat([atom_h[bm, a_in], atom_h[bm, a_out], bemb], -1))
        cut = (cut * valid[..., None]).sum(1)
        fv = batch["formula_vec"][batch["frag_formula"]]
        form = self.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], -1).to(atom_h.dtype))
        frag = self.frag_mlp(torch.cat([mean_in, attn_in, mean_out, cut, form, self.cuts_emb(batch["frag_cuts"]), glob[fm]], -1))
        return frag, glob

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        frag, glob = self.fragment_states(batch)
        cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"], batch["precursor_mz"])
        S = cond.shape[0]
        row_spec = batch["row_spec"]
        pair_spec = row_spec[batch["pair_row"]]
        gamma, beta = self.film(cond).chunk(2, -1)
        h = self.frag_proj(frag)[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = self.item_hidden(h)
        with torch.autocast(h.device.type, enabled=False):
            logits = self.item_out(hidden.float())  # (P, ITEMS), float32 logits
        R = row_spec.shape[0]
        row_logits = scatter_lse(logits, batch["pair_row"], R)  # (R, ITEMS)
        row_logits = row_logits.masked_fill(~batch["item_valid"], -torch.inf)
        # Two-component mixture per spectrum: a noise share sigmoid(t) and the item distribution (a softmax
        # over the spectrum's items). The gate logit is bounded, so neither component's share can underflow
        # and starve the other of gradient, and item logits are shift-invariant.
        raw = self.noise_head(torch.cat([glob[batch["spec_mol"]], cond], -1)).float().squeeze(-1)
        t = NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)
        spec_lse = scatter_lse(torch.logsumexp(row_logits, -1), row_spec, S)
        spec_lse = torch.where(torch.isfinite(spec_lse), spec_lse, torch.zeros_like(spec_lse))  # spectra without items
        log_item = row_logits - spec_lse[row_spec, None] + F.logsigmoid(-t)[row_spec, None]  # (R, ITEMS)
        log_noise = F.logsigmoid(t)  # (S,)

        # Peak likelihoods under the measurement model.
        peak_spec = batch["peak_spec"]
        Q = peak_spec.shape[0]
        e_peak = batch["e_peak"]
        e_spec = peak_spec[e_peak]
        dom = batch["domain_id"][e_spec]
        mode = batch["mode"][e_spec]
        mz = batch["e_mz"]
        d = batch["e_dmz"] - self.offset_ppm[dom, mode] * mz * 1e-6
        var = (torch.exp(self.log_sigma_ppm[dom]) * mz * 1e-6) ** 2 + torch.exp(self.log_sigma_abs) ** 2
        log_gauss = -0.5 * d * d / var - 0.5 * torch.log(2 * math.pi * var)
        e_lp = log_item.view(-1)[batch["e_item"]] + log_gauss
        peak_items = scatter_lse(e_lp, e_peak, Q)
        peak_noise = log_noise[peak_spec] - batch["log_range"][peak_spec]
        peak_ll = torch.logaddexp(peak_items, peak_noise)
        w = batch["peak_w"]
        spec_ll = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * peak_ll)
        explained = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * torch.sigmoid(peak_items - peak_noise))
        return {"spec_ll": spec_ll, "explained": explained, "log_noise": log_noise, "log_item": log_item,
                "noise_gate": t.detach(), "logit_absmax": logits.detach().abs().amax()}
