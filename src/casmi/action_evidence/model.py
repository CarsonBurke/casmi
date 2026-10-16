"""Frozen-chemistry, relational fragment evidence BEFORE formula aggregation.

The signed local outputs are discriminative attribution, not causal edit rewards,
ion-path posteriors, or calibrated probabilities of a missing fragment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EvidenceConfig:
    frozen_dim: int = 256
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    relations: bool = True
    structure_only: bool = False
    peak_messages: bool = True
    residual: bool = False


class RelationalBlock(nn.Module):
    def __init__(self, cfg: EvidenceConfig):
        super().__init__()
        self.heads = cfg.heads
        self.norm = nn.RMSNorm(cfg.hidden)
        self.qkv = nn.Linear(cfg.hidden, 3 * cfg.hidden)
        self.relation_bias = nn.Linear(3, cfg.heads, bias=False)
        self.output = nn.Linear(cfg.hidden, cfg.hidden)
        self.ffn = nn.Sequential(nn.RMSNorm(cfg.hidden), nn.Linear(cfg.hidden, 4 * cfg.hidden),
                                 nn.GELU(), nn.Linear(4 * cfg.hidden, cfg.hidden))
        self.relations = cfg.relations

    def forward(self, x, relations, valid):
        b, f, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, f, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relation_bias(relations).permute(0, 3, 1, 2)
        if not self.relations:
            # Capacity control retains projections and dense attention, removing only
            # the actual atom-correspondence relationship values.
            bias = bias * 0
        bias = bias.masked_fill(~valid[:, None, None, :], -torch.inf)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, f, d)
        x = x + self.output(h)
        return x + self.ffn(x)


class ActionEvidence(nn.Module):
    def __init__(self, cfg: EvidenceConfig):
        super().__init__()
        if cfg.hidden % cfg.heads:
            raise ValueError("hidden dimension must divide heads")
        self.cfg = cfg
        self.chemistry = nn.Sequential(nn.Linear(cfg.frozen_dim, cfg.hidden), nn.RMSNorm(cfg.hidden))
        self.observation = nn.Sequential(nn.Linear(8, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.hidden))
        self.interaction = nn.Linear(3 * cfg.hidden, cfg.hidden)
        # Both treatment and the capacity control see the same relation summaries.
        # Only treatment receives the actual pairwise atom correspondence.
        self.relation_summary = nn.Linear(3, cfg.hidden)
        self.peak_encoder = nn.Sequential(nn.Linear(20, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.hidden))
        self.peak_to_fragment_q = nn.Linear(cfg.hidden, cfg.hidden)
        self.peak_to_fragment_kv = nn.Linear(cfg.hidden, 2 * cfg.hidden)
        self.fragment_to_peak_q = nn.Linear(cfg.hidden, cfg.hidden)
        self.fragment_to_peak_kv = nn.Linear(cfg.hidden, 2 * cfg.hidden)
        self.ion_bias = nn.Embedding(43, cfg.heads)
        self.error_scale = nn.Parameter(torch.ones(cfg.heads))
        self.bipartite_output = nn.Linear(cfg.hidden, cfg.hidden)
        self.blocks = nn.ModuleList([RelationalBlock(cfg) for _ in range(cfg.layers)])
        self.local = nn.Sequential(nn.RMSNorm(cfg.hidden), nn.Linear(cfg.hidden, 1))
        if cfg.residual:
            nn.init.zeros_(self.local[-1].weight)
            nn.init.zeros_(self.local[-1].bias)

    def forward(self, frozen, evidence, relation, valid, peaks, peak_valid, ion, mass_error):
        chemistry = self.chemistry(frozen)
        if self.cfg.structure_only:
            evidence = torch.zeros_like(evidence)
        observation = self.observation(evidence)
        x = self.interaction(torch.cat([chemistry, observation, chemistry * observation], -1))
        summary = (relation * valid[:, None, :, None]).sum(2) / valid.sum(1)[:, None, None].clamp_min(1)
        x = x + self.relation_summary(summary)
        if self.cfg.structure_only:
            peaks = torch.zeros_like(peaks)
            ion = torch.zeros_like(ion)
            mass_error = torch.zeros_like(mass_error)
        if self.cfg.peak_messages:
            x = self.peak_context(x, valid, peaks, peak_valid, ion, mass_error)
        for block in self.blocks:
            x = block(x, relation, valid)
        local = self.local(x).squeeze(-1).float().masked_fill(~valid, 0)
        score = local.sum(-1) / valid.sum(-1).clamp_min(1)
        return {"score": score, "local": local}

    def peak_context(self, x, valid, peaks, peak_valid, ion, mass_error):
        # Preserve shared exact peak identities: a peak gathers competing fragment
        # explanations, then returns that competition context to the fragments.
        # Edges are sparse on disk; only this bounded F×256 matrix is ephemeral.
        frequencies = 2 ** torch.arange(8, device=x.device, dtype=torch.float32)
        phase = peaks[..., :1].float() * frequencies * (2 * torch.pi)
        peak = self.peak_encoder(torch.cat([peaks, phase.sin(), phase.cos()], -1))
        b, f, d = x.shape
        p, h = peak.shape[1], self.cfg.heads
        pq = self.fragment_to_peak_q(peak).view(b, p, h, d // h).transpose(1, 2)
        fk, fv = self.fragment_to_peak_kv(x).view(b, f, 2, h, d // h).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.ion_bias(ion.long()).permute(0, 3, 1, 2)
        bias = bias - mass_error[:, None].square() * F.softplus(self.error_scale)[None, :, None, None]
        edge_valid = (ion > 0) & valid[:, :, None] & peak_valid[:, None, :]
        bias = bias.masked_fill(~edge_valid[:, None], -torch.inf)
        explained_peak = F.scaled_dot_product_attention(pq, fk, fv, attn_mask=bias.transpose(-1, -2))
        explained_peak = explained_peak.transpose(1, 2).reshape(b, p, d)
        peak = peak + explained_peak
        fq = self.peak_to_fragment_q(x).view(b, f, h, d // h).transpose(1, 2)
        pk, pv = self.peak_to_fragment_kv(peak).view(b, p, 2, h, d // h).permute(2, 0, 3, 1, 4).unbind(0)
        fragment_context = F.scaled_dot_product_attention(fq, pk, pv, attn_mask=bias)
        return x + self.bipartite_output(fragment_context.transpose(1, 2).reshape(b, f, d))
