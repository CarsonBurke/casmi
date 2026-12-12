from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.omni.contracts import QueryOut, Units


class Inverse(nn.Module):
    def __init__(self, d_query: int, d_mol: int, d: int, heads: int, grad: bool = False):
        super().__init__()
        if d % heads:
            raise ValueError(f"inverse width {d} must divide into {heads} heads")
        self.d, self.heads, self.grad = d, heads, grad
        self.attn = nn.Linear(d_query, heads)
        self.value = nn.Linear(d_query, d)
        self.query = nn.Sequential(nn.Linear(d_query + d, d), nn.GELU(), nn.Linear(d, d))
        self.mol = nn.Sequential(nn.Linear(d_mol, d), nn.GELU(), nn.Linear(d, d))
        self.hidden = nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.output_layers: tuple[nn.Linear, ...] = (self.attn, self.out)

    def embed_queries(self, q: QueryOut) -> torch.Tensor:
        if q.query_h is None or q.peak_h is None:
            raise ValueError("J reads Q's per-query and per-peak states: Q must export them")
        nq = q.query_h.shape[0]
        H, d = self.heads, self.d
        h = q.peak_h.float()
        pq = torch.where(q.peak_valid, q.peak_query, nq)
        a = self.attn(h)
        top = torch.full((nq + 1, H), -torch.inf, device=h.device).scatter_reduce(
            0, pq[:, None].expand(-1, H), a.detach(), "amax")
        top = torch.where(torch.isfinite(top), top, 0.0)
        wa = torch.where(q.peak_valid[:, None], torch.exp(a - top[pq]), 0.0)
        val = self.value(h).view(-1, H, d // H)
        num = torch.zeros(nq + 1, H, d // H, device=h.device).index_add(0, pq, wa[..., None] * val)[:nq]
        den = torch.zeros(nq + 1, H, device=h.device).index_add(0, pq, wa)[:nq]
        pool = (num / den.clamp(min=1e-30)[..., None]).view(nq, d)
        return self.query(torch.cat([q.query_h.float(), pool], -1))

    def forward(self, glob: torch.Tensor, q: QueryOut, u: Units) -> torch.Tensor:
        if u.query is None:
            raise ValueError("J pairs a member's query with a column's molecule: the shape needs queries")
        with torch.autocast(glob.device.type, enabled=False):
            uq = self.embed_queries(q)
            m = self.mol(glob.float() if self.grad else glob.detach().float())
            x = uq[u.query][:, :, None, :] * m[u.mol][:, None, :, :]
            j = self.out(F.gelu(self.hidden(x)))[..., 0]
        return torch.where(u.live, j, 0.0).reshape(-1)
