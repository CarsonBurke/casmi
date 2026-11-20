"""J, the inverse channel: a per-cell logit j(i, c) from the whole query (Q's states of every peak of every spectrum)
against the whole candidate (S's molecule state), trained by the same matching objective as the rest of the score.

Why it exists. The emission scores a candidate through the fragments it can make (<= 3 cuts) and R reads the same
(row, peak) edges, so both see a spectrum only through the candidate's own fragment hypotheses: a peak no hypothesis
reaches, a pattern over many peaks, an intensity ordering that says "this scaffold" without an exact cut, reaches
neither. An inverse model reads the spectrum first and asks which structure it describes. On W1's same-formula rows
the two kinds are strongly complementary (omni-full2 .441 alone, the aligned writer .542 alone, their z-sum .637;
on bench v3 e180/C2 omni .741, c2 q .732, omni + 2 q .817; `data/tmp/omni2_20261120/`). Fusing a separately trained
inverse model is not available honestly: c2 and the writer trained on every group-unit member, so their scores on
omni's training units are in-sample (c2 pmi AUC .989 there against .827 held out), and any weight learned there
over-trusts them. So the channel is trained here, from omni's own units, inside the objective (donor centring and
the gauge pin act on it exactly as on R: it is added to R's per-cell term, `OmniModel.forward_parts`).

Form. Query side, per query: the mean of its slot token states (Q's `query_h`) and an attention pool over its peak
states (heads, each a softmax over the query's valid peaks), projected to u_q (d). Candidate side, per molecule:
an MLP of S's molecule state (`StructureOut.glob`; detached unless `grad`: C1's precedent, E3 lost .07 on e180 with
the ranking gradient in the shared trunk) to m_c (d). Cell: j = w . gelu(W (u_q * m_c) + b), the output zero
initialised, so a fresh J is 0 and the model starts as without it. The elementwise product makes j a learned
similarity rather than a sum of a query term and a candidate term (each of which the centring would cancel).
Candidate independence of Q is untouched: J reads Q's outputs, never the reverse.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from casmi.omni.contracts import QueryOut, Units


class Inverse(nn.Module):
    """J (module docstring). d_query: Q's token width; d_mol: S's molecule state width; d: J's width; heads: the
    peak pool's heads."""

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
        """(queries, d) float32 u_q: Q's slot mean beside a per-head softmax pool over each query's valid peaks."""
        if q.query_h is None or q.peak_h is None:
            raise ValueError("J reads Q's per-query and per-peak states: Q must export them")
        nq = q.query_h.shape[0]
        H, d = self.heads, self.d
        h = q.peak_h.float()
        pq = torch.where(q.peak_valid, q.peak_query, nq)  # invalid peaks fall in the dropped slot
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
        """(U * K * C,) float32 j(i, c) of cell (u * K + i) * C + c, 0 on dead cells."""
        if u.query is None:
            raise ValueError("J pairs a member's query with a column's molecule: the shape needs queries")
        # fp32 throughout, as R's head (`readout.py`): the logit is summed with log-likelihoods, where bf16's error
        # (~.1 at their scale) would rank, and the segment softmax scatters into fp32 buffers.
        with torch.autocast(glob.device.type, enabled=False):
            uq = self.embed_queries(q)
            m = self.mol(glob.float() if self.grad else glob.detach().float())
            x = uq[u.query][:, :, None, :] * m[u.mol][:, None, :, :]  # (U, K, C, d)
            j = self.out(F.gelu(self.hidden(x)))[..., 0]
        return torch.where(u.live, j, 0.0).reshape(-1)
