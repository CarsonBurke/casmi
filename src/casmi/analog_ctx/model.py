"""Candidate–analog atom and peak cross-attention with a zero-context residual."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS

PEAK_FEATURES = 11
ATOM_FEATURES = 9
BOND_FEATURES = 3


class GraphBatch(NamedTuple):
    atoms: torch.Tensor          # (G, A, 9), drawn features
    valid: torch.Tensor          # (G, A), real atoms
    adjacent: torch.Tensor       # (G, A, degree), local atom indices or -1
    bonds: torch.Tensor          # (G, A, degree, 3), drawn bond features


class ContextBatch(NamedTuple):
    peaks: torch.Tensor           # (Q, K, P, 11), same layout as peak_features
    peak_valid: torch.Tensor      # (Q, K, P), measured query peaks
    delta_formula: torch.Tensor   # (Q, K, 16), candidate formula minus donor formula
    donor_graph: torch.Tensor     # (Q, K), index into GraphBatch (0 for padding)
    donor_valid: torch.Tensor     # (Q, K), admitted physical reference
    candidate_graph: torch.Tensor # (C,), index into GraphBatch
    candidate_query: torch.Tensor # (C,), index into query context
    atom_map: torch.Tensor        # (C, K, A), corresponding donor atom, -1 for unmapped
    atom_changed: torch.Tensor    # (C, K, A), unmapped and locally altered atoms
    eligible: torch.Tensor        # (C, K), same-candidate/analogue key exclusions


def template_dropout(rank: torch.Tensor, tanimoto: torch.Tensor, count: torch.Tensor,
                     radius: torch.Tensor) -> torch.Tensor:
    """Query-common sampled count and similarity radius, applied before selecting templates."""
    allowed = (rank >= 0) & (tanimoto < radius[:, None])
    return allowed & (allowed.cumsum(-1) <= count[:, None])


class GraphEncoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.atom = nn.Linear(ATOM_FEATURES, width)
        self.bond = nn.Linear(BOND_FEATURES, width, bias=False)
        self.updates = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(2)])

    def forward(self, graph: GraphBatch) -> torch.Tensor:
        h = F.silu(self.atom(graph.atoms / 8))
        n_graph, n_atom, width = h.shape
        offset = torch.arange(n_graph, device=h.device)[:, None, None] * n_atom
        dst = graph.adjacent.clamp_min(0) + offset
        present = graph.adjacent >= 0
        degree = present.sum(-1, keepdim=True).clamp_min(1)
        bond = self.bond(graph.bonds / 4)
        for update in self.updates:
            gathered = F.embedding(dst, h.reshape(-1, width))
            aggregate = ((gathered + bond) * present[..., None]).sum(-2) / degree
            h = h + F.silu(update(torch.cat((h, aggregate), dim=-1)))
        return h * graph.valid[..., None]


class AnalogCtx(nn.Module):
    """Score a candidate by conditioning atom–peak attention on each retrieved reference.

    A caller can provide externally encoded atom states to `read`, or use
    `forward` for standalone graph encoding. The embedding and logit are both
    exact zero when the candidate has no compatible templates with peak matches.
    """

    def __init__(self, width: int = 32, heads: int = 4):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError("context width must be a positive multiple of the head count")
        self.width, self.heads = width, heads
        self.graphs = GraphEncoder(width)
        self.align = nn.Linear(3 * width + 2, width)
        self.peak = nn.Linear(PEAK_FEATURES, width)
        self.delta = nn.Linear(len(ELEMENTS), width, bias=False)
        self.queries = nn.Linear(width, width, bias=False)
        self.atom_kv = nn.Linear(width, 2 * width, bias=False)
        self.mix = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width, bias=False))
        self.reliability = nn.Linear(width, 1, bias=False)
        self.score = nn.Linear(width, 1, bias=False)

    def encode_peaks(self, peaks: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return F.silu(self.peak(peaks) + self.delta(delta / 8)[..., None, :])

    def read(self, atom_state: torch.Tensor, atom_valid: torch.Tensor, batch: ContextBatch,
             template_mask: torch.Tensor | None = None,
             peak_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        queries = batch.candidate_query
        peak = self.encode_peaks(batch.peaks, batch.delta_formula) if peak_state is None else peak_state
        pstate = peak[queries]
        q = self.queries(pstate)
        owner = batch.candidate_graph
        donor_rows = batch.donor_graph[queries]
        graph = atom_state[owner][:, None, :, :].expand(-1, donor_rows.shape[1], -1, -1)
        _, _, atoms, width = graph.shape
        mapped = batch.atom_map >= 0
        donor_atoms = F.embedding(donor_rows[..., None] * atoms + batch.atom_map.clamp_min(0),
                                  atom_state.reshape(-1, width))
        donor_atoms = donor_atoms * mapped[..., None]
        pair = self.align(torch.cat((graph, donor_atoms, graph - donor_atoms,
                                    mapped[..., None], batch.atom_changed[..., None]), dim=-1))
        pair = F.silu(pair)
        n, k, p, _ = q.shape
        d = width // self.heads
        q = q.reshape(n * k, p, self.heads, d).transpose(1, 2)
        kv = self.atom_kv(pair).reshape(n * k, atoms, 2, self.heads, d)
        key, value = kv.unbind(2)
        mask = atom_valid[owner]
        # The dummy atom keeps an all-padding candidate's attention finite.
        mask = mask | (~mask.any(-1, keepdim=True) & (torch.arange(atoms, device=mask.device) == 0))
        mask = mask[:, None, :].expand(n, k, atoms).reshape(n * k, 1, 1, atoms)
        state = F.scaled_dot_product_attention(q, key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask)
        state = state.transpose(1, 2).reshape(n, k, p, width)
        interaction = self.mix(torch.cat((state, pstate, state * pstate), dim=-1))

        # Weight actual matched ions. The three channels can refer to the same
        # donor ion, so use their maximum rather than counting that ion twice.
        match = batch.peaks[..., [3, 5, 7]].amax(-1)
        weight = batch.peaks[..., 2] * match * batch.peak_valid
        weight = weight[queries]
        evidence = (interaction * weight[..., None]).sum(-2) / weight.sum(-1).clamp_min(1e-6)[..., None]
        valid = batch.donor_valid[queries] & batch.eligible
        valid = valid & atom_valid[owner].any(-1, keepdim=True) & (weight.sum(-1) > 0)
        if template_mask is not None:
            valid = valid & template_mask[queries]
        logits = self.reliability(evidence).squeeze(-1).masked_fill(~valid, -torch.inf)
        # A null reference of logit zero allows abstention for any template roster.
        attention = F.softmax(F.pad(logits, (0, 1), value=0), dim=-1)[..., :-1]
        hidden = (evidence * attention[..., None]).sum(-2)
        return self.score(hidden).squeeze(-1), hidden

    def forward(self, graph: GraphBatch, batch: ContextBatch, template_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.read(self.graphs(graph), graph.valid, batch, template_mask)
