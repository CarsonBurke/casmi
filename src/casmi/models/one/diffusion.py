from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.one.graphs import BOND_MASK, CLASS_CHARGE, CLASS_HS, N_BOND, NODE_CLASSES, NODE_MASK
from casmi.one.trunk import Condition, Graph, Trunk, TrunkConfig, TrunkOut

_MAX = {"C": (3, 4, 3), "N": (2, 3, 4), "O": (1, 2, 3), "P": (6, 5, 4), "S": (6, 6, 5), "F": (0, 1, 2), "Cl": (0, 7, 2),
        "Br": (0, 7, 2), "I": (0, 7, 2), "Si": (5, 4, 3), "B": (4, 3, 2), "Se": (6, 6, 5), "Na": (0, 1, 0),
        "K": (0, 1, 0), "As": (6, 5, 4), "H": (0, 1, 0)}
MAX_VALENCE = np.array([_MAX[e] for e in ELEMENTS], np.int64)
BOND_LOW = (0, 1, 2, 3, 1)


class Denoiser(nn.Module):
    def __init__(self, c: TrunkConfig):
        super().__init__()
        self.trunk = Trunk(c)
        self.node_head = nn.Linear(c.d, NODE_CLASSES)
        self.pair_atoms = nn.Linear(c.d, c.d_pair)
        self.edge_head = nn.Sequential(nn.LayerNorm(c.d_pair), nn.Linear(c.d_pair, N_BOND))
        self.register_buffer("max_valence", torch.as_tensor(MAX_VALENCE), persistent=False)
        self.register_buffer("class_hs", torch.as_tensor(CLASS_HS), persistent=False)
        self.register_buffer("class_charge", torch.as_tensor(CLASS_CHARGE), persistent=False)
        self.register_buffer("bond_low", torch.as_tensor(BOND_LOW), persistent=False)

    def hidden_matrices(self) -> list[nn.Parameter]:
        return self.trunk.hidden_matrices()

    def logits(self, g: Graph, t: torch.Tensor, cond: Condition | None) -> tuple[torch.Tensor, torch.Tensor, TrunkOut]:
        out = self.trunk(g, t, cond)
        node = self.node_head(out.atoms).float()
        a = self.pair_atoms(out.atoms)
        edge = self.edge_head(out.pairs + a[:, :, None] * a[:, None, :]).float()
        return node, 0.5 * (edge + edge.transpose(1, 2)), out

    def loss(self, clean: Graph, cond: Condition | None, u: torch.Tensor) -> dict[str, torch.Tensor]:
        g, hide_node, hide_edge, k, V = corrupt(clean, u)
        node, edge, _ = self.logits(g, k / V, cond)
        ce_node = F.cross_entropy(node.transpose(1, 2), clean.node, reduction="none") * hide_node
        ce_edge = F.cross_entropy(edge.permute(0, 3, 1, 2), clean.edge, reduction="none") * hide_edge
        ce = ce_node.sum(1) + torch.triu(ce_edge, 1).sum((1, 2))
        return {"nelbo": ce * V / k, "ce": ce, "hidden": k, "variables": V}


def variables(real: torch.Tensor) -> torch.Tensor:
    n = real.sum(1).float()
    return n + n * (n - 1) / 2


def corrupt(clean: Graph, u: torch.Tensor) -> tuple[Graph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N = clean.element.shape
    real = clean.real
    V = variables(real)
    k = torch.clamp(torch.ceil(u * V), min=1.0)
    upper = torch.triu(real[:, :, None] & real[:, None, :], 1)
    score = torch.rand(B, N + N * N, device=real.device)
    valid = torch.cat([real, upper.flatten(1)], 1)
    score = score.masked_fill(~valid, 2.0)
    threshold = score.sort(1).values.gather(1, (k.long() - 1)[:, None])
    hide = (score <= threshold) & valid
    hide_node = hide[:, :N]
    hide_edge = hide[:, N:].view(B, N, N)
    hide_edge = hide_edge | hide_edge.transpose(1, 2)
    g = Graph(clean.element, torch.where(hide_node, NODE_MASK, clean.node), torch.where(hide_edge, BOND_MASK, clean.edge),
              clean.formula, clean.charge)
    return g, hide_node.float(), hide_edge.float(), k, V


def levels(batch: int, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    u = (torch.randperm(batch, generator=generator) + torch.rand(batch, generator=generator)) / batch
    return u.clamp(min=1e-6).to(device)


def _feasible(model: Denoiser, g: Graph) -> tuple[torch.Tensor, torch.Tensor]:
    real = g.real
    el = g.element.clamp(min=0)
    pair = real[:, :, None] & real[:, None, :]
    visible_edge = (g.edge < BOND_MASK) & pair
    bonds = (model.bond_low[g.edge.clamp(max=N_BOND - 1)] * visible_edge).sum(-1)
    known = g.node < NODE_MASK
    hs = torch.where(known, model.class_hs[g.node], 0)
    q = torch.where(known, model.class_charge[g.node], 0)
    cap_known = model.max_valence[el, q + 1]
    cap_any = model.max_valence[el].amax(-1)
    cap = torch.where(known, cap_known, cap_any)
    room = cap - bonds - hs
    node_ok = model.class_hs[None, None, :NODE_CLASSES] + bonds[..., None] <= model.max_valence[el][..., model.class_charge[:NODE_CLASSES] + 1]
    low = model.bond_low[:N_BOND]
    room = room.clamp(min=0)
    edge_ok = (low[None, None, None] <= room[:, :, None, None]) & (low[None, None, None] <= room[:, None, :, None])
    node_ok = node_ok | ~node_ok.any(-1, keepdim=True)
    return node_ok, edge_ok


@torch.no_grad()
def sample(model: Denoiser, clean_shape: Graph, cond: Condition | None, steps: int, generator: torch.Generator | None = None,
           temperature: float = 1.0, confident: float | None = None, per_step: int = 1) -> tuple[Graph, torch.Tensor, torch.Tensor]:
    B, N = clean_shape.element.shape
    real = clean_shape.real
    device = real.device
    upper = torch.triu(real[:, :, None] & real[:, None, :], 1)
    valid = torch.cat([real, upper.flatten(1)], 1)
    V = valid.sum(1)
    score = torch.rand(B, N + N * N, device=device, generator=generator).masked_fill(~valid, 2.0)
    rank = score.argsort(1).argsort(1)
    chunk = torch.where(valid, (rank * steps) // V[:, None].clamp(min=1), steps)
    node = torch.full((B, N), NODE_MASK, dtype=torch.long, device=device)
    edge = torch.where(real[:, :, None] & real[:, None, :], BOND_MASK, 0).long()
    edge = edge * (1 - torch.eye(N, dtype=torch.long, device=device))
    hidden_var = valid.clone()
    logq = torch.zeros(B, device=device)
    taken = torch.zeros(B, dtype=torch.long, device=device)
    for s in range(steps):
        if not bool(hidden_var.any()):
            break
        g = Graph(clean_shape.element, node, edge, clean_shape.formula, clean_shape.charge)
        hidden = hidden_var.float().sum(1)
        node_logits, edge_logits, _ = model.logits(g, hidden / V.clamp(min=1), cond)
        node_ok, edge_ok = _feasible(model, g)
        lp_node = torch.log_softmax(node_logits.masked_fill(~node_ok, -torch.inf) / temperature, -1)
        lp_edge = torch.log_softmax(edge_logits.masked_fill(~edge_ok, -torch.inf) / temperature, -1)
        draw_node = _gumbel_argmax(lp_node, generator)
        draw_edge = torch.triu(_gumbel_argmax(lp_edge, generator), 1)
        if confident is None:
            now = (chunk == s) & hidden_var
        else:
            top = torch.cat([lp_node.amax(-1), lp_edge.amax(-1).flatten(1)], 1)
            sure = top >= np.log(confident)
            order = torch.where(hidden_var, rank, rank.new_tensor(1 << 30))
            nth = order.sort(1).values[:, per_step - 1: per_step].clamp(max=(1 << 30) - 1)
            now = hidden_var & (sure | (order <= nth) | (s == steps - 1))
        taken += now.any(1).long()
        now_node = now[:, :N]
        now_edge = now[:, N:].view(B, N, N)
        node = torch.where(now_node, draw_node, node)
        edge = torch.where(now_edge, draw_edge, edge)
        edge = torch.where(now_edge.transpose(1, 2), draw_edge.transpose(1, 2), edge)
        logq += (lp_node.gather(-1, draw_node[..., None])[..., 0] * now_node).sum(1)
        logq += (lp_edge.gather(-1, draw_edge[..., None])[..., 0] * now_edge).sum((1, 2))
        hidden_var &= ~now
    return Graph(clean_shape.element, node, edge, clean_shape.formula, clean_shape.charge), logq, taken


def _gumbel_argmax(logp: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    u = torch.rand(logp.shape, device=logp.device, generator=generator).clamp(1e-10, 1 - 1e-7)
    return (logp - torch.log(-torch.log(u))).argmax(-1)


@torch.no_grad()
def chunk_log_prob(model: Denoiser, clean: Graph, cond: Condition | None, chunk: torch.Tensor, K: int) -> torch.Tensor:
    B, N = clean.element.shape
    real = clean.real
    upper = torch.triu(real[:, :, None] & real[:, None, :], 1)
    valid = torch.cat([real, upper.flatten(1)], 1)
    V = valid.sum(1).float()
    total = torch.zeros(B, device=real.device)
    c_node, c_edge = chunk[:, :N], chunk[:, N:].view(B, N, N)
    c_edge = torch.where(upper, c_edge, c_edge.transpose(1, 2))
    for k in range(K):
        hide_node = (c_node >= k) & real
        hide_edge = (c_edge >= k) & (real[:, :, None] & real[:, None, :])
        hide_edge.diagonal(dim1=1, dim2=2).zero_()
        g = Graph(clean.element, torch.where(hide_node, NODE_MASK, clean.node), torch.where(hide_edge, BOND_MASK, clean.edge),
                  clean.formula, clean.charge)
        hidden = hide_node.float().sum(1) + torch.triu(hide_edge.float(), 1).sum((1, 2))
        node, edge, _ = model.logits(g, hidden / V.clamp(min=1), cond)
        lp_node = torch.log_softmax(node, -1).gather(-1, clean.node[..., None])[..., 0]
        lp_edge = torch.log_softmax(edge, -1).gather(-1, clean.edge[..., None])[..., 0]
        total += (lp_node * ((c_node == k) & real)).sum(1) + (lp_edge * ((c_edge == k) & upper)).sum((1, 2))
    return total


@dataclass
class Bound:
    mean: torch.Tensor
    draws: torch.Tensor


@torch.no_grad()
def elbo(model: Denoiser, clean: Graph, cond: Condition | None, draws: int, generator: torch.Generator | None = None) -> Bound:
    out = []
    for _ in range(draws):
        u = torch.rand(clean.element.shape[0], generator=generator).clamp(min=1e-6).to(clean.element.device)
        out.append(model.loss(clean, cond, u)["nelbo"])
    d = torch.stack(out)
    return Bound(d.mean(0), d)
