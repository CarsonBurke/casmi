"""The writer as absorbing (masked) discrete diffusion over a formula's bond graph: corruption, loss, sampling,
likelihoods.

Variables of a structure of n heavy atoms (`casmi.one.graphs`): n node classes (hydrogens and charge) and
n (n - 1) / 2 pair classes (no bond, single, double, triple, aromatic). Elements come from the formula. V = n +
n (n - 1) / 2 variables, each visible or hidden (the absorbing `NODE_MASK` / `BOND_MASK` state).

Objective (`Denoiser.loss`): the any-order autoregressive bound, an exact ELBO of absorbing diffusion. For a
uniformly random order of the V variables, -log p(G) <= E_order sum_i -log p(x_order_i | x_order_<i), and
E_order sum_i ... = E_k [ V / k * sum over k hidden variables of -log p(x_hidden | x_visible) ] with k uniform in
1..V and the hidden set a uniform k-subset (Hoogeboom et al. 2022; Shi et al. 2024's MD4 in discrete time). The
model predicts every hidden variable at once from the visible rest; trained under this weighting it is mass-covering
(maximum likelihood), which is what a proposal needs. k is stratified across the batch (`levels`): the bound is
unchanged and its batch variance smaller. The bound is per labelled graph; a structure's probability is its
labelled graph's times its distinct labellings, prod_e n_e! / |Aut(G)| (constant within a formula but for |Aut|),
which a ranking within a formula must add (`unlabelled_correction`, the decision rule's business).

Sampling (`sample`): all hidden; at each step every hidden variable is predicted and some are drawn and become
visible: a random order's next chunk (fixed schedule), or, adaptively, those the model is nearly sure of plus the
order's next few, so that uncertain choices are made one at a time (`sample`'s docstring has the measurement). Draws are restricted to
classes that keep each atom's lower-bound valence (bond orders with aromatic as 1, plus hydrogens) within its
element's largest (`MAX_VALENCE`), so a sample cannot overfill an atom; the rest of validity (exact valences,
kekulisation, hydrogen and charge totals) is RDKit's, after (`casmi.one.reach`). Each sample's log-probability under
its own schedule is returned.

Exact likelihood under a fixed schedule (`chunk_log_prob`): with each variable assigned a chunk 0..K-1 by a rule
that does not look at the values, sum_k log p(chunk k | chunks < k), the chunk's variables independent given the
earlier ones, is the exact log-probability of a normalised distribution (a K-step sampler's), so it has no variance:
a ranking score at K forward passes per structure. Whether it ranks like the bound is measured, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.one.graphs import BOND_MASK, CLASS_CHARGE, CLASS_HS, N_BOND, NODE_CLASSES, NODE_MASK
from casmi.one.trunk import Condition, Graph, Trunk, TrunkConfig, TrunkOut

# The largest valence of each element at charge -1, 0, +1: an upper bound for sampling (RDKit decides validity).
_MAX = {"C": (3, 4, 3), "N": (2, 3, 4), "O": (1, 2, 3), "P": (6, 5, 4), "S": (6, 6, 5), "F": (0, 1, 2), "Cl": (0, 7, 2),
        "Br": (0, 7, 2), "I": (0, 7, 2), "Si": (5, 4, 3), "B": (4, 3, 2), "Se": (6, 6, 5), "Na": (0, 1, 0),
        "K": (0, 1, 0), "As": (6, 5, 4), "H": (0, 1, 0)}
MAX_VALENCE = np.array([_MAX[e] for e in ELEMENTS], np.int64)  # (elements, 3)
BOND_LOW = (0, 1, 2, 3, 1)  # a bond class's lower bound on its atoms' valence (aromatic: 1)


class Denoiser(nn.Module):
    """The trunk with the writer's heads: per atom node-class logits, per pair bond-class logits (from the pair
    state and the two atoms' states, symmetric)."""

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
        """Per structure (B,): `nelbo` (nats, the bound's one-draw estimate), `hidden` (k), `variables` (V) and
        `ce` (summed cross-entropy of the hidden variables). u (B,) uniform draws that set each row's level."""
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
    """Hide a uniform k-subset of each structure's variables, k = ceil(u V) (at least 1). Returns the corrupted
    graph, the hidden nodes (B, N) and pairs (B, N, N, symmetric) as floats, k and V (B,) floats."""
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
    """Stratified uniform draws in (0, 1]: one per stratum of width 1 / batch, in a random order."""
    u = (torch.randperm(batch, generator=generator) + torch.rand(batch, generator=generator)) / batch
    return u.clamp(min=1e-6).to(device)


def _feasible(model: Denoiser, g: Graph) -> tuple[torch.Tensor, torch.Tensor]:
    """Classes a hidden node and a hidden pair may take without exceeding any atom's largest valence given what is
    visible (lower bounds: aromatic counts 1): (B, N, NODE_CLASSES) and (B, N, N, N_BOND) bools."""
    real = g.real
    el = g.element.clamp(min=0)
    pair = real[:, :, None] & real[:, None, :]
    visible_edge = (g.edge < BOND_MASK) & pair
    bonds = (model.bond_low[g.edge.clamp(max=N_BOND - 1)] * visible_edge).sum(-1)  # (B, N)
    known = g.node < NODE_MASK
    hs = torch.where(known, model.class_hs[g.node], 0)
    q = torch.where(known, model.class_charge[g.node], 0)
    cap_known = model.max_valence[el, q + 1]
    cap_any = model.max_valence[el].amax(-1)
    cap = torch.where(known, cap_known, cap_any)
    room = cap - bonds - hs  # (B, N)
    node_ok = model.class_hs[None, None, :NODE_CLASSES] + bonds[..., None] <= model.max_valence[el][..., model.class_charge[:NODE_CLASSES] + 1]
    low = model.bond_low[:N_BOND]
    room = room.clamp(min=0)
    edge_ok = (low[None, None, None] <= room[:, :, None, None]) & (low[None, None, None] <= room[:, None, :, None])
    # An atom already over its bound (two bonds drawn in one step) still has its least-filling classes open.
    node_ok = node_ok | ~node_ok.any(-1, keepdim=True)
    return node_ok, edge_ok


@torch.no_grad()
def sample(model: Denoiser, clean_shape: Graph, cond: Condition | None, steps: int, generator: torch.Generator | None = None,
           temperature: float = 1.0, confident: float | None = None, per_step: int = 1) -> tuple[Graph, torch.Tensor, torch.Tensor]:
    """Draws one graph per row over `clean_shape`'s atoms (its node and edge values are ignored). Returns the graphs,
    each one's log-probability under its own schedule (B,), and the steps each row took (B,).

    Fixed schedule (`confident` None): a random order of the variables in `steps` equal chunks, each chunk drawn at
    once from the model's factorised prediction. Adaptive (`confident` tau): at each step every hidden variable
    whose most probable class has probability >= tau is drawn, and so are the next `per_step` hidden variables of a
    random order, at most `steps` steps (the last draws whatever is left). The draws stay at the model's own
    probabilities (temperature 1 is the mass-covering sampler); the uncertain choices are made one at a time, each
    seeing the others, which a factorised chunk does not: on a one-molecule toy, the share of samples that are the
    molecule is .17 / .48 / .89 at 4 / 8 / 21 (one per step) fixed chunks of its 21 variables."""
    B, N = clean_shape.element.shape
    real = clean_shape.real
    device = real.device
    upper = torch.triu(real[:, :, None] & real[:, None, :], 1)
    valid = torch.cat([real, upper.flatten(1)], 1)
    V = valid.sum(1)
    score = torch.rand(B, N + N * N, device=device, generator=generator).masked_fill(~valid, 2.0)
    rank = score.argsort(1).argsort(1)  # each variable's place in the row's order
    chunk = torch.where(valid, (rank * steps) // V[:, None].clamp(min=1), steps)  # (B, vars): its step (fixed schedule)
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
            # The next `per_step` hidden variables of the row's order.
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
    """Exact log-probability (B,) of whole graphs under a fixed K-chunk schedule: `chunk` (B, N + N * N) long,
    each variable's chunk in 0..K-1 (node variables first, then pairs row-major; only i < j pairs and real atoms
    are read), a function of the structure and not of its values."""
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
    mean: torch.Tensor  # (B,) the bound's estimate in nats, averaged over draws
    draws: torch.Tensor  # (draws, B) each draw's


@torch.no_grad()
def elbo(model: Denoiser, clean: Graph, cond: Condition | None, draws: int, generator: torch.Generator | None = None) -> Bound:
    """The negative ELBO of whole graphs by `draws` independent one-draw estimates (each a uniform level and a
    uniform hidden subset), so the decision rule can measure the estimate's variance."""
    out = []
    for _ in range(draws):
        u = torch.rand(clean.element.shape[0], generator=generator).clamp(min=1e-6).to(clean.element.device)
        out.append(model.loss(clean, cond, u)["nelbo"])
    d = torch.stack(out)
    return Bound(d.mean(0), d)
