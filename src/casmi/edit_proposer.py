"""Score legal parent-graph edits using query spectra and a signed formula delta."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_BOND_TYPES = 5  # Nonbonded, single, double, triple, aromatic.
_SWITCH = 0


class _GraphBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))

    def forward(self, x: Tensor, bond_bias: Tensor) -> Tensor:
        batch, atoms, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, atoms, 3, self.heads, width // self.heads).permute(
            2, 0, 3, 1, 4,
        )
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bond_bias)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, atoms, width))
        return x + self.ff(x)


class _PeakRead(nn.Module):
    def __init__(self, peak_features: int, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.kv = nn.Sequential(nn.Linear(peak_features, width), nn.GELU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor, peaks: Tensor, valid: Tensor) -> Tensor:
        batch, atoms, width = x.shape
        depth = width // self.heads
        q = self.q(x).reshape(batch, atoms, self.heads, depth).transpose(1, 2)
        k, v = self.kv(peaks.masked_fill(~valid[..., None], 0)).reshape(
            batch, peaks.shape[1], 2, self.heads, depth,
        ).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        return self.out(attended.transpose(1, 2).reshape(batch, atoms, width))


class EditProposer(nn.Module):
    """Permutation-equivariant action logits on a supplied legal edit menu.

    Atoms and peaks carry caller-packed float features. Bonds are symmetric
    integer types 0–4, and `delta` gives signed elemental counts. Masks mark
    actual atom, peak and action slots. Each action is `(op, a, b, c, d)` in
    the parent's atom order. Operation 0 replaces `(a,b),(c,d)` with
    `(a,c),(b,d)`. Endpoint -1 is H in a switch and an unused role otherwise.
    Other operation IDs use directional endpoint roles defined by the caller.
    The model assigns -inf to masked action slots.
    """

    def __init__(self, atom_features: int, peak_features: int, delta_features: int, operations: int,
                 *, width: int = 64, heads: int = 4, layers: int = 2, spectral: bool = True):
        super().__init__()
        if min(atom_features, peak_features, delta_features, operations, width, heads, layers) <= 0:
            raise ValueError("feature counts, operations, width, heads and layers must be positive")
        if width % heads:
            raise ValueError("width must be a multiple of heads")
        self.operations = operations
        self.atom_input = nn.Linear(atom_features, width)
        self.delta_input = nn.Linear(delta_features, width, bias=False)
        self.bond_bias = nn.Embedding(_BOND_TYPES, heads)
        self.graph = nn.ModuleList(_GraphBlock(width, heads) for _ in range(layers))
        self.out_norm = nn.LayerNorm(width)
        self.hydrogen = nn.Parameter(torch.zeros(width))
        self.pair_rank = max(1, width // 4)
        self.switch_pairs = nn.Linear(width, 4 * self.pair_rank)
        self.switch_site = nn.Linear(width, 1, bias=False)
        self.switch_bonds = nn.Parameter(torch.zeros(2, _BOND_TYPES + 1))
        self.tail_sites = nn.Linear(width, 4 * (operations - 1), bias=False) if operations > 1 else None
        self.tail_bias = nn.Parameter(torch.zeros(operations - 1)) if operations > 1 else None
        # Construct the shared parameters first. With matched initialization,
        # the independently fitted structural control starts from the same weights.
        self.peak_read = _PeakRead(peak_features, width, heads) if spectral else None

    def encode(self, atom_features: Tensor, bonds: Tensor, atom_valid: Tensor, peaks: Tensor,
               peak_valid: Tensor, delta: Tensor) -> Tensor:
        """Contextualize each atom once for scoring the parent's legal actions."""
        x = self.atom_input(atom_features.masked_fill(~atom_valid[..., None], 0))
        x = x + self.delta_input(delta)[:, None, :]
        valid = atom_valid[:, :, None] & atom_valid[:, None, :]
        bias = self.bond_bias(bonds.masked_fill(~valid, 0).long()).permute(0, 3, 1, 2).to(x.dtype)
        bias = bias.masked_fill(~atom_valid[:, None, None, :], -torch.inf)
        for i, layer in enumerate(self.graph):
            x = layer(x, bias)
            if i == 0 and self.peak_read is not None:
                x = x + self.peak_read(x, peaks, peak_valid)
        return self.out_norm(x).masked_fill(~atom_valid[..., None], 0)

    def _switch_scores(self, x: Tensor, bonds: Tensor, batch: Tensor, ends: Tensor) -> Tensor:
        """Gather four scalar pair scores per action, without copying atom features to each action."""
        a, b, c, d = ends.unbind(-1)
        n, atoms, _ = x.shape
        left, right = self.switch_pairs(x).reshape(n, atoms, 2, 2, self.pair_rank).permute(2, 3, 0, 1, 4).unbind(1)
        pairs = left @ right.transpose(-2, -1)
        old, new = ((pairs.float() + pairs.transpose(-2, -1).float()) * (.5 / math.sqrt(self.pair_rank))).unbind(0)
        orders = F.pad(bonds, (0, 1, 0, 1), value=_BOND_TYPES)
        deleted, inserted = self.switch_bonds.unbind(0)
        old_score = old[batch, a, b] + old[batch, c, d]
        old_score = old_score + (deleted[orders[batch, a, b].long()] + deleted[orders[batch, c, d].long()])
        new_score = new[batch, a, c] + new[batch, b, d]
        new_score = new_score + (inserted[orders[batch, a, c].long()] + inserted[orders[batch, b, d].long()])
        site = self.switch_site(x).squeeze(-1).float()
        unary = (site[batch, a] + site[batch, b]) + (site[batch, c] + site[batch, d])
        return old_score + new_score + unary

    def score_actions(self, atoms: Tensor, bonds: Tensor, actions: Tensor, action_valid: Tensor) -> Tensor:
        """Rank a legal menu using contextual atoms from `encode`."""
        n, n_atoms, width = atoms.shape
        op = actions[..., 0].masked_fill(~action_valid, _SWITCH).long()
        sites = actions[..., 1:].masked_fill(~action_valid[..., None], -1).long()
        batch = torch.arange(n, device=atoms.device)[:, None]
        ends = sites.masked_fill(sites == -1, n_atoms)
        with_h = torch.cat((atoms, self.hydrogen.to(atoms.dtype).view(1, 1, width).expand(n, 1, width)), 1)
        logits = self._switch_scores(with_h, bonds, batch, ends)
        if self.tail_sites is not None:
            typed = self.tail_sites(atoms).reshape(n, n_atoms, self.operations - 1, 4)
            tail_op = (op - 1).clamp_min(0)
            role = torch.arange(4, device=atoms.device)
            terms = typed[batch[..., None], sites.clamp_min(0), tail_op[..., None], role]
            tail = terms.float().masked_fill(sites == -1, 0).sum(-1) + self.tail_bias[tail_op]
            logits = torch.where(op == _SWITCH, logits, tail)
        return logits.masked_fill(~action_valid, -torch.inf)

    def forward(self, atom_features: Tensor, bonds: Tensor, atom_valid: Tensor, peaks: Tensor,
                peak_valid: Tensor, delta: Tensor, actions: Tensor, action_valid: Tensor) -> Tensor:
        atoms = self.encode(atom_features, bonds, atom_valid, peaks, peak_valid, delta)
        return self.score_actions(atoms, bonds, actions, action_valid)


def edit_loss(logits: Tensor, positive: Tensor) -> Tensor:
    """Mean negative log probability of the set of exact witnessing actions.

    A supervised row requires at least one finite logit with a true label.
    Padded actions carry -inf as set by `EditProposer`.
    """
    if logits.ndim != 2 or logits.shape != positive.shape or positive.dtype != torch.bool:
        raise ValueError("expected batch-by-action logits and a boolean label for each action")
    centered = logits.float() - logits.detach().float().amax(1, keepdim=True)
    return (torch.logsumexp(centered, 1) - torch.logsumexp(centered.masked_fill(~positive, -torch.inf), 1)).mean()
