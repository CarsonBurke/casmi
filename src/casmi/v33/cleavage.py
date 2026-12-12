"""Propagate evidence between ions via alternative cuts of the candidate graph.

Two ions can implicate the same site or directed bond without either being
the parent of the other. The learned update sees products of one-ion cut
posteriors. These are compatibility features, not supervision for a tree or
an assumption that one joint fragmentation history explains the scan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from casmi.fragments import MAX_ATOMS
from casmi.kernels.gather import segment_pool


def oriented_cut_codes(indexed: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Encode each cut's retained atom, lost atom and directed bond in one int32.

    Packed bond ids are global and grouped by molecule. Recover local bond
    positions from the first atom token's base offset. The same molecule
    then uses the same sites across independent scans and Forward chunks.
    """
    cut = indexed["frag_cut_bonds"]
    token = indexed["bond_tok"]
    if token.shape[0] == 0:
        return torch.zeros_like(cut, dtype=torch.int32)
    first = indexed["bond_u"]
    origin = token[:, 0] - first
    pos = torch.arange(len(first), device=token.device)
    start = torch.where(origin != origin.roll(1), pos, 0).cummax(0).values
    safe = cut.clamp_min(0)
    u, v = first[safe], (token[:, 1] - origin)[safe]
    word = torch.where(u < 64, indexed["frag_lo"][:, None], indexed["frag_hi"][:, None])
    inside = ((word >> (u & 63)) & 1).bool()
    keep = torch.where(inside, u, v)
    lose = torch.where(inside, v, u)
    directed = (pos - start)[safe] * 2 + ~inside
    code = (directed * MAX_ATOMS + keep) * MAX_ATOMS + lose
    return torch.where(cut >= 0, code + 1, 0).int()  # 0 = padding


@dataclass(frozen=True)
class CleavageQueries:
    """Accumulate site probabilities alongside the existing matched-channel reduction."""

    codes: torch.Tensor         # fragment slot x cuts
    peak: torch.Tensor          # edge -> requested peak
    edge_prob: torch.Tensor     # P(row, channel | peak)
    out: torch.Tensor           # zeroed peak x (4 * max local axis) destination
    stable: bool = False

    def accumulate(self, edge: torch.Tensor, fragment: torch.Tensor, frag_prob: torch.Tensor) -> None:
        """Each fragment distributes its conditional mass uniformly over its cuts.

        Uncut fragments contribute zero. Leave that probability missing so a
        tiny cut hypothesis cannot acquire unit support by renormalization.
        """
        paths = self.codes[fragment]
        valid = paths != 0
        value = (self.edge_prob[edge] * frag_prob) / valid.sum(-1).clamp_min(1)
        mass = (value[:, None] * valid).flatten()
        width = self.out.shape[1] // 4
        base = self.peak[edge, None] * self.out.shape[1]
        code = (paths.long() - 1).clamp_min_(0)
        directed = code // (MAX_ATOMS * MAX_ATOMS)
        keep = base + (code // MAX_ATOMS) % MAX_ATOMS
        lose = base + width + code % MAX_ATOMS
        bond = base + width * (2 + directed % 2) + directed // 2
        dest = self.out.view(-1)
        if self.stable:
            index = torch.cat((keep.flatten(), lose.flatten(), bond.flatten()))
            dest.add_(segment_pool(mass.repeat(3)[:, None], index, dest.numel())[:, 0])
            return
        dest.index_add_(0, keep.flatten(), mass)
        dest.index_add_(0, lose.flatten(), mass)
        dest.index_add_(0, bond.flatten(), mass)


@dataclass(frozen=True)
class CleavageInput:
    sites: torch.Tensor  # B x candidates x peaks x (4 * max local axis)
    independent_atoms: torch.Tensor | None = None  # B x candidates, only for the permutation null


def site_messages(
    sites: torch.Tensor, source: torch.Tensor, independent_atoms: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave-one-out site and bond interactions and the ion's own marginal statistics.

    For sides i,j send the sum over q != p of <S[p,i], S[q,j]> * source[q].
    Keep directed bond agreement and reversal separately, invariant to which
    endpoint was stored first. Contract through local graph positions instead
    of materializing any peak-pair or fragment-pair tensor.

    The null uses the exact mean of these messages under independent per-ion
    atom permutations, moving every cut's endpoints together. This preserves
    each ion's full alternative distribution up to atom relabeling. A specific
    atom matches with probability 1/n and an ordered pair with 1/(n*(n-1)).
    """
    n, p, width = sites.shape
    slots = width // 4
    left, right, forward, reverse = sites.chunk(4, dim=-1)
    mass = left.sum(-1)  # equal to right and to forward + reverse by construction
    aa = left.square().sum(-1)
    ad = (left * right).sum(-1)
    dd = right.square().sum(-1)
    same = forward.square().sum(-1) + reverse.square().sum(-1)
    opposite = 2 * (forward * reverse).sum(-1)
    marginal = torch.stack((mass, aa, ad, dd, same, opposite), dim=-1)
    if independent_atoms is not None:
        weighted = mass[..., None] * source
        atoms = independent_atoms.view(n, 1, 1).clamp_min(1)
        to_atom = (weighted.sum(1, keepdim=True) - weighted) * (mass[..., None] / atoms)
        to_bond = to_atom / (atoms - 1).clamp_min(1)
        expected = torch.stack((to_atom, to_atom, to_atom, to_atom, to_bond, to_bond), dim=2)
        return expected, marginal

    # Two independent contractions (atom and bond), each with two directions.
    memory = sites.transpose(1, 2).bmm(source).view(n, 2, 2, slots, -1)
    send = memory.transpose(2, 3).reshape(n * 2, slots, -1)
    receive = sites.view(n, p, 2, 2, slots).transpose(1, 2).reshape(n * 2, p * 2, slots)
    atom, bond = receive.bmm(send).view(n, 2, p, 4, -1).unbind(1)
    agree = bond[:, :, 0] + bond[:, :, 3]
    flip = bond[:, :, 1] + bond[:, :, 2]
    total = torch.cat((atom, agree[:, :, None], flip[:, :, None]), dim=2)
    diagonal = torch.stack((aa, ad, ad, dd, same, opposite), dim=-1)
    return total - diagonal[..., None] * source[:, :, None, :], marginal


class CleavageExchange(nn.Module):
    """One peak -> graph -> other peak update before bilateral competition."""

    def __init__(self, d_model: int, d_message: int = 8) -> None:
        super().__init__()
        self.source = nn.Linear(d_model, d_message)
        self.update = nn.Sequential(
            nn.Linear(6 + 6 * 2 * (1 + d_message), 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, d_model, bias=False),
        )

    def forward(
        self, h: torch.Tensor, inputs: CleavageInput, mask: torch.Tensor, absent: torch.Tensor,
        explained: torch.Tensor, occupancy: torch.Tensor,
    ) -> torch.Tensor:
        # Separate messages from explained observations and predicted but
        # unobserved ions. The leading constant also sends raw support mass.
        feat = torch.tanh(self.source(h)).float()
        with torch.autocast(h.device.type, enabled=False):
            obs = torch.where(mask & ~absent[:, None], explained.float(), 0.0)
            miss = torch.where(mask & absent[:, None], occupancy.float(), 0.0)
            evidence = torch.stack((obs, miss), dim=-1)
            message = torch.cat((evidence[..., None], evidence[..., None] * feat[..., None, :]), dim=-1)
            incoming, marginal = site_messages(
                inputs.sites.flatten(0, 1), message.flatten(0, 1).flatten(2), inputs.independent_atoms,
            )
            # Keep diffuse weak evidence linear and compress hubs smoothly.
            x = torch.cat((marginal, torch.asinh(incoming.flatten(2))), dim=-1)
        delta = self.update(x).view_as(h)
        return h + torch.where(mask[..., None], delta.to(h.dtype), 0.0)
