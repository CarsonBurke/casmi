"""A listwise head over c2's per-token reads (`casmi.aligned.score.TokenReader`).

The writer scores a structure G under a bag S by its summed next-token log likelihood, with S (cond) and with the
formula alone (prior). Teacher forcing trains it on truths only, so nothing in its loss asks the per-token terms to
separate a truth from a near rival. The head re-weights them per token, from the token and its neighbours, and adds a
structure term; it is trained listwise against the rivals it will be served (row softmax over one bag's candidates;
column softmax over one structure's same-formula bags, where a per-structure offset cancels).

    score(S, G) = sum_i [ -a_i cond_i + b_i prior_i + c_i ]

with (a_i, b_i, c_i) an MLP of the token's identity, its two predecessors' and the two terms. At initialisation
a = 1, b = c = 0: the head is c2's raw read, so any change is learnt.

Tables are flat: pair p's targets are rows off[p]:off[p + 1] of (targets,) token ids and (targets, 2) terms; a batch is
a set of pairs and every reduction is a segment sum, so there is no padding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class PairTable:
    """Per pair: its targets' token ids and (cond, prior) negative log likelihoods, flat with offsets."""

    tokens: torch.Tensor  # (T,) int64
    terms: torch.Tensor  # (T, 2) float32
    off: torch.Tensor  # (P + 1,) int64

    @classmethod
    def of(cls, tok: np.ndarray, off: np.ndarray, sp_tok: np.ndarray, sp_off: np.ndarray, spelling: np.ndarray,
           device: torch.device | str = "cpu") -> PairTable:
        """From a `TokenReader` read (tok, off) and each pair's spelling (rows of a `Candidates` store's `off`): the
        targets are a spelling's tokens after BOS."""
        lengths = np.diff(off)
        assert (np.diff(sp_off)[spelling] - 1 == lengths).all(), "a pair's spelling and its read disagree in length"
        start = np.repeat(sp_off[spelling] + 1 - off[:-1], lengths) + np.arange(off[-1])
        ids = np.asarray(sp_tok[start], np.int64)
        return cls(torch.from_numpy(ids).to(device), torch.from_numpy(np.nan_to_num(tok.astype(np.float32))).to(device),
                   torch.from_numpy(off.astype(np.int64)).to(device))

    @property
    def pairs(self) -> int:
        return len(self.off) - 1

    def gather(self, pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The targets of `pairs` (B,): token ids, terms, each target's pair index in the batch (0..B-1) and its
        position from the spelling's start."""
        a, b = self.off[pairs], self.off[pairs + 1]
        n = b - a
        seg = torch.repeat_interleave(torch.arange(len(pairs), device=pairs.device), n)
        first = torch.cumsum(n, 0) - n
        pos = torch.arange(int(n.sum()), device=pairs.device) - first[seg]
        at = a[seg] + pos
        return self.tokens[at], self.terms[at], seg, pos


class TokenHead(nn.Module):
    """`kinds` > 0: each pair also carries a provenance class (0..kinds-1; e.g. catalogue, another generator, the
    scoring writer's own sample), known at serving, that every one of its tokens sees."""

    def __init__(self, vocab: int, d: int = 64, hidden: int = 128, context: int = 2, kinds: int = 0):
        super().__init__()
        self.context = context
        self.embed = nn.ModuleList(nn.Embedding(vocab + 1, d) for _ in range(context + 1))  # vocab: before the start
        self.start = vocab
        self.kind = nn.Embedding(kinds, d) if kinds else None
        width = (context + 1 + bool(kinds)) * d + 4
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens: torch.Tensor, terms: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor,
                pairs: int, kind: torch.Tensor | None = None) -> torch.Tensor:
        """Per pair score (pairs,), from its flat targets (and with `kinds`, each pair's class (pairs,))."""
        x = [self.embed[0](tokens)]
        for k in range(1, self.context + 1):
            prev = torch.where(pos >= k, torch.roll(tokens, k), torch.full_like(tokens, self.start))
            x.append(self.embed[k](prev))
        if self.kind is not None:
            x.append(self.kind(kind)[seg])
        cond, prior = terms[:, 0], terms[:, 1]
        feats = torch.stack([cond, prior, cond - prior, torch.log1p(pos.float())], 1)
        g = self.mlp(torch.cat([*x, feats / 4], 1))
        per = -(1 + g[:, 0]) * cond + g[:, 1] * prior + g[:, 2]
        return torch.zeros(pairs, device=per.device, dtype=per.dtype).index_add_(0, seg, per)


def list_loss(scores: torch.Tensor, group: torch.Tensor, target: torch.Tensor, groups: int) -> torch.Tensor:
    """Mean over groups of -log softmax(score)[target] within each group: `group` (B,) its pairs' group index
    (0..groups-1), `target` (B,) bool, one per group that has one (a group without a target adds nothing)."""
    m = torch.full((groups,), -torch.inf, device=scores.device).scatter_reduce(0, group, scores.detach(), "amax")
    z = torch.zeros(groups, device=scores.device).index_add_(0, group, torch.exp(scores - m[group]))
    lse = m + torch.log(z)
    pos = torch.zeros(groups, device=scores.device).index_add_(0, group[target], scores[target])
    has = torch.zeros(groups, dtype=torch.bool, device=scores.device).index_fill_(0, group[target], True)
    return (lse - pos)[has].mean() if has.any() else scores.sum() * 0
