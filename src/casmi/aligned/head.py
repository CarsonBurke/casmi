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
        ids = cls._targets(off, sp_tok, sp_off, spelling)
        return cls(torch.from_numpy(ids).to(device), torch.from_numpy(np.nan_to_num(tok.astype(np.float32))).to(device),
                   torch.from_numpy(off.astype(np.int64)).to(device))

    @classmethod
    def from_spellings(cls, sp_tok: np.ndarray, sp_off: np.ndarray, spelling: np.ndarray,
                       device: torch.device | str = "cpu") -> PairTable:
        """Build writer-free inputs from the candidate spelling store alone."""
        off = np.r_[0, (np.diff(sp_off)[spelling] - 1).cumsum(dtype=np.int64)]
        ids = cls._targets(off, sp_tok, sp_off, spelling)
        terms = torch.zeros((1, 2), device=device).expand(len(ids), 2)
        return cls(torch.from_numpy(ids).to(device), terms, torch.from_numpy(off).to(device))

    @staticmethod
    def _targets(off: np.ndarray, sp_tok: np.ndarray, sp_off: np.ndarray, spelling: np.ndarray) -> np.ndarray:
        lengths = np.diff(off)
        assert (np.diff(sp_off)[spelling] - 1 == lengths).all(), "a pair's spelling and its read disagree in length"
        start = np.repeat(sp_off[spelling] + 1 - off[:-1], lengths) + np.arange(off[-1])
        return np.asarray(sp_tok[start], np.int64)

    @property
    def pairs(self) -> int:
        return len(self.off) - 1

    def gather(self, pairs: torch.Tensor, *, targets: int | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The targets of `pairs` (B,): token ids, terms, each target's pair index in the batch (0..B-1) and its
        position from the spelling's start. A known target count avoids reading the shape back from the device."""
        a, b = self.off[pairs], self.off[pairs + 1]
        n = b - a
        if targets is None:
            targets = int(n.sum())
        seg = torch.repeat_interleave(torch.arange(len(pairs), device=pairs.device), n, output_size=targets)
        first = torch.cumsum(n, 0) - n
        pos = torch.arange(targets, device=pairs.device) - first[seg]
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

    def tokens(self, tokens: torch.Tensor, terms: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor,
               kind: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Per target: its additive score term and its hidden state (targets, hidden)."""
        x = [self.embed[0](tokens)]
        for k in range(1, self.context + 1):
            prev = torch.where(pos >= k, torch.roll(tokens, k), torch.full_like(tokens, self.start))
            x.append(self.embed[k](prev))
        if self.kind is not None:
            x.append(self.kind(kind)[seg])
        cond, prior = terms[:, 0], terms[:, 1]
        feats = torch.stack([cond, prior, cond - prior, torch.log1p(pos.float())], 1)
        h = self.mlp[1](self.mlp[0](torch.cat([*x, feats / 4], 1)))
        g = self.mlp[2](h)
        return -(1 + g[:, 0]) * cond + g[:, 1] * prior + g[:, 2], h

    def forward(self, tokens: torch.Tensor, terms: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor,
                pairs: int, kind: torch.Tensor | None = None) -> torch.Tensor:
        """Per pair score (pairs,), from its flat targets (and with `kinds`, each pair's class (pairs,))."""
        per, _ = self.tokens(tokens, terms, seg, pos, kind)
        return torch.zeros(pairs, device=per.device, dtype=per.dtype).index_add_(0, seg, per)


class Channel(nn.Module):
    """An evidence input of the judge (the common hook for explanation, library-analog, centred-f0 ... reads): given
    the batch's pairs (their row ids in the pair table, in batch order, on any device) and each pair's pooled token hidden state
    (pairs, hidden), it returns (pairs, `width`) features in the same order. A channel with nothing for a pair
    returns zeros there and says so in one of its own columns (a mask), so absence is an input, not a zero."""

    width: int

    def forward(self, ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TableChannel(Channel):
    """Fixed per-pair features (rows of the pair table, (P, F) with NaN where absent), plus a present flag."""

    def __init__(self, features: np.ndarray):
        super().__init__()
        present = np.isfinite(features).all(1, keepdims=True)
        x = np.where(present, np.nan_to_num(features), 0.0)
        self.register_buffer("x", torch.from_numpy(np.concatenate([x, present], 1).astype(np.float32)), persistent=False)
        self.width = self.x.shape[1]

    @classmethod
    def of(cls, path, keys) -> TableChannel:
        """From a parquet of (qid, drawing_id, feature columns...) keyed like the pair table `keys` (qid, drawing_id
        in table order): a pair the file lacks is absent."""
        import polars as pl

        return cls.of_frame(pl.read_parquet(path), keys)

    @classmethod
    def of_frame(cls, t, keys) -> TableChannel:
        cols = [c for c in t.columns if c not in ("qid", "drawing_id")]
        x = keys.select("qid", "drawing_id").join(t, on=["qid", "drawing_id"], how="left", maintain_order="left")
        return cls(x.select(cols).to_numpy().astype(np.float64))

    def forward(self, ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return self.x[ids.to(self.x.device)]


class Judge(nn.Module):
    """The listwise judge: `TokenHead`'s per-token score, plus a correction read from the whole list. Each candidate
    is pooled from its tokens' hidden states (mean) and its summed terms, with the `channels`' features (`Channel`:
    the plug-in for other evidence); a transformer then lets every candidate of a list attend to the others (no
    order: a list is a set), and a zero-initialised output adds its correction. At initialisation the judge is the
    token head, so the list stage starts as the identity.

    `writer_free`: every c2-derived term is masked (per-token cond and prior read as 0, so no sum, no base read and
    no q residual): the score is the spelling's token structure plus the channels' evidence. The mode that scores
    c2's own proposals, whose q overrates them on their own spectrum."""

    def __init__(self, vocab: int, kinds: int = 0, channels: list[Channel] = (), d: int = 96, layers: int = 2,
                 heads: int = 4, hidden: int = 128, writer_free: bool = False):
        super().__init__()
        self.writer_free = writer_free
        self.head = TokenHead(vocab, hidden=hidden, kinds=kinds)
        self.channels = nn.ModuleList(channels)
        self.pool = nn.Linear(hidden + 4 + sum(c.width for c in channels), d)
        block = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.lists = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tokens: torch.Tensor, terms: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, pairs: int,
                group: torch.Tensor, kind: torch.Tensor | None = None, ids: torch.Tensor | None = None,
                *, list_shape: tuple[int, int] | None = None) -> torch.Tensor:
        """Per pair score (pairs,): `group` (pairs,) each pair's list, non-decreasing (a batch is lists back to back);
        `ids` the pairs' rows in the table (what channels read; needed when there are channels; may stay on the host,
        so a channel that gathers host-side evidence needs no device sync). `list_shape`, if supplied by the host
        batching loop, is (number of lists, maximum list length)."""
        if self.writer_free:
            terms = torch.zeros_like(terms)
        per, h = self.head.tokens(tokens, terms, seg, pos, kind)
        zeros = torch.zeros(pairs, device=per.device, dtype=per.dtype)
        base = zeros.index_add(0, seg, per)
        n = torch.zeros(pairs, device=h.device).index_add_(0, seg, torch.ones_like(per)).clamp(min=1)
        mean = torch.zeros(pairs, h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, seg, h) / n[:, None]
        sums = torch.zeros(pairs, 2, device=h.device).index_add_(0, seg, terms)
        x = [mean, sums / 32, torch.log(n)[:, None], base[:, None].detach() / 32]
        x.extend(c(ids, mean) for c in self.channels)
        x = self.pool(torch.cat(x, 1))
        # lists padded to the longest in the batch
        groups = (int(group[-1]) + 1 if pairs else 0) if list_shape is None else list_shape[0]
        size = torch.zeros(groups, dtype=torch.long, device=x.device).index_add_(0, group, torch.ones_like(group))
        first = torch.cumsum(size, 0) - size
        slot = torch.arange(pairs, device=x.device) - first[group]
        width = int(size.max()) if list_shape is None else list_shape[1]
        padded = x.new_zeros(groups, width, x.shape[1])
        padded[group, slot] = x
        empty = torch.arange(width, device=x.device)[None] >= size[:, None]
        y = self.lists(padded, src_key_padding_mask=empty)
        return base + self.out(y[group, slot])[:, 0]


def list_loss(scores: torch.Tensor, group: torch.Tensor, target: torch.Tensor, groups: int) -> torch.Tensor:
    """Mean over groups of -log softmax(score)[target] within each group: `group` (B,) its pairs' group index
    (0..groups-1), `target` (B,) bool, one per group that has one (a group without a target adds nothing)."""
    m = torch.full((groups,), -torch.inf, device=scores.device).scatter_reduce(0, group, scores.detach(), "amax")
    z = torch.zeros(groups, device=scores.device).index_add_(0, group, torch.exp(scores - m[group]))
    lse = m + torch.log(z)
    pos = torch.zeros(groups, device=scores.device).index_add_(0, group[target], scores[target])
    has = torch.zeros(groups, dtype=torch.bool, device=scores.device).index_fill_(0, group[target], True)
    return (lse - pos)[has].mean() if has.any() else scores.sum() * 0
