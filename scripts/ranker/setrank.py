"""The set ranker: a listwise neural learner for stage 2, the lab's second learner beside LightGBM (`lab.Arm.learner`).

LightGBM's lambdarank scores each row on its own, through hand-made query-relative features (gap to the query's best,
percentile, the formula's best, ...). This learner reads a query's whole shortlist at once: each candidate's features
are embedded, a few transformer blocks attend across the query's candidates (with learned per-head biases for pairs
that share a molecular formula or a metric key), and a head scores every candidate. It trains on the same rows,
weights, copies and folds as the GBDT arms, with the metric's own list structure as the loss:

  loss_q = w_q * (logsumexp over keys - logsumexp over the query's true keys) of the key scores,
  key score = max over the key's drawings

(the issued list and the scorer read one slot per metric key at its best drawing, `objectives.py`; a key is true if
any drawing is). That is the listwise softmax cross-entropy over keys, a smooth surrogate of the truth's reciprocal
rank at the top.

Features (`Encoder`): each feature's empirical CDF over the fold's training rows (`quantiles` points; label-free), then
a piecewise-linear encoding of that value into `bins` uniform bins (Gorishniy et al. 2022, PLE) and a per-feature
linear map to `emb` dims; a missing value is a learned per-feature vector. The encoding is invariant to any monotone
transform of a feature, as the trees' binning is.

Everything lives on the GPU: the encoded matrices (fp16), the padded list index, the model (bf16 autocast) and the
optimiser (fused AdamW). Lists are padded to one size (`LIST`, the shortlist's cap), so every step has one shape and
compiles once.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

LIST = 500  # the stage-2 shortlist's cap: every list is padded to it
LADDER = (5, 10, 15, 20, 30, 40, 60, 80, 120)  # epochs at which the out-of-fold scores are kept


@dataclass(frozen=True)
class Net:
    """The set ranker's hyperparameters (fixed before any read; `lab.ARMS` names the variants)."""
    epochs: int = 40
    d: int = 128  # row and attention width
    emb: int = 8  # per-feature embedding width
    bins: int = 32  # piecewise-linear bins per feature (uniform in the feature's CDF)
    quantiles: int = 1024  # CDF points per feature, from the fold's training rows
    layers: int = 2  # transformer blocks across the list (0: a row-wise MLP ranker, the attention's control)
    heads: int = 4
    ffn: int = 4  # FFN width multiple
    dropout: float = 0.1
    # training-list augmentation (`augment`): each list sees each feature as missing with probability `feature_drop`,
    # and keeps a share of its rivals drawn uniformly from [`rivals_min`, 1] (its true drawings always kept)
    feature_drop: float = 0.0
    rivals_min: float = 1.0
    lr: float = 1e-3
    wd: float = 0.05  # AdamW's decoupled weight decay, on the linear layers' weights (`decay_groups`)
    batch: int = 16  # lists per step, drawn in proportion to their weight
    warmup: float = 0.05  # share of steps with a linear warmup; cosine to zero after
    seed: int = 0


# ---------------------------------------------------------------------------------------------------- features


class Encoder:
    """Per feature, `quantiles` points of its empirical distribution over a sample of rows (NaN ignored); `encode`
    maps a value to its CDF position in [0, 1] (the share of points below it), NaN to NaN."""

    def __init__(self, sample: torch.Tensor, quantiles: int):
        x = sample.float().sort(dim=0).values  # NaN sorts last
        n = (~torch.isnan(x)).sum(0)  # per feature
        pos = (torch.linspace(0, 1, quantiles, device=x.device)[:, None] * (n - 1).clamp(min=0)).round().long()
        self.edges = x.gather(0, pos).T.contiguous()  # (features, quantiles); a feature never present: NaN edges
        self.edges = torch.nan_to_num(self.edges, nan=float("inf"))
        self.q = quantiles

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(rows, features) float32 -> fp16 CDF positions, NaN kept."""
        u = torch.searchsorted(self.edges, x.T.contiguous(), right=False).T.to(torch.float32) / self.q
        return torch.where(torch.isnan(x), torch.nan, u).to(torch.float16)


def encode_rows(enc: Encoder, x: np.ndarray, device: torch.device, chunk: int = 1 << 17) -> torch.Tensor:
    """`x` (rows, features; a NumPy array or memmap) encoded on the device, streamed in chunks."""
    out = torch.empty((len(x), x.shape[1]), dtype=torch.float16, device=device)
    for s in range(0, len(x), chunk):
        out[s:s + chunk] = enc.encode(torch.from_numpy(np.ascontiguousarray(x[s:s + chunk], np.float32)).to(device))
    return out


# ---------------------------------------------------------------------------------------------------- lists


@dataclass
class Lists:
    """Padded lists over the rows of a matrix: `index` (lists, LIST) row numbers (-1: padding); per slot the list's
    dense formula code and key code (padding: -1), and whether the slot's key is true; per list its weight."""
    index: torch.Tensor
    formula: torch.Tensor
    key: torch.Tensor
    pos: torch.Tensor
    weight: torch.Tensor

    def __len__(self) -> int:
        return len(self.index)

    def take(self, sel: torch.Tensor) -> Lists:
        return Lists(self.index[sel], self.formula[sel], self.key[sel], self.pos[sel], self.weight[sel])


def build_lists(list_id: np.ndarray, formula: np.ndarray, key: np.ndarray, label: np.ndarray, weight: np.ndarray,
                device: torch.device) -> Lists:
    """Lists from per-row arrays over a matrix's rows (in matrix order): `list_id` (rows of a list contiguous), the
    row's formula and metric key (b"" or None: a key of its own), its label and its list's weight. A key is true when
    any of its drawings is (the metric scores keys)."""
    n = len(list_id)
    assert n and (np.diff(list_id) >= 0).all(), "rows of a list must be contiguous"
    own = np.char.add(b"#", np.arange(n).astype("S12"))
    k = np.asarray(key, dtype="S16")
    k = np.where(k == b"", own, k)
    t = pl.DataFrame({"l": list_id, "f": np.asarray(formula, dtype=object).astype(str), "k": k,
                      "y": label.astype(bool)}).with_columns(
        f=pl.col("f").rank("dense").over("l") - 1, k=pl.col("k").rank("dense").over("l") - 1)
    t = t.with_columns(pos=pl.col("y").any().over("l", "k"))
    starts = np.flatnonzero(np.r_[True, list_id[1:] != list_id[:-1]])
    sizes = np.diff(np.r_[starts, n])
    assert sizes.max() <= LIST, f"a list has {sizes.max()} rows, more than {LIST}"
    slot = np.arange(n) - np.repeat(starts, sizes)
    li = np.repeat(np.arange(len(starts)), sizes)

    def pad(v: np.ndarray, fill, dtype) -> torch.Tensor:
        out = np.full((len(starts), LIST), fill, dtype=dtype)
        out[li, slot] = v
        return torch.from_numpy(out).to(device)

    return Lists(pad(np.arange(n), -1, np.int64), pad(t["f"].to_numpy(), -1, np.int16),
                 pad(t["k"].to_numpy(), -1, np.int16), pad(t["pos"].to_numpy(), False, np.bool_),
                 torch.from_numpy(weight[starts].astype(np.float32)).to(device))


# ---------------------------------------------------------------------------------------------------- model


class Block(nn.Module):
    """Pre-norm transformer block across a list, with per-head additive biases for same-formula and same-key pairs."""

    def __init__(self, d: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.pair = nn.Parameter(torch.zeros(2, heads))  # (same formula, same key) per head
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, h: torch.Tensor, same_f: torch.Tensor, same_k: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        b, n, d = h.shape
        q, k, v = self.qkv(self.n1(h)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        bias = (same_f[:, None] * self.pair[0, :, None, None] + same_k[:, None] * self.pair[1, :, None, None])
        bias = bias.masked_fill(pad[:, None, None, :], float("-inf")).to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        h = h + self.drop(self.out(a.transpose(1, 2).reshape(b, n, d)))
        return h + self.drop(self.ff(self.n2(h)))


class SetRanker(nn.Module):
    def __init__(self, features: int, net: Net):
        super().__init__()
        self.bins = net.bins
        self.w = nn.Parameter(torch.randn(features, net.bins, net.emb) / math.sqrt(net.bins))
        self.b = nn.Parameter(torch.zeros(features, net.emb))
        self.missing = nn.Parameter(torch.zeros(features, net.emb))
        self.row = nn.Sequential(nn.Linear(features * net.emb, net.d), nn.GELU(), nn.Dropout(net.dropout),
                                 nn.Linear(net.d, net.d))
        self.blocks = nn.ModuleList(Block(net.d, net.heads, net.ffn, net.dropout) for _ in range(net.layers))
        self.head = nn.Sequential(nn.LayerNorm(net.d), nn.Linear(net.d, 1))
        self.register_buffer("steps", torch.arange(net.bins, dtype=torch.float32), persistent=False)

    def forward(self, u: torch.Tensor, formula: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """u (lists, LIST, features) CDF positions (NaN missing; padding rows anything), the slots' formula and key
        codes (-1 padding) -> (lists, LIST) scores (padding -inf)."""
        b, n, f = u.shape
        miss = torch.isnan(u)
        phi = (torch.nan_to_num(u.float(), nan=0.0)[..., None] * self.bins - self.steps).clamp(0, 1)
        e = torch.einsum("bnfk,fke->bnfe", phi.to(self.w.dtype), self.w) + self.b
        e = torch.where(miss[..., None], self.missing, e)
        h = self.row(e.reshape(b, n, -1))
        pad = formula < 0
        if self.blocks:
            same_f = (formula[:, :, None] == formula[:, None, :]).to(h.dtype)
            same_k = (key[:, :, None] == key[:, None, :]).to(h.dtype)
            for blk in self.blocks:
                h = blk(h, same_f, same_k, pad)
        with torch.autocast(u.device.type, enabled=False):  # scores in fp32: bf16 would tie close rivals
            return self.head(h.float()).squeeze(-1).masked_fill(pad, float("-inf"))


def key_scores(s: torch.Tensor, key: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per list and key code, the key's best drawing's score (absent codes -inf) and whether the key is true (`s`
    (lists, LIST), padding -inf; `key` dense per list, padding -1; `pos` per slot, the key's truth)."""
    k = key.long().clamp(min=0)
    ks = torch.full_like(s, float("-inf")).scatter_reduce(1, k, s, "amax", include_self=True)
    kp = torch.zeros_like(s).scatter_reduce(1, k, (pos & (key >= 0)).float(), "amax", include_self=True) > 0
    return ks, kp


def key_softmax_loss(s: torch.Tensor, key: torch.Tensor, pos: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The mean over lists of weight x -log P(a true key), P the softmax over the list's keys of their `key_scores`."""
    ks, kp = key_scores(s, key, pos)
    loss = torch.logsumexp(ks, 1) - torch.logsumexp(ks.masked_fill(~kp, float("-inf")), 1)
    return (weight * loss).mean()


def key_rr(s: torch.Tensor, key: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Per list, the reciprocal rank of its best true key among its keys (ties against it count as ahead)."""
    ks, kp = key_scores(s, key, pos)
    best = ks.masked_fill(~kp, float("-inf")).amax(1, keepdim=True)
    return 1.0 / ((ks >= best) & ~kp).sum(1).add(1).float()


# ---------------------------------------------------------------------------------------------------- training


def augment(u: torch.Tensor, formula: torch.Tensor, key: torch.Tensor, pos: torch.Tensor, feature_drop: float,
            rivals_min: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A training batch's lists made new each time they are drawn: per list, each feature read as missing with
    probability `feature_drop` (the whole feature, as if the list's evidence lacked it: the tree's column sampling,
    per list), and each rival slot kept with a probability drawn per list from [`rivals_min`, 1] (a dropped slot is
    padding to the model and the loss; true drawings are always kept). Shapes stay static."""
    b, n, f = u.shape
    if feature_drop > 0:
        u = torch.where(torch.rand(b, 1, f, device=u.device) < feature_drop, torch.nan, u)
    if rivals_min < 1:
        keep = torch.rand(b, 1, device=u.device) * (1 - rivals_min) + rivals_min
        drop = (torch.rand(b, n, device=u.device) >= keep) & ~pos
        formula, key = formula.masked_fill(drop, -1), key.masked_fill(drop, -1)
    return u, formula, key


def decay_groups(model: nn.Module, wd: float) -> list[dict]:
    """AdamW groups: decay on the linear layers' weights; none on the feature embeddings, missing vectors, pair
    biases, norms and biases."""
    decay = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    params = list(model.parameters())
    return [{"params": [p for p in params if id(p) in decay], "weight_decay": wd},
            {"params": [p for p in params if id(p) not in decay], "weight_decay": 0.0}]


def gather(u: torch.Tensor, lists: Lists) -> torch.Tensor:
    return u[lists.index.clamp(min=0)]


def train_fold(net: Net, u_train: torch.Tensor, train: Lists, u_score: torch.Tensor, score: Lists,
               ladder: list[int], progress=print, compile: bool = True) -> tuple[np.ndarray, nn.Module]:
    """A model trained on `train` (lists over `u_train`'s rows); the scores of `score`'s lists (over `u_score`) at
    each epoch of `ladder`, (len(ladder), lists, LIST) (padding NaN). The lab trains on CUDA, compiled; `compile`
    False and a CPU device are for the unit tests' small fixtures."""
    dev = u_train.device
    cuda = dev.type == "cuda"
    torch.manual_seed(net.seed)
    model = SetRanker(u_train.shape[1], net).to(dev)
    opt = torch.optim.AdamW(decay_groups(model, net.wd), lr=net.lr, betas=(0.9, 0.98), fused=cuda)
    keep = torch.nonzero(train.pos.any(1) & (train.weight > 0)).squeeze(1)  # a list without a true key: no signal
    train = train.take(keep)
    # lists are drawn in proportion to their weight (with replacement) and the loss is unweighted: the weighted
    # objective's expectation at a fraction of its gradient variance (a few lists hold much of the weight)
    draw = train.weight / train.weight.sum()
    ones = torch.ones(net.batch, device=dev)
    per_epoch = len(train) // net.batch
    total = per_epoch * net.epochs
    warm = max(1, int(net.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, i - warm) / max(1, total - warm)))))

    def objective(u, formula, key, pos, weight):
        u, formula, key = augment(u, formula, key, pos, net.feature_drop, net.rivals_min)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            s = model(u, formula, key)
        return key_softmax_loss(s, key, pos, weight)

    if compile:
        objective = torch.compile(objective, dynamic=False)

    def scores(u: torch.Tensor, lists: Lists) -> torch.Tensor:
        model.eval()
        out = torch.empty((len(lists), LIST), device=dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            for s in range(0, len(lists), 64):
                part = lists.take(torch.arange(s, min(s + 64, len(lists)), device=dev))
                out[s:s + len(part)] = model(gather(u, part), part.formula, part.key)
        model.train()
        return out

    gen = torch.Generator(device=dev).manual_seed(net.seed)
    kept, t0, losses = [], time.time(), torch.zeros((), device=dev)
    for epoch in range(1, net.epochs + 1):
        order = torch.multinomial(draw, per_epoch * net.batch, replacement=True, generator=gen).view(per_epoch, net.batch)
        losses.zero_()
        for i in range(per_epoch):
            b = train.take(order[i])
            loss = objective(gather(u_train, b), b.formula, b.key, b.pos, ones)
            loss.backward()
            losses += loss.detach()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if epoch in ladder:
            held = scores(u_score, score)
            kept.append(torch.where(score.index >= 0, held, torch.nan).cpu().numpy())
            # the fit to the training lists (weighted mean RR over keys): a diagnostic, never a read or a selection
            fit = (key_rr(scores(u_train, train), train.key, train.pos) * draw).sum().item()
            progress(f"epoch {epoch}: train loss {losses.item() / per_epoch:.4f}, train RR {fit:.3f} "
                     f"({time.time() - t0:.0f}s)")
    return np.stack(kept), model


def describe(net: Net) -> dict:
    return asdict(net)
