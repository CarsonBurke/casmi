"""A lossless, one-word resident encoding of each native directed edge.

Decode only the selected mini-batch. The regular scatter, feature expansion,
path geometry and model operate on the exact original words.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from casmi.inverse import trajectory_site
from casmi.inverse import trajectory_site_pack as native


@triton.jit
def _expand(TABLE, START, CODES, LABELS, OUT, BAD, N, S, VOCAB, B: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(TABLE + row * 6 + 1)
    if n:
        source = tl.load(TABLE + row * 6)
        dest = tl.load(START + row) + tl.load(START + row + S) + tl.load(START + row + 2 * S)
        if dest + n > N:
            tl.atomic_or(BAD, 1, sem="relaxed")
            # Subsequent kernels must never read an overrun before the
            # enclosing graph's overflow flag can be observed on the host.
            tl.store(TABLE + row * 6 + 1, 0)
        else:
            for j in tl.range(0, 2 * n, B):
                edge = j + tl.arange(0, B)
                live = edge < 2 * n
                code = tl.load(CODES + 2 * source + edge, live, 0)
                idx = code & 65535
                valid = live & (idx < VOCAB)
                if tl.max((live & ~valid).to(tl.int32), 0):
                    tl.atomic_or(BAD, 1, sem="relaxed")
                base = tl.load(LABELS + idx, valid, 0)
                first = ((code >> 16) & 255).to(tl.int64)
                other = ((code >> 24) & 255).to(tl.int64)
                word = base | (first << 32) | (other << 49)
                tl.store(OUT + 2 * dest + edge, word, live)
            tl.store(TABLE + row * 6, dest)


class Store:
    def __init__(self, index, words, labels, span, degree, one, two):
        device = words.device
        if not (
            0 < degree <= 127
            and index.shape == (len(one) - 1, 3)
            and len(one) == len(two)
            and index.dtype == one.dtype == two.dtype == words.dtype == torch.int32
            and labels.dtype == torch.int64
            and 0 < len(labels) <= 65536
            and span.dtype == torch.int16
            and words.numel() % 2 == 0
            and all(x.ndim == 1 for x in (words, labels, span, one, two))
            and all(x.device == device and x.is_contiguous() for x in (index, words, labels, span, one, two))
        ):
            raise ValueError("invalid compressed native layout")
        c = one.diff()
        r = two.diff()
        other = index[:, 1] - c - r
        if (
            not (
                (other >= 0)
                & (index[:, 0] >= 0)
                & (index[:, 0] + index[:, 1] <= len(words) // 2)
                & (index[:, 2] >= 0)
                & (index[:, 2] + c * (c - 1) // 2 <= len(span))
            )
            .all()
            .item()
        ):
            raise ValueError("inconsistent compressed native offsets")
        self.metadata = torch.cat((index, c[:, None], r[:, None], other[:, None]), 1)
        self.words = words
        self.labels = labels
        self.span = span
        self.degree = degree
        self.extra = None

    def schedule(self, draws, order):
        if draws.dtype != torch.int32 or draws.device != self.words.device:
            raise ValueError("wrong deployment drawing order")
        excess = self.metadata[:, 5][draws].sum(1, dtype=torch.int32)
        rows = torch.as_tensor(order, device=draws.device)
        count = excess[rows].sum(-1).max().item()
        self.extra = ((count + 127) // 128) * 128

    def batch(self, draws, c, r, pair):
        if self.extra is None:
            raise ValueError("missing deployment schedule")
        device = draws.device
        table = self.metadata.index_select(0, draws.flatten())
        sizes = table[:, 3:].t().contiguous()
        start = sizes.cumsum(1, dtype=torch.int32) - sizes
        n = 2 * (c + r + self.extra)
        width = max(1, self.degree - 1)
        chemistry = torch.empty((n, 32), dtype=torch.bfloat16, device=device)
        incoming = torch.full((width, n), -1, dtype=torch.int32, device=device)
        labels = torch.zeros(n, dtype=torch.int32, device=device)
        features = torch.empty((len(pair.hit), 16), dtype=torch.bfloat16, device=device)
        words = torch.empty(n, dtype=torch.int64, device=device)
        error = torch.zeros((), dtype=torch.int32, device=device)
        with torch.cuda.device(device):
            _expand[(len(table),)](
                table,
                start,
                self.words,
                self.labels,
                words,
                error,
                n // 2,
                len(table),
                len(self.labels),
                64,
                num_warps=2,
            )
            native._scatter[(len(table),)](
                table, start, words, labels, incoming, error, n, len(table), c, r, width, 64, num_warps=2
            )
            if n:
                native._chemistry[(triton.cdiv(n, 128),)](labels, chemistry, n, 128)
            if len(pair.hit):
                native._segments[(triton.cdiv(len(pair.hit), 128),)](
                    pair.candidate,
                    pair.link,
                    pair.hit_live,
                    table,
                    start,
                    self.span,
                    features,
                    error,
                    len(pair.hit),
                    128,
                )
        return trajectory_site.Graph(chemistry, incoming, features, error != 0)
