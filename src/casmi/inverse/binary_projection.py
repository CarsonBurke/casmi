"""Project one binary descriptor matrix into independently trained molecular encoders."""

from __future__ import annotations

import torch
from torch.nn import functional as F


class BinaryStems:
    """Concatenation only along the output coordinates of compatible first layers.

    The optional split path is numerical research. For a bit input only the
    weights need a second term. Its power-of-two scale protects subnormals.
    """

    def __init__(self, stems, *, diagnostics=False):
        if not stems or any(m.training for m in stems):
            raise ValueError("frozen inference towers only")
        self.bias = torch.cat([m[0].bias for m in stems])
        self.weight = torch.cat([m[0].weight for m in stems])
        self.width = stems[0][0].out_features
        self.tail = tuple(m[1:] for m in stems)
        if self.bias.numel() != self.width * len(stems) or any(
            m[0].out_features != self.width for m in stems
        ):
            raise ValueError("mismatched molecular towers")
        if diagnostics:
            high = self.weight.half()
            low = ((self.weight - high.float()) * 2048).half()
            self.pair = torch.cat([high, low])

    def affine(self, bits, *, split=False):
        if not split:
            return F.linear(bits, self.weight, self.bias)
        hi, lo = torch.mm(bits.half(), self.pair.T, out_dtype=torch.float32).chunk(2, dim=1)
        return hi.add(lo, alpha=1 / 2048).add_(self.bias)

    def score(self, query, bits, counts, *, split=False):
        """The operator consuming a query sees exactly one assigned encoder."""
        if len(counts) != len(self.tail) or sum(counts) != len(query):
            raise ValueError("misassigned routes")
        code = bits.new_empty((len(bits), query.shape[1]))
        fixed = bits.shape[1]
        F.normalize(bits, dim=1, out=code[:, :fixed])
        hidden = self.affine(bits, split=split)
        logits = query.new_empty((len(query), len(bits)))
        left = 0
        for n, block, model in zip(counts, hidden.split(self.width, dim=1), self.tail, strict=True):
            if n:
                sl = slice(left, left + n)
                F.normalize(model(block), dim=1, out=code[:, fixed:])
                torch.mm(query[sl], code.T, out=logits[sl])
                left += n
        return logits
