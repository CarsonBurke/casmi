"""Pack complete acquisitions by owner, with one upload for both treatments."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse.scan_pair import WIDTH
from scripts.discovery.refit_model_data import require


class Rows:
    """Keep scans resident and materialize marginal moments once per release."""

    def __init__(self, x, owners, device, *, width=WIDTH):
        n = len(owners)
        offsets = x.owner_offsets
        ptr = x.indptr
        require(
            n > 0
            and np.array_equal(x.owners, owners)
            and offsets.shape == (n + 1,)
            and offsets[0] == 0
            and np.all(np.diff(offsets) > 0)
            and ptr.shape == (offsets[-1] + 1,)
            and ptr[0] == 0
            and ptr[-1] == len(x.indices) == len(x.values)
            and np.all(np.diff(ptr) > 0),
            "incomplete or reordered owners or scans",
        )
        self.offsets = torch.tensor(offsets, device=device, dtype=torch.long)
        self.count = self.offsets.diff()
        self.scans = torch.zeros((int(offsets[-1]), width), device=device, dtype=torch.float32)
        # Bound host working memory even for a large memory-mapped role.
        for a in range(0, len(self.scans), 8192):
            b = min(a + 8192, len(self.scans))
            sl = slice(ptr[a], ptr[b])
            col, val = x.indices[sl], x.values[sl]
            require(
                col.min() >= 0 and col.max() < width and np.isfinite(val).all() and val.min() > 0,
                "invalid ion values or bins",
            )
            boundary = ptr[a + 1 : b] - ptr[a] - 1
            inc = col[1:] > col[:-1]
            inc[boundary] = True
            require(inc.all(), "duplicate or unordered ion bins")
            lengths = torch.tensor(np.diff(ptr[a : b + 1]), device=device, dtype=torch.long)
            row = torch.repeat_interleave(lengths, output_size=len(col))
            index = torch.tensor(col, device=device, dtype=torch.long)
            self.scans[a:b][row, index] = torch.tensor(val, device=device, dtype=torch.float32)
        self.mean = self.scans.new_empty((n, width))
        self.var = torch.empty_like(self.mean)
        for a in range(0, n, 1024):
            b = min(a + 1024, n)
            tile = self.scans[offsets[a] : offsets[b]]
            ends = self.offsets[a : b + 1] - offsets[a].item()
            self.mean[a:b] = torch.segment_reduce(tile, "mean", offsets=ends, unsafe=True)
            second = torch.segment_reduce(tile.square(), "mean", offsets=ends, unsafe=True)
            self.var[a:b] = (second - self.mean[a:b].square()).clamp_min_(0)

    def batch(self, ids, capacity=None, *, arm="paired"):
        """Compact scans for a preverified graph capacity, or exact dynamic length."""
        if arm == "diagonal":
            return self.mean[ids], self.var[ids]
        if arm != "paired":
            raise ValueError("unknown scan arm")
        lengths = self.count[ids]
        ends = lengths.cumsum(0)
        if capacity is None:
            capacity = int(ends[-1])
        elif ids.is_cuda:
            torch._assert_async(ends[-1] <= capacity, "insufficient scan capacity")
        elif int(ends[-1]) > capacity:
            raise ValueError("insufficient scan capacity")
        ptr = torch.cat((ends.new_zeros(1), ends, ends.new_full((1,), capacity)))
        # Right-sided search sends spare rows to the disposable final segment.
        pos = torch.arange(capacity, device=ids.device)
        dst = torch.searchsorted(ends, pos, right=True)
        starts = torch.cat((self.offsets[ids], ends[-1:]))
        source = starts[dst] + pos - ptr[dst]
        # Pad from scan zero. It is never included in the returned owner sums.
        source = source.masked_fill(dst == len(ids), 0)
        return self.scans[source], ptr
