"""Chunk and sentinel behavior of the blind-competition K3 loader."""

import numpy as np
import torch

from scripts.discovery import rival_three


def test_streaming():
    raw = np.arange(11, dtype=np.int32)
    extra = np.arange(100, 119, dtype=np.int32)
    cuts = np.array([0, 0, 2, 3, 6, 7, 11, 11], np.int32)
    off = np.array([0, 1, 1, 3, 4, 6, 7, 9, 12], np.int32)
    want = []
    for i in range(len(raw) + 1):
        for j in np.flatnonzero(cuts == i):
            want.extend(extra[off[j] : off[j + 1]])
        if i < len(raw):
            want.append(raw[i])
    want.extend(extra[off[-1] :])
    for size in (1, 3, 7, 12, 20):
        dest = torch.full((len(want),), -1, dtype=torch.int32)
        stream = rival_three._Merge(dest, cuts, off, len(raw))
        for source in (extra, raw):
            stream.cursor = 0
            for k in range(0, len(source), size):
                stream.write(k * 4, source[k : k + size].view(np.uint8))
            stream.extend = False
        stream.finish()
        np.testing.assert_array_equal(dest.numpy(), want)
