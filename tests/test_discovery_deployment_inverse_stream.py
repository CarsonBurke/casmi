import hashlib

import numpy as np
import pytest

from scripts.discovery import deployment_inverse_stream as stream
from scripts.discovery import observed_bank


def test_exhaustive_msb_positions_and_sparse_truncation():
    x = np.zeros((9, stream.WIDTH), np.uint8)
    x[0, 13] = 192
    x[2, :] = np.arange(stream.WIDTH, dtype=np.uint8)
    x[3, -1] = 128
    x[8, 1::2] = 217
    payload, n = observed_bank.codec.encode(x)
    meta = observed_bank.Index(
        None,
        np.array([0, len(payload)]),
        np.array([n]),
        np.frombuffer(hashlib.sha256(payload).digest(), np.uint8)[None],
        "test",
        len(x),
    )
    use = np.array([0, 1, 3, 8], np.int32)
    assert stream.windows(meta, use) == [(0, 0, 4)]
    buf = np.zeros_like(x)
    stream.decode(meta, 0, payload, use, buf[:4], reference=True)
    assert np.array_equal(buf[:4], x[use])
    with pytest.raises(ValueError, match="positions"):
        stream.decode(meta, 0, payload, use[::-1].copy(), buf[:4])
    with pytest.raises(ValueError, match="compressed"):
        stream.decode(meta, 0, payload[:-1], use, buf[:4])


def test_tile_and_block_boundaries():
    x = np.array([0, stream.TILE - 1, 3 * stream.TILE + 1], np.int32)
    meta = observed_bank.Index(None, np.arange(5), None, None, "test", 3 * stream.TILE + 2)
    assert stream.windows(meta, x) == [(0, 0, 2), (3, 2, 3)]
    with pytest.raises(ValueError, match="unordered"):
        stream.windows(meta, x[::-1])
