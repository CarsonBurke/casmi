import numpy as np
import pytest

from scripts.discovery.observed_bank_codec import TILE, WIDTH, _restore, decode, encode


def test_presence_roundtrip_dense_sparse_random_and_terminal():
    b = np.zeros((13, WIDTH), dtype=np.uint8)
    b[0, 0] = 1
    b[1, -1] = 128
    b[2].fill(255)
    b[3, [15, 31, 47]] = [64, 64, 128]
    b[4:12] = np.random.default_rng(1).integers(0, 256, size=(8, WIDTH), dtype=np.uint8)
    wire, raw = encode(b)
    np.testing.assert_array_equal(decode(wire, raw, len(b)), b)


@pytest.mark.parametrize("bad", ([1], [128], [128, 0, 0], [0, 0], [129, 72, 0], [255, 255, 0]))
def test_bad_presence_gaps(bad):
    assert not _restore(np.array(bad, np.uint8), np.zeros((1, WIDTH), np.uint8))


@pytest.mark.parametrize("rows", (0, -1, TILE + 1))
def test_bad_sizes(rows):
    with pytest.raises(ValueError, match="size"):
        decode(b"", 1, rows)
