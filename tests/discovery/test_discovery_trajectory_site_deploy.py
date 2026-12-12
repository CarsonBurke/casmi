"""Independent little-endian oracle, including large stars and pointer high bits."""

import io

import numpy as np
import pytest

from scripts.discovery import trajectory_site_deploy_build as pack


def words():
    return np.asarray(
        [
            [0xFFFFFFFF, (0b11111111 << 17) | (6 << 10) | 255],
            [0xFFFFFFFF, (0b100000000 << 17) | (6 << 10) | 255],
            [0xFFFFFFFF, (0b100000000 << 17) | (6 << 10) | 256],
            [0xFFFFFFFF, (0b1100101101 << 17) | (1 << 10) | 310],
            [0, (1 << 10)],
            [0xFFFFFFFF, (0b100000001 << 17) | (6 << 10) | 259],
        ],
        np.uint32,
    )


def oracle(blob, labels):
    codes = np.frombuffer(blob, dtype="<u4").astype(np.int64)
    return labels[codes & 65535] | ((codes & 0xFF0000) << 16) | ((codes >> 24) << 49)


def test_encode_decode():
    source = words()
    out = io.BytesIO()
    enc = pack.Encoder(out)
    enc.append(source[:4])
    enc.append(source[4:])
    assert enc.size == 5
    expected = source.view(np.int64).ravel()
    assert np.array_equal(oracle(out.getvalue(), enc.dictionary), expected)
    wrong = np.frombuffer(out.getvalue(), dtype="<u4").copy()
    wrong[-1] ^= 1 << 16
    with pytest.raises(ValueError, match="lossy"):
        pack._verify(expected, wrong, enc.dictionary)


def test_partial_selection(monkeypatch):
    source = np.tile(words(), (5, 1))
    spans = np.array([[0, 0], [1, 4], [8, 1], [11, 4]], np.int32)
    out = io.BytesIO()
    enc = pack.Encoder(out)
    monkeypatch.setattr(pack, "EDGES", 6)
    enc.selected(source, spans)
    wanted = np.concatenate([source[2 * a : 2 * (a + n)] for a, n in spans])
    assert np.array_equal(oracle(out.getvalue(), enc.dictionary), wanted.view(np.int64).ravel())
