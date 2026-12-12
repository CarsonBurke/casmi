"""Boundary and assignment bytes must roundtrip under exact codebook lookups."""

import numpy as np
import pytest

from scripts.discovery import trajectory_site_hybrid_codec as codec


def test_inventory_addresses():
    rng = np.random.default_rng(193)
    rows = rng.integers(0, 256, (83, 24), np.uint8)
    rows[30:, 5:] = rows[:53, 5:].copy()
    state = codec.Inventory(64)
    native = rows.view(np.int64)
    tokens, size = codec._inventory(native, state.ranks, state.dictionary, 0)
    codec._check_inventory(native, tokens, state.dictionary)
    assert size == 53
    recovered = state.dictionary[tokens >> 40].view(np.uint8)
    recovered[:, :5] = tokens.copy().view(np.uint8).reshape(-1, 8)[:, :5]
    assert np.array_equal(recovered, rows)
    tokens[-1] ^= 1 << 35
    with pytest.raises(ValueError, match="boundary"):
        codec._check_inventory(native, tokens, state.dictionary)


def test_incidence_owner_isolation_and_little_endian():
    data = np.array(
        [
            [29, 18, 17, 1, 187, 149, 105, 234],
            [29, 18, 173, 128, 187, 149, 105, 234],
            [29, 18, 173, 1, 187, 149, 105, 234],
            [29, 18, 173, 1, 187, 149, 105, 233],
        ],
        np.uint8,
    )
    raw = data.view(np.int64).flatten()
    off = np.array([0, 2, 2, 4], np.int32)
    coded, ptr, reference = codec._block(raw, off)
    assert ptr.tolist() == [0, 1, 1, 3]
    r = reference[np.repeat(ptr[:-1], np.diff(off)) + (coded & 65535)].copy().view(np.uint8).reshape(-1, 8)
    r[:, 2:4] = coded.view(np.uint8).reshape(-1, 4)[:, 2:4]
    assert np.array_equal(r, data)
    coded[1] ^= 1
    with pytest.raises(ValueError, match="incidence"):
        codec._check_events(raw, off, coded, ptr, reference)
