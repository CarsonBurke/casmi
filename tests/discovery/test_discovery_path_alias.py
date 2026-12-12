"""A second path counts once per measured peak, even with repeated assignments."""

import numpy as np
import pytest

from scripts.discovery import path_alias as p


def pair():
    k1 = np.zeros((2, 8), np.uint8)
    k1[:, 0] = 31
    k2 = np.zeros((8, 8), np.uint8)
    k2[:, 0] = [31, 32, 63, 95, 95, 32, 63, 67]
    k2[:, 1] = [0, 32, 64, 96, 96, 96, 64, 32]
    spans = np.array([0, 1, 2]), np.array([0, 5, 8])
    return spans[0], k1, spans[1], k2


def test_new_peaks_on_both_sides_and_redundant_channels():
    codes = p.signatures(np.array([0, 1]), *pair())
    assert codes[0, 1].tolist() == [1 << 31, 1, 0]
    assert codes[0, 2].tolist() == [0, 1 << 31, 1 << 31]
    masks = p.separate(codes[:1], codes[1:])
    for key in ("both", "old_channel", "split", "chain", "ring"):
        assert masks[key][0]
    assert not masks["ring_only"][0]


def test_supported_in_both_by_different_modes_is_equal_union():
    a = np.zeros((3, 3, 3), np.uint32)
    b = a.copy()
    a[0, 1, 0] = b[0, 2, 0] = 5
    a[1, 2, 1] = 2
    a[2, 0, 0] = b[2, 0, 0] = 7
    b[2, 2, 0] = 9
    y = p.separate(a, b)
    assert y["typed_only"].tolist() == [True, False, False]
    assert y["split"].tolist() == [False, True, True]
    assert y["rival_only"].tolist() == [False, False, True]
    assert y["truth_only"].tolist() == [False, True, False]
    assert y["old_channel"].tolist() == [False, False, True]
    assert y["ring_only"].tolist() == [False, True, True]


@pytest.mark.parametrize("error", ["before", "after", "type", "shared"])
def test_malformed_incidence(error):
    a, b, c, d = pair()
    with pytest.raises(ValueError):
        if error == "before":
            b[0, 0] = 96
        if error == "after":
            d[0, 0] = 96
        if error == "type":
            d[0, 1] = 128
        if error == "shared":
            b[0, 0] = 0
        r = p.signatures(np.array([0, 1]), a, b, c, d)
        p.separate(r[:1], r[1:])
