"""Exact invariants on individual directed cuts and complete candidate supports."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import cleavage_features
from scripts.discovery import cleavage_alias as alias


def fixture():
    # Two representations of the same molecule, with an asymmetric charged cut
    # flipped, a second unsupported cut, reversed cut order and shuffled marks.
    whole = np.zeros((3, 24), np.uint8)
    whole[1:, 5:10] = [5, 128, 2, 4, 8]
    whole[1:, 11] = 1
    whole[1:, 23] = 1
    cut = np.zeros((4, 24), np.uint8)
    cut[0, :10] = [1, 2, 0, 0, 2, 2, 127, 1, 1, 2]
    cut[0, 11] = 1
    cut[0, 23] = 1
    cut[1, :10] = [2, 3, 0, 0, 1, 1, 128, 0, 1, 1]
    cut[2] = cut[1]
    cut[3, :10] = [2, 1, 0, 0, 2, 3, 129, 1, 3, 6]
    sites = np.zeros((3, 48, 8), np.uint8)
    sites[1:, 1, :4] = [4, 2, 9, 8]
    sites[1:, 2, :4] = [1, 65, 3, 20]
    sites[1:, 3, :4] = [1, 67, 1, 33]
    hits = np.array(
        [
            [7, 0, 0, 4, 0, 1, 2, 3],
            [8, 0, 1, 6, 12, 0, 2, 3],
            [8, 0, 1, 5, 12, 0, 2, 3],
            [8, 1, 0, 5, 12, 0, 2, 3],
            [8, 1, 0, 6, 12, 0, 2, 3],
            [7, 1, 1, 4, 0, 1, 2, 3],
        ],
        np.uint8,
    )
    return SimpleNamespace(
        whole=whole,
        cuts=cut,
        cut_off=np.array([0, 0, 2, 4], np.int32),
        index=np.array([[1, 2, 0]], np.int32),
        hits=hits,
        hit_off=np.array([0, 3, 6, 6], np.int32),
    ), sites


def classify(bridge, sites):
    return alias.compare(bridge, sites, np.array([0, 1]), np.array([1, 0])).tolist()


def test_reversed_local_order_and_corresponding_channels_are_invariant():
    bridge, sites = fixture()
    assert classify(bridge, sites) == [alias.FULL] * 2
    bridge.cuts[1, 4] += 1
    assert classify(bridge, sites) == [alias.OBSERVED] * 2
    bridge.cuts[0, 7] += 1
    assert classify(bridge, sites) == [alias.DIFFERENT] * 2


@pytest.mark.parametrize("field", [0, 2, 3, 4, 5, 6, 7])
def test_every_observed_channel_field_binds(field):
    bridge, sites = fixture()
    bridge.hits[3, field] ^= 1
    assert classify(bridge, sites) == [alias.DIFFERENT] * 2


def test_cannot_use_one_duplicate_to_match_two_observations():
    bridge, sites = fixture()
    bridge.hits[3] = bridge.hits[4]
    assert classify(bridge, sites) == [alias.DIFFERENT] * 2


def test_empty_observation_and_zero_cut_special_cases():
    bridge, sites = fixture()
    bridge.hit_off[:] = 0
    bridge.hits = bridge.hits[:0]
    assert classify(bridge, sites) == [alias.FULL] * 2
    bridge.cut_off[-1] -= 1
    assert classify(bridge, sites) == [alias.OBSERVED] * 2
    bridge.cut_off[:] = 0
    assert classify(bridge, sites) == [alias.FULL] * 2


def test_cannot_match_padding_other_owners_or_unsorted_event_axes():
    bridge, sites = fixture()
    for x, y in [(1, 2), (-1, 0), (0, 0), (1, 3)]:
        with pytest.raises(ValueError, match="nonphysical"):
            alias.compare(bridge, sites, np.array([x]), np.array([y]))
    bridge.index = bridge.index[:, :2].reshape(2, 1)
    with pytest.raises(ValueError, match="nonphysical"):
        classify(bridge, sites)
    bridge.index = bridge.index.reshape(1, 2)
    bridge.hits[4, 1] = 0
    with pytest.raises(ValueError, match="unsorted"):
        classify(bridge, sites)


def test_compressed_inventory_and_root_code_equivalence_matches_reader():
    bridge, sites = fixture()
    n = 6
    whole = np.repeat(bridge.whole[1:2], n, axis=0)
    cuts = np.repeat(bridge.cuts[:1], n, axis=0)
    roots = np.repeat(sites[1:2, 1:3, :4], n, axis=0)
    roots[:, 0, 0] = [8, 10, 9, 7, 8, 14]
    roots[:, 0, 2] = [65, 129, 193, 65, 65, 65]
    # The reader encodes one group for boron and arsenic in every field.
    whole[1, 19], whole[1, 23] = 1, 0
    cuts[1, 19], cuts[1, 23] = 1, 0
    cuts[2, 6] += 1
    whole[3, 14] += 1
    cuts[4, 5] += 1
    oracle = cleavage_features.sides_reference(
        SimpleNamespace(
            whole=torch.from_numpy(whole),
            cut=torch.from_numpy(cuts),
            roots=torch.from_numpy(roots),
            cut_live=torch.ones(n, dtype=torch.bool),
        )
    ).numpy()
    feature = np.empty((n, 2, 24), np.int32)
    for i in range(n):
        for d in range(2):
            alias._side(whole[i], cuts[i], roots[i, d], d, feature[i, d])
    assert feature[0, :, 6].tolist() == [-1, 1]
    same = (feature[:, :, :20] == feature[0, :, :20]).all((1, 2))
    assert same.tolist() == [True, True, False, False, False, False]
    assert np.array_equal(same, (oracle == oracle[0]).all((1, 2)))


def test_upper_ignores_ties_keeps_misses_and_charges_rank_26():
    z = np.ones((3, 26))
    z[0, 0] = 0
    z[1, 0] = 0
    x = np.array([0, 0, 26])
    y = np.array([1, 2, 27])
    observed = alias.drift(z, z + 5, x, y)
    assert not any(observed.values())
    x = np.repeat([0, 26], [25, 2])
    y = np.r_[1:26, 27:29]
    z[1, 2] = 0
    r = alias.remaining(z, x, y, np.array([True, True, False]), np.array([0.4, 0.5, 0.1]))
    assert r == dict(blockers=26, owners=2, unpaid=1, tied=1, lost=0.65, maximum=0.25)
