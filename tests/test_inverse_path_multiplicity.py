"""Joint route pricing on explicit asymmetric bridge masks and two ring series."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import cleavage_pack, cleavage_two_pack, path_counts, path_multiplicity
from scripts.discovery import path_counts_issue


def _rows(*n):
    a = np.zeros((len(n), 24), np.uint8)
    a[:, 5] = a[:, 8] = n
    a[:, 9] = a[:, 8] * 2
    return a


def _physical():
    # Bridge products are (4,4),(2,6),(2,6). Connected bridge-pair
    # products are 2,2,4. Ring products are 2,6,4,4,2,6 and 4,4.
    bridge = SimpleNamespace(
        sha256="drawing",
        index=np.array([[1, 0, 2], [0, 0, 0]], np.int32),
        whole=_rows(0, 8, 5),
        cut_off=np.array([0, 0, 3, 3], np.int32),
        cuts=_rows(4, 2, 2),
        mask=np.array([[30, 0], [6, 0], [96, 0]], np.uint64),
        hit_off=np.array([0, 1, 1, 1, 1, 1, 1], np.int32),
        hits=np.zeros((1, 8), np.uint8),
    )
    bridge.whole[2, 0] = 1  # Disconnected, no primary/secondary opportunities.
    events = np.zeros((7, 8), np.uint8)
    events[:, :4] = [
        (0, 6, 0, 1),
        (0, 38, 2, 0),
        (0, 38, 1, 2),
        (0, 70, 1, 0),
        (0, 102, 1, 0),
        (0, 70, 4, 3),
        (1, 87, 1, 0),
    ]
    two = SimpleNamespace(
        bridge=bridge.sha256,
        ring_off=np.array([0, 0, 5, 5], np.int32),
        ring=_rows(0, 2, 4, 0, 4),
        group=np.array([0, 0, 0, 1, 1], np.uint8),
        exposure=np.array([[0, 0], [3, 8], [0, 0]], np.int32),
        off=np.array([0, 7, 7, 7, 7, 7, 7], np.int32),
        hits=events,
    )
    return bridge, two


def _batch(ids=(0,), c=7, h=2, r=11, e=17):
    bridge, two = _physical()
    sites = np.ones((3, 48, 8), np.uint8)
    rows = np.array(ids, np.int32)
    one = cleavage_pack.reference(bridge, sites, rows, c, h)
    pair = cleavage_two_pack.reference(bridge, two, sites, rows, c, r, e)
    store = path_multiplicity.Store(bridge, two, "cpu")
    return store.batch(torch.from_numpy(bridge.index[rows]), one, pair)


def test_overlap_joint_conservation_and_measured_duplicates():
    ctx = _batch()
    assert ctx.primary[:6].exp().round().tolist() == [7, 7, 6, 4, 6, 4]
    assert ctx.hits[:7].exp().round().tolist() == [6, 6, 7, 6, 4, 7, 6]
    assert not ctx.primary[6:].any() and not ctx.hits[7:].any()
    area = ctx.integral(torch.ones(7), torch.ones(11), torch.tensor(1.0))
    # One unit rate per unique molecular formula across both path families.
    assert area[0] + (-ctx.primary[:6]).exp().sum() == pytest.approx(3.0)
    assert not area[1:].any()
    raw = ctx.integral(torch.ones(7), torch.ones(11), torch.tensor(0.0))
    assert raw.tolist() == [11, 0, 0]


@pytest.mark.parametrize("vector", [False, True])
def test_exact_weight_and_all_three_adjoints(vector):
    ctx = _batch((0, 1, 0))
    chain = torch.linspace(0.1, 0.7, 7, requires_grad=True)
    ring = torch.linspace(1.1, 0.1, 11, requires_grad=True)
    alpha = torch.linspace(0.1, 0.9, 9).reshape(3, 3) if vector else torch.tensor(0.4)
    alpha.requires_grad_()
    actual = ctx.integral(chain, ring, alpha)
    expected = torch.zeros(9)
    for d, shift in ((0, 0), (6, 1)):
        a, b, c = chain[3 * shift : 3 * (shift + 1)]
        p, q, r, s, t = ring[5 * shift : 5 * (shift + 1)]
        power = alpha.view(-1)[d] if vector else alpha
        expected[d] = (
            (a * b + a * c + p * q + q * r) * 6 ** (-power)
            + (b * c + 2 * p * r + 2 * s * t) * 7 ** (-power)
            + (p * q + q * r) * 4 ** (-power)
        )
    torch.testing.assert_close(actual, expected)
    seed = torch.linspace(1.2, -0.4, 9)
    args = chain, ring, alpha
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed)
    )


def test_second_inventory_word_and_attached_hydrogen_are_counted():
    bridge, two = _physical()
    bridge.whole[1, 16] = 2
    bridge.cuts[2, 16] = 1
    bridge.cuts[1, 9] -= 1
    bridge.mask[:, 1] = bridge.mask[:, 0]
    bridge.mask[:, 0] = 0
    products = path_counts_issue.enumerate_products(bridge, two, 1)
    freq = Counter(products)
    counts = path_counts.build(bridge, two)
    np.testing.assert_array_equal(counts.values[counts.codes], [freq[x] for x in products])
    assert len(freq) > 3


def test_count_over_one_byte_without_clipping():
    bridge, two = _physical()
    bridge.whole[1] = _rows(30)[0]
    bridge.cuts = _rows(*([1] * 25))
    bridge.cut_off[2:] = 25
    bridge.mask = np.array([[1 << (i + 1), 0] for i in range(25)], np.uint64)
    two.ring, two.group = _rows(), np.empty(0, np.uint8)
    two.ring_off.fill(0)
    two.exposure[1] = [300, 0]
    counts = path_counts.build(bridge, two)
    assert counts.codes.dtype == np.uint8
    assert counts.values[counts.codes].tolist() == [25] * 50 + [300] * 300


@pytest.mark.parametrize("kwargs", [dict(h=0), dict(e=0), dict(ids=(1,), c=0, h=0, r=0, e=0)])
def test_rejected_peer_or_empty_batch(kwargs):
    ctx = _batch(**kwargs)
    area = ctx.integral(
        torch.ones_like(ctx.chain).float(), torch.ones_like(ctx.ring).float(), torch.tensor(0.3)
    )
    assert not area.any() and not ctx.hits.any() and not ctx.primary.any()


def test_reject_crossed_axes_and_bad_exposure():
    bridge, two = _physical()
    two.bridge = "others"
    with pytest.raises(ValueError, match="crossed"):
        path_counts.build(bridge, two)
    two.bridge = bridge.sha256
    two.exposure[1, 1] -= 2
    with pytest.raises(ValueError, match="exposure|product count"):
        path_counts.build(bridge, two)
    two.exposure[1, 1] += 2
    bridge.whole[1, 0] = 1
    with pytest.raises(ValueError, match="disconnected"):
        path_counts.build(bridge, two)
