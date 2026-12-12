"""Fixture checks for physical owner and shift isolation."""

import numpy as np
import pytest

from scripts.discovery import novel_full_context as alternative
from scripts.discovery import novel_full_spans as grid


def test_grouped_repeats_preserve_best_product_and_count():
    ptr = np.array([0, 0, 3, 3, 7, 7], np.int64)
    source = np.array([1, 2, 2, 2, 2, 2, 3], np.int32)
    branch = np.array([0, 0, 1, 2, 3, 4, 3], np.int32)
    prices = np.array([3.1, -0.7, 0.2, 1.0, 0.9], np.float32)
    widths = np.array([4, 5, 3, 2], np.int32)
    u, g, e, a, b = grid.reduce_routes(ptr, source, branch, prices, 7, widths)
    np.testing.assert_array_equal(u, [8, 8, 10, 10])
    np.testing.assert_array_equal(g, [1, 2, 2, 3])
    np.testing.assert_array_equal(e, prices[[0, 0, 3, 3]])
    h = dict(eq_off=ptr, parent=source, branch=branch)
    np.testing.assert_array_equal(e, alternative.max_price(h, prices))
    assert a == 22 and b == 13
    p, span, counts = grid.tiles.spans(u, g, np.r_[0, widths.cumsum()], 5)
    assert counts[:, 1].sum() == b
    for tile in range(len(p) - 1):
        rows = span[slice(*p[tile : tile + 2])]
        np.testing.assert_array_equal(rows[:, 0], u[rows[:, 1]])
        assert np.all(rows[:, 2] < rows[:, 3]) and np.all(rows[:, 3] <= 5)
    source[1:3] = [2, 1]
    with pytest.raises(ValueError, match="misordered"):
        grid.reduce_routes(ptr, source, branch, prices, 7, widths)


def test_role_veto_and_radicals_exclude_representatives_only():
    flags = np.zeros(8, np.uint8)
    flags[[2, 5]] = grid.origin.kernel.isomers.RADICAL
    off = np.array([0, 2, 5], np.int64)
    allowed = grid.compact(np.array([0, 4, 8], np.int64), off, flags)
    np.testing.assert_array_equal(allowed, [7, 7, 7, 0, 7])
    allowed[1] = 5
    grid.verify(off, allowed, 1, np.array([2, 2]))
    grid.verify(off, allowed, 2, np.array([1, 2]))
    with pytest.raises(ValueError, match="coverage"):
        grid.verify(off, allowed, 2, np.array([2, 2]))


def test_eligible_order_uses_lexical_ties_and_distinct_graphs():
    from casmi.inverse import novel_sources as law

    a = np.array([[[4.0, 3.0, 2.0, 0.0]]], np.float32)
    b = np.array([[[3.0, 2.0, 1.0, -0.5]]], np.float32)
    ix = np.array([[[0, 3, 5, 8]]], np.int32)
    addresses = np.array([[[1, 2, 4, 6]]], np.int32)
    raw = a.copy() * 2
    law.merge_in_place(a, ix, raw, b, addresses, b * 2)
    np.testing.assert_array_equal(a[0, 0], [4.0, 3.0, 3.0, 2.0])
    np.testing.assert_array_equal(ix[0, 0], [0, 1, 3, 2])
    np.testing.assert_array_equal(raw, a * 2)
    g, sid, sk = law.locate(
        np.array([0, 2, 4]), np.array([0, 3, 6]), ix, np.array([4, 3, 2, 1, 3, 4], np.uint64)
    )
    np.testing.assert_array_equal(sid[0, 0], [0, 1, 4, 3])
    np.testing.assert_array_equal(g[0, 0], [0, 0, 1, 1])
    deny = np.zeros_like(a, bool)
    deny[0, 0, 0] = True
    r, c, m = law.ordered(a, sk, deny, 2)
    np.testing.assert_array_equal(r[0, 0], [-1, 0, -1, 1])
    assert c[0, 0] == 2 and not m[0, 0]
    assert law.ordered(a, sk, deny, 3)[2].all()
    off, eq, owner = law.expand(
        np.array([0, 3, 6]), np.array([0, 0, 1, 0, 1, 1]), np.array([0, 1]), np.array([0, 1])
    )
    np.testing.assert_array_equal(off, [0, 2, 4])
    np.testing.assert_array_equal(eq, [0, 1, 4, 5])
    np.testing.assert_array_equal(owner, [0, 0, 1, 1])


def test_separate_stems_have_no_cross_route_influence():
    import torch

    from casmi.inverse.binary_projection import BinaryStems

    with torch.inference_mode():
        m = [torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.LayerNorm(4)).eval() for _ in range(3)]
        p = BinaryStems(m)
        bits = (torch.arange(64).reshape(8, 8) % 3 == 1).float()
        q = torch.arange(5 * 12).reshape(5, 12).float() / 60
        z = p.score(q, bits, [2, 0, 3])
        n = torch.nn.functional.normalize
        direct = torch.cat(
            [a @ torch.cat([n(bits), n(b(bits))], dim=1).T for a, b in [(q[:2], m[0]), (q[2:], m[2])]]
        )
        torch.testing.assert_close(z, direct)


def test_shared_source_union_uses_both_prior_arms_and_keeps_all_compatible_shifts(monkeypatch):
    from types import SimpleNamespace

    from scripts.discovery import novel_full_sources as auction

    monkeypatch.setattr(auction, "K", 1)
    raw = SimpleNamespace(off=np.array([0, 2, 5]), formula=np.full((2, 16), 7, dtype=np.int16))
    skel = np.arange(1, 6, dtype=np.uint64)
    price = dict(
        address=np.array([[[0, 2]], [[2, 0]]], np.int32),
        native=np.array([[[5.0, 4.0]], [[4.0, 5.0]]], np.float32),
        score=np.array([[[7.0, 5.0]], [[12.0, 8.0]]], np.float32),
    )
    h = dict(
        parent=np.array([0, 0, 1]),
        eq_off=np.array([0, 3]),
        banned=np.array([], np.int32),
        branch=np.arange(3),
        shift=np.arange(3),
        formula=raw.formula[[0, 0, 1]] + grid.origin.kernel.DELTA[:3],
        evidence=np.array([1.0, 2.0, 1.0], np.float32),
        source=np.array([15]),
        owners=np.array([234]),
        width=np.array([2, 3]),
    )
    stage = np.array([3.0, 0.0, 8.0])
    out, report = auction.nominations("history", stage, raw, h, raw.off, price, None, skel)
    np.testing.assert_array_equal(out["eligible"], [[False, False], [True, False], [False, True]])
    np.testing.assert_array_equal(out["rank"], [[0, -1], [0, -1], [-1, 0]])
    assert report["origins"] == 2 and report["union"] == 2
    h["banned"] = np.array([0])
    with pytest.raises(ValueError, match="excluded donor"):
        auction.nominations("history", stage, raw, h, raw.off, price, None, skel)
