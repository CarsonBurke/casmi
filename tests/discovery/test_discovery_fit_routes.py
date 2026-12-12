"""Tiny direct comparisons before closing the observed FIT role."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import (
    fit_routes,
    fit_routes_extend,
    fit_routes_menu,
    fit_routes_menu_issue,
    fit_routes_nominate,
    fit_routes_stream,
    fit_routes_sweep,
    fit_routes_tiles,
)


def test_ordinal_extension_preserves_pilot_cells():
    assert np.isin(fit_routes.select(2), fit_routes.select(10)).all()

    def wave(counts, order):
        group = np.array(order, np.int32)
        return {
            key: np.array(counts, dt) if key == "counts" else group.astype(dt)
            for key, dt in fit_routes.FIELDS.items()
        }

    past = wave([1, 2], [0, 2, 3])
    new = wave([1, 0], [1])
    values = fit_routes_extend.weave(4, np.array([True, False, True, False]), past, new)
    assert values["group"].tolist() == [0, 1, 2, 3]
    assert values["counts"].tolist() == [1, 1, 2, 0]


def test_planning_matches_explicit_scatter():
    owner = np.array([0, 0, 1, 2], np.int32)
    group = np.array([0, 1, 1, 2], np.int32)
    off = np.array([0, 5, 28, 42], np.int64)
    ptr, spans, counts = fit_routes_tiles.spans.py_func(owner, group, off, 24)
    assert ptr.tolist() == [0, 3, 6]
    assert counts.tolist() == [[2, 43, 5], [3, 22, 3]]
    jobs = fit_routes_stream.segments.py_func(spans[:3], np.array([1, 0]), 5)
    assert jobs.tolist() == [
        [1, 0, 0, 5],
        [1, 1, 5, 21],
        [1, 1, 21, 24],
        [0, 2, 5, 21],
        [0, 2, 21, 24],
    ]


def test_invert_physical_ordinal_with_aliases():
    # Every physical group also has at least one inaccessible tail drawing.
    source = np.array([[6, 0, 2, -1], [3, 7, 6, 5]], np.int32)
    args = (
        np.array([0, 2, 4]),
        np.array([0, 2, 1, 2], np.int32),
        np.array([0, 3, 5, 8]),
        np.array([0, 8, 14]),
        np.array([1, 4]),
    )
    f = fit_routes_menu_issue.align.py_func
    sid, route, pos, total = f(source, *args)
    assert sid.tolist() == [[15, 0, 2, -1], [8, 16, 15, 14]]
    assert route.tolist() == [[1, 0, 0, -1], [2, 3, 3, 3]]
    assert pos.tolist() == [[3, 0, 1, -1], [5, 8, 7, 6]]
    assert total == 9
    for address, reason in [(1, "banned"), (3, "outside")]:
        source[0, 0] = address
        with pytest.raises(ValueError, match=reason):
            f(source, *args)


def test_stable_prefix_maps_control_across_blocks(monkeypatch):
    module = fit_routes_sweep
    monkeypatch.setattr(module, "KEEP", 3)
    monkeypatch.setattr(module, "DEPTH", 2)
    monkeypatch.setattr(module, "upload", torch.as_tensor)
    result = module.Prefix.__new__(module.Prefix)
    result.score = torch.full((2, 3), -torch.inf, dtype=torch.float64)
    result.address = torch.full((2, 3), -1, dtype=torch.int32)
    result.native = torch.zeros((2, 3))
    result.flags = torch.zeros((2, 3), dtype=torch.uint8)
    result.transfer = torch.full((2, 3), -torch.inf)
    for i in range(2):
        frame = SimpleNamespace(block=i, banned=np.array([1]))
        prices = torch.full((2, 7), -torch.inf, dtype=torch.float64)
        prices[0, 3:] = torch.tensor([2.0, 3.0, 2.0, 0.0])
        prices[1, 3:] = torch.tensor([-torch.inf, 3.0, 1.0, -torch.inf])
        raw = torch.arange(8).reshape(2, 4).float() + 10 * i
        result.update(frame, torch.tensor([1, 0]), prices, raw, -raw, torch.arange(4) + i * 4)
    tile = fit_routes_stream.TILE
    assert result.address.tolist() == [[2, tile + 2, -1], [0, 2, tile]]
    assert result.native.tolist() == [[6, 16, 0], [0, 2, 10]]
    assert result.transfer.tolist() == [[-6, -16, -torch.inf], [0, -2, -10]]
    assert result.flags.tolist() == [[2, 6, 0], [0, 2, 4]]
    null = np.zeros((2, 11), np.float32)
    null[:, 1] = 1
    outside = result.outside(np.arange(2), np.zeros((2, 96, 16), np.float32), [null, null])
    torch.testing.assert_close(outside[:, 0], result.score[:, :2].float().logsumexp(1) + np.log(2))
    torch.testing.assert_close(outside[:, 1], result.transfer[:, :2].logsumexp(1) + np.log(2))


def test_menu_rejects_reordered_ties_and_nonfinite_visible(monkeypatch):
    m = fit_routes_menu
    monkeypatch.setattr(m, "N", 1)
    monkeypatch.setattr(m, "K", 3)
    cols = {k: np.zeros((1, {"miss": 2, "mass": 7}.get(k, 3)), dt) for k, dt in m.FIELDS.items()}
    for key in ("sid", "groups", "positions", "branches"):
        cols[key][0] = [0, 1, -1]
    cols["transfer"][0, 2] = -np.inf
    assert m.validate(cols).tolist() == [[True, True, False]]
    cols["positions"][0] = [1, 0, -1]
    with pytest.raises(ValueError, match="ranking"):
        m.validate(cols)
    cols["transfer"][0, 0] = -np.inf
    with pytest.raises(ValueError, match="support"):
        m.validate(cols)


def test_no_profile_weights_ever_authorized_for_sealing():
    with pytest.raises(ValueError, match="calibration"):
        fit_routes_nominate.binding("0" * 64, fit_routes_sweep.PROFILE_PRODUCTS)


def test_metric_witness_ignores_skeleton_lookalikes_and_padding():
    from scripts.discovery import fit_routes_target

    sid = np.array([[2, 1], [0, -1], [3, -1]])
    skeleton = np.array([4, 9, 9, 4])
    keys = np.array([b"X", b"B", b"C", b"Y"])
    args = (sid, np.array([9, 4, 4]), skeleton, np.array([b"B", b"Y", b"Y"]))
    target, counts = fit_routes_target.identify(*args, keys.__getitem__)
    assert target.tolist() == [1, 2, 0]
    assert counts == dict(possible=4, distinct=4, found=2)
    keys[2] = b"B"
    with pytest.raises(ValueError, match="duplicate"):
        fit_routes_target.identify(*args, keys.__getitem__)
    keys[2] = b""
    with pytest.raises(ValueError, match="unresolved"):
        fit_routes_target.identify(*args, keys.__getitem__)


def test_credit_splits_conditional_surprise_and_preserves_real_misses():
    from scripts.discovery import fit_routes_grade

    values = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, -np.inf]])
    sid = np.array([[0, 1, 2], [3, 4, -1]])
    menu = SimpleNamespace(
        offsets=SimpleNamespace(joint=values, joint_miss=np.array([0.0, 0.0])),
        owners=np.array([100, 101]),
        sid=sid,
        valid=sid >= 0,
        groups=np.array([[0, 0, 1], [0, 0, -1]]),
    )
    labels = SimpleNamespace(target=np.array([1, 3], np.uint8))
    credit, aux = fit_routes_grade.readout(menu, labels, "joint")
    np.testing.assert_allclose(credit, [[1, 0, 1, 0.5], [0, 0, 0, 0]])
    expected = np.log(np.exp(values[0]).sum() + 1) - 2
    assert sum(aux[k][0] for k in ("within_nll", "formula_nll", "outside_nll")) == pytest.approx(expected)
    assert aux["outside_nll"][1] == pytest.approx(np.log(2 * np.e + 1))
