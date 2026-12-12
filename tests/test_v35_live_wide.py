"""Generated slates through the real packer, physical readout and all V35 arms."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_v35_live_parity import _arrays, _forward, _ranking
from test_v35_live_reader import Store, reader, weights  # noqa: F401 (shared fixtures)
from test_v35_wide_plan import unpadded

from casmi.v34 import serving
from casmi.v35.choice import ARMS
from scripts.discovery.direct_issue import shortlist
from scripts.v34 import raw_reader_check
from scripts.v35.live_wide import DEFAULT_EXTRA_EDGES, WideLiveReader, _wide_layout


@pytest.fixture
def bound(request):
    return request.getfixturevalue("reader"), request.getfixturevalue("weights")


def _key(i):
    return "A" * 12 + chr(65 + i // 26) + chr(65 + i % 26)


def _slate(ties):
    search = [(_key(ties + i), 24 - i) for i in range(24)]
    search.extend((_key(i), 0) for i in range(ties))
    slate = shortlist(search + [(_key(100), -1)], [_key(24 + ties + i) for i in range(16)])
    rows = {_key(i): i for i in range(40 + ties)}
    assert set(slate.keys) == set(rows)
    return [rows[k] for k in slate.keys]


def _same(left, right):
    for column, values in left.scores.items():
        assert values.tobytes() == right.scores[column].tobytes()
    for a, b in zip(left.ranking, right.ranking, strict=True):
        np.testing.assert_array_equal(a, b)


def test_ordinary_widths_identical_to_locked_reader(bound):
    base, payload = bound
    wide = WideLiveReader(base.raw, *payload, max_extra_edges=0)
    slots = _slate(1) + _slate(2)
    args = Store(), SimpleNamespace(kept=[1, 1]), [[0], [1]], [0] * 41 + [1] * 42, slots
    rank = dict(keys=list(map(_key, slots)), direct=np.zeros(len(slots)))
    _same(base.score_packed(*args, **rank), wide.score_packed(*args, **rank))
    assert base.raw.calls[0] == base.raw.calls[1]


@torch.no_grad()
def _reference(models, groups, owner, rows):
    # One rectangular unpadded scan at a time, no grid.project, wide_plan,
    # block permutation or live reader averaging in the oracle.
    result = {arm: np.full(len(owner), np.nan) for arm in ARMS}
    for i, scans in enumerate(groups):
        if not len(scans):
            continue
        take = np.flatnonzero(owner == i)
        distinct, local = np.unique(rows[take], return_inverse=True)
        votes = []
        for scan in scans:
            off, obs, g = _arrays([(scan, row) for row in distinct])
            data = {"ion_off": off, "obs": obs, "global": g}
            votes.append(unpadded(data, 0, len(distinct), models))
        for arm in ARMS:
            result[arm][take] = np.mean([v[arm] for v in votes], axis=0)[local]
    return result


@pytest.mark.parametrize("challenger", ARMS)
def test_two_wide_cutoff_ties_one_forward_exact_positions_and_unsupported_owner(bound, challenger):
    base, payload = bound
    groups = [[2, 0], [], [1]]
    spectra = SimpleNamespace(kept=np.ones(3))
    slates = [_slate(3), _slate(8), _slate(8)]
    assert list(map(len, slates)) == [43, 48, 48]
    slots = [(i, row) for i, rows in enumerate(slates) for row in rows]
    owner, rows = np.array(slots)[np.random.default_rng(4).permutation(len(slots))].T
    keys = np.array(list(map(_key, rows)))
    direct = rows.astype(float)
    args = Store(), spectra, groups, owner, rows
    options = dict(keys=keys, direct=direct, challenger=challenger)

    def forward(model, store, spectra, ids, rows, device, **kwargs):
        base.raw.calls.append((tuple(ids), tuple(rows)))
        return _forward(model, store, spectra, ids, rows, device, **kwargs)

    base.raw._score_unique = forward
    with pytest.raises(ValueError, match="42"):
        base.score_packed(*args, **options)
    assert not base.raw.calls
    physical = base.raw.score_packed(*args)
    (request,) = base.raw.calls
    base.raw.calls.clear()
    bridge = WideLiveReader(base.raw, *payload)
    actual = bridge.score_packed(*args, **options)
    assert base.raw.calls == [request]
    for name, expected in physical.items():
        assert actual.scores[name].tobytes() == expected.tobytes()
    expected = _reference(base.models, groups, owner, rows)
    for name, values in expected.items():
        np.testing.assert_allclose(actual.scores[name], values, rtol=0, atol=1e-11, equal_nan=True)
        for i in (0, 2):
            a, b = values[owner == i], actual.scores[name][owner == i]
            order = np.argsort(a)
            np.testing.assert_array_equal(np.sign(np.diff(a[order])), np.sign(np.diff(b[order])))
    post, order, starts = _ranking(owner, keys, direct, expected[challenger])
    for actual_col, oracle in zip(actual.ranking, (post, order, starts), strict=True):
        np.testing.assert_array_equal(actual_col, oracle)
        assert not actual_col.flags.writeable
    # Search-cutoff member with the lowest incumbent logit wins both scans.
    # Equal physical votes at 24 and 25 inherit the incumbent order at cutoff.
    assert rows[order[0]] == rows[order[50]] == 0
    assert rows[order[24]] == 25 and 24 not in rows[order[:25]]
    assert rows[order[25]] == 47 and np.isnan(actual.scores["full"][owner == 1]).all()


def test_raw_and_packed_entrypoints_share_scan_order_and_exact_direct_tie_order(bound, monkeypatch):
    base, payload = bound
    bridge = WideLiveReader(base.raw, *payload, max_extra_edges=84)
    observations, _ = raw_reader_check.fixtures()
    spectra, groups, names = base.raw.pack(observations)
    ids = ["other", "single", "empty"] + ["multi"] * 43
    rows = [0, 2, 4] + _slate(3)
    options = dict(keys=list(map(_key, rows)), direct=np.zeros(len(rows)))
    blocks = serving.blocks
    monkeypatch.setattr(serving, "blocks", lambda *args: blocks(*args, limit=86))
    raw = bridge.score(observations, Store(), ids, rows, **options)
    assert len(base.raw.calls) == 2
    packed = bridge.score_packed(Store(), spectra, groups, [names[name] for name in ids], rows, **options)
    _same(raw, packed)
    assert base.raw.calls[:2] == base.raw.calls[2:]
    np.testing.assert_array_equal(raw.scores["n_scans"], [1, 1, 0] + [2] * 43)
    # Every incumbent score ties. Emission must use the challenger's order.
    np.testing.assert_array_equal(np.array(rows)[raw.ranking.order[:25]], np.arange(25))
    with pytest.raises(ValueError, match="aliases"):
        bridge.score(observations, Store(), ids[:-1] + [" multi "], rows, **options)
    assert len(base.raw.calls) == 4


def test_extra_graph_charge_is_per_scan_and_distinct_row_and_checked_before_any_forward(bound):
    base, payload = bound
    groups = [[0], [1, 2], []]
    owner = [0] * 44 + [1] * 44 + [2] * 48
    rows = list(range(44)) + list(range(43)) + [0] + list(range(48))
    args = Store(), SimpleNamespace(kept=np.ones(3)), groups, owner, rows
    # (43+42) edges on the first scan, 42 each on the other two.
    with pytest.raises(ValueError, match="169 extra physical edges"):
        WideLiveReader(base.raw, *payload, max_extra_edges=168).score_packed(*args)
    assert not base.raw.calls
    scores, ranking = WideLiveReader(base.raw, *payload, max_extra_edges=169).score_packed(*args)
    assert ranking is None and len(base.raw.calls) == 1
    assert np.isfinite(scores["full"][:88]).all() and np.isnan(scores["full"][88:]).all()
    for name in (*ARMS, *serving.SCORES):
        assert scores[name][44] == scores[name][87]


def test_indivisible_wide_owners_and_absolute_budget_fail_closed(bound):
    base, payload = bound

    class Large:
        status = np.zeros(2050, dtype=np.int8)

        def __len__(self):
            return len(self.status)

    assert DEFAULT_EXTRA_EDGES == 335872
    bridge = WideLiveReader(base.raw, *payload)
    for width, n, message in [(822, 1, "extra physical edges"), (2049, 1, "slot budget"), (43, 382, "block")]:
        with pytest.raises(ValueError, match=message):
            bridge.score_packed(
                Large(), SimpleNamespace(kept=np.ones(n)), [np.arange(n)], [0] * width, np.arange(width)
            )
    assert not base.raw.calls


def test_default_allowance_prices_the_graph_without_materializing_edges():
    for width, cost in ((821, 335749), (822, 336570)):
        args = [[0]], np.zeros(width, np.int64), np.arange(width)
        assert _wide_layout(*args, cost) is not None
        with pytest.raises(ValueError, match=f"Need {cost} extra"):
            _wide_layout(*args, cost - 1)
    assert 335749 <= DEFAULT_EXTRA_EDGES < 336570


@pytest.mark.parametrize("groups", [[0], [[True]], [[0, 0]], [[2]], [[-1]]])
def test_price_only_valid_acquisitions_before_any_forward(bound, groups):
    base, payload = bound
    with pytest.raises(ValueError):
        WideLiveReader(base.raw, *payload).score_packed(
            Store(), SimpleNamespace(kept=[1]), groups, [0] * 43, np.arange(43)
        )
    assert not base.raw.calls


@pytest.mark.parametrize("bad", [True, -1, 0.5, None])
def test_reject_invalid_allowance_before_loading_any_assets(bad):
    with pytest.raises(ValueError, match="allowance"):
        WideLiveReader(None, b"", "", max_extra_edges=bad)


def test_wide_rank_validation_precedes_any_scoring(bound):
    base, payload = bound
    bridge = WideLiveReader(base.raw, *payload)
    rows = [0, *range(43)]
    keys = list(map(_key, rows))
    direct = np.zeros(44)
    args = Store(), SimpleNamespace(kept=[1, 1]), [[0], [1]], [0] + [1] * 43, rows
    options = dict(keys=keys, direct=direct)
    for bad in (
        dict(keys=keys),
        dict(direct=direct),
        dict(options, keys=["OTHER", *keys[1:]]),
        dict(options, keys=keys[:-1] + [keys[-2]]),
        dict(options, direct=direct.astype(np.float32)),
        dict(options, direct=np.full(44, np.nan)),
        dict(options, challenger="n_scans"),
        dict(options, limit=0),
    ):
        with pytest.raises(ValueError):
            bridge.score_packed(*args, **bad)
    assert not base.raw.calls
