"""An independent V35 tape and rank oracle for the live graph-major reader."""

from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.v34.physical_grid import PhysicalGrid
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v34 import slate_model
from scripts.v35 import issue, slates
from scripts.v35.live_reader import LiveReader


def _evidence(scan, row):
    # Rivals 24 and 25 have identical physical evidence, despite different
    # chemical keys. Their order must follow the incumbent through the cutoff.
    rival = 24 if row == 25 else row
    # Several other pairs tie only on Forward, leaving distinct evidence
    # to distinguish which neural readout was used for ranking.
    initial = rival - 1 if rival in (9, 13, 17) else rival
    g = np.array([-initial / 2 - scan, -rival / 4, (rival % 4) / 5, -scan / 2], np.float32)
    ions = np.zeros(((4, 2, 0)[scan], 16), np.float32)
    for peak, ion in enumerate(ions):
        p = (rival + peak) % 5 / 20
        ion[:8] = [p > 0, p, 0.3, -1, p, np.log(p) if p else 0, p == 0, 1 / (peak + 2)]
        ion[8:14] = [p, 0.1 * rival, peak % 2, (peak + 1) % 2, p, 0.1]
        ion[14:] = g[1::-1]
    return ions, g


def _arrays(pairs):
    obs, g = zip(*(_evidence(s, r) for s, r in pairs), strict=True)
    return np.r_[0, np.cumsum(list(map(len, obs)))], np.concatenate(obs), np.stack(g)


def _forward(model, store, spectra, ids, rows, device, **options):
    assert options["graph_first"] and device == "cpu"
    pairs = sorted(set(zip(ids, rows, strict=True)), key=lambda p: p[::-1])
    off, ions, g = _arrays(pairs)
    scan, row = np.asarray(pairs).T
    return PhysicalGrid(scan, row, off, torch.from_numpy(ions), torch.from_numpy(g))


def _models():
    # Synthetic coefficients in all four architectures. The serialized copy
    # exercises the bridge's normal weight loader without opening a checkpoint.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(853)
        models = {arm: PeakCompetition(arm).eval() for arm in ARMS}
    out = io.BytesIO()
    torch.save({name: m.state_dict() for name, m in models.items()}, out)
    return {name: m.double() for name, m in models.items()}, out.getvalue()


def _reader(payload):
    # Only the unrelated V34 physical readout is stubbed. The actual physical
    # grid and V35 normalization, packing, competing models and ranking all run.
    projection = SimpleNamespace(
        aggregate=slate_model.aggregate,
        potentials=lambda *args: dict.fromkeys(
            ("raw", "shared", "conditional"), args[-1][:, 0].astype(float)
        ),
    )
    raw = SimpleNamespace(
        device="cpu",
        model=torch.nn.Identity().eval(),
        issuer=None,
        _projection=projection,
        _score_unique=_forward,
    )
    return LiveReader(raw, payload, hashlib.sha256(payload).hexdigest())


def _roster():
    # Owner 0 gets one real peak-bearing scan and one global-only acquisition,
    # owner 1 gets no votes, and owner 2 shares some drawing rows with both.
    groups = [np.array(a, np.int64) for a in ([2, 0], [], [1])]
    slots = [(0, i) for i in range(27)] + [(1, 4), (1, 2), (2, 3), (2, 1), (2, 4)]
    ordered = [slots[i * 11 % len(slots)] for i in range(len(slots))]
    owners, rows = np.asarray(ordered).T
    keys = np.array([chr(65 + row % 26) + chr(65 + row // 26) + "A" * 12 for row in rows])
    direct = rows.astype(float)
    return SimpleNamespace(kept=np.ones(3, bool)), groups, owners, rows, keys, direct


class _Store:
    status = np.zeros(27, np.int8)

    def __len__(self):
        return len(self.status)


def _reference(models, groups, owners, rows):
    # Construct the independent archive by scan first, with no call to the
    # bridge's permutation, packing or slot-restoration utilities.
    unique = sorted(set(zip(owners, rows, strict=True)))
    votes = {(i, row): [(scan, row) for scan in groups[i]] for i, row in unique if len(groups[i])}
    pairs = sorted(v for series in votes.values() for v in series)
    off, ions, g = _arrays(pairs)
    scans, drawings = np.asarray(pairs).T
    start = slates.boundaries(scans, drawings, off)
    scores = issue.score(models, {"start": start, "ion_off": off, "obs": ions, "global": g}, "cpu")
    ptr = np.r_[0, np.cumsum(list(map(len, votes.values())))]
    index = {pair: pos for pos, pair in enumerate(pairs)}
    order = np.array([index[v] for series in votes.values() for v in series])
    means = slates.means(scores, ptr, order)
    result = {}
    for arm in ARMS:
        chosen = dict(zip(votes, means[arm], strict=True))
        result[arm] = np.array([chosen.get(pair, np.nan) for pair in zip(owners, rows, strict=True)])
    return result


def _ranking(owners, keys, direct, challenger):
    # Scalar slot exchange, including unchanged unsupported owners. Compare all
    # positions by original index and chemical key instead of set overlap.
    post = direct.copy()
    order, start = [], [0]
    for owner in range(3):
        group = np.flatnonzero(owners == owner)
        paid = sorted((j for j in group if np.isfinite(challenger[j])), key=lambda j: (-direct[j], keys[j]))
        promoted = sorted(paid, key=lambda j: -challenger[j])
        for slot, dest in zip(paid, promoted, strict=True):
            post[dest] = direct[slot]
        order.extend(sorted(group, key=lambda j: (-post[j], keys[j]))[:25])
        start.append(len(order))
    return post, np.array(order), np.array(start)


def _check_means(actual, expected, groups, owners):
    np.testing.assert_array_equal(actual["n_scans"], [len(groups[i]) for i in owners])
    for arm in ARMS:
        assert actual[arm].dtype == np.float64
        np.testing.assert_allclose(actual[arm], expected[arm], rtol=0, atol=1e-11, equal_nan=True)
        assert np.isnan(actual[arm][owners == 1]).all()
    for owner in (0, 2):
        live = owners == owner
        issue.verify(
            {k: expected[k][live] for k in ARMS},
            {k: actual[k][live] for k in ARMS},
            [0, int(live.sum())],
        )


def test_archive_means_and_exact_rank_cutoff_with_global_only_vote():
    models, weights = _models()
    spectra, groups, owners, rows, keys, direct = _roster()
    expected = _reference(models, groups, owners, rows)
    reader = _reader(weights)
    orders = set()
    for arm in ARMS:
        actual = reader.score_packed(
            _Store(), spectra, groups, owners, rows, keys=keys, direct=direct, challenger=arm
        )
        _check_means(actual.scores, expected, groups, owners)
        scores, order, start = _ranking(owners, keys, direct, expected[arm])
        assert np.ptp(expected[arm][np.isin(rows, [24, 25])]) == 0
        assert rows[order[24]] == 25 and 24 not in rows[order[:25]]
        np.testing.assert_array_equal(actual.ranking.scores, scores)
        np.testing.assert_array_equal(actual.ranking.start, start)
        np.testing.assert_array_equal(actual.ranking.order, order)
        np.testing.assert_array_equal(keys[actual.ranking.order], keys[order])
        orders.add(tuple(order))
    assert len(orders) > 1


def test_repeated_rival_shares_archive_votes_but_cannot_occupy_two_ranked_keys():
    models, weights = _models()
    reader = _reader(weights)
    spectra, groups, owners, rows, keys, direct = _roster()
    # Two distinct drawings of the same canonical key also need upstream resolution.
    aliases = keys.copy()
    aliases[rows == 25] = aliases[rows == 24]
    with pytest.raises(ValueError, match="duplicate"):
        reader.score_packed(_Store(), spectra, groups, owners, rows, keys=aliases, direct=direct)
    take = np.r_[3, np.arange(len(owners)), 0]
    owners, rows, keys, direct = (a[take] for a in (owners, rows, keys, direct))
    expected = _reference(models, groups, owners, rows)
    actual = reader.score_packed(_Store(), spectra, groups, owners, rows)
    _check_means(actual.scores, expected, groups, owners)
    with pytest.raises(ValueError):
        reader.score_packed(_Store(), spectra, groups, owners, rows, keys=keys, direct=direct)
