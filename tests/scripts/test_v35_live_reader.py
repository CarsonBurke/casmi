"""Synthetic packed and raw inputs exercising the real V34/V35 readers together."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.v34 import serving
from casmi.v34.physical_grid import PhysicalGrid
from casmi.v35 import ranking
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v34 import raw_reader_check, slate_model
from scripts.v34.raw_reader import RawReader
from scripts.v35.live_reader import LiveReader


class Store:
    status = np.arange(50, dtype=np.int8) % 2

    def __len__(self):
        return len(self.status)


@pytest.fixture(scope="module")
def weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        buffer = io.BytesIO()
        torch.save({arm: PeakCompetition(arm).state_dict() for arm in ARMS}, buffer)
    payload = buffer.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


def _evidence(ids, rows):
    rows, ids = np.unique(np.stack((rows, ids)), axis=1)
    length = ids % 3
    off = np.r_[0, length.cumsum()]
    g = np.column_stack([ids - rows, rows / 6, ids / 10, rows / 4]).astype("f")
    obs = np.zeros((off[-1], 16), dtype=np.float32)
    obs[:, 0] = 1
    obs[:, 1] = np.repeat(0.3 + rows / 100, length)
    obs[:, 4] = 0.4
    obs[:, 7] = 0.5
    obs[:, 14:] = np.repeat(g[:, 1::-1], length, axis=0)
    return PhysicalGrid(ids, rows, off, torch.from_numpy(obs), torch.from_numpy(g))


@pytest.fixture
def reader(weights):
    # The caller normally loads a sealed raw package. Supply its same methods
    # with an in-memory Forward double and synthetic projection coefficients.
    raw = RawReader.__new__(RawReader)
    raw.model = object()
    raw.device = "cpu"
    raw.adducts = ["[M+H]+", "[M-H]-"]
    raw._projection = slate_model
    names = slate_model._LAYOUT
    raw.issuer = SimpleNamespace(
        names=names,
        scale=np.ones(len(names)),
        beta=np.linspace(0.01, 0.2, len(names)),
        shared=np.arange(len(names)) % 2 == 0,
    )
    raw.calls = []

    def forward(model, store, spectra, ids, rows, device, **options):
        assert model is raw.model and device == raw.device
        assert options == {"graph_first": True, "fragments": 131071, "instances": 511}
        raw.calls.append((tuple(ids), tuple(rows)))
        return _evidence(ids, rows)

    raw._score_unique = forward
    return LiveReader(raw, *weights)


def test_complete_multiblock_replay_and_permutation(reader, monkeypatch):
    # Exercise a real scheduler with a small work budget. Zero scans and zero
    # ions are different states. The first owner also has a repeated drawing.
    original = serving.blocks
    monkeypatch.setattr(serving, "blocks", lambda *args: original(*args, limit=6))
    groups = [[4, 1], [], [0], [3, 2]]
    owner = np.array([2, 0, 1, 3, 0, 2, 0, 3, 2])
    rows = np.array([1, 5, 4, 0, 5, 3, 2, 7, 7])
    args = Store(), SimpleNamespace(kept=np.ones(5)), groups
    expected = reader.raw.score_packed(*args, owner, rows)
    calls = reader.raw.calls.copy()
    reader.raw.calls.clear()
    out, ranks = reader.score_packed(*args, owner, rows)
    assert ranks is None and set(out) == set(expected) | set(ARMS)
    assert reader.raw.calls == calls and len(calls) == 3
    for name, values in expected.items():
        assert out[name].tobytes() == values.tobytes()
    np.testing.assert_array_equal(out["n_scans"], [1, 2, 0, 2, 2, 1, 2, 2, 1])
    for name in serving.SCORES + ARMS:
        assert out[name].dtype == np.float64
        np.testing.assert_array_equal(np.isnan(out[name]), owner == 1)
        assert np.isfinite(out[name][owner != 1]).all()
        assert out[name][1] == out[name][4]
    perm = np.array([2, 7, 0, 5, 8, 3, 4, 6, 1])
    again = reader.score_packed(*args, owner[perm], rows[perm])
    for name in out:
        np.testing.assert_array_equal(again.scores[name], out[name][perm])


def test_raw_observations_use_original_measured_domains_and_scan_rules(reader):
    from casmi.forward.serve_scorer import _map_domain_name

    scans, roster = raw_reader_check.fixtures()
    scans = scans.with_columns(pl.lit("unused").alias("unrelated"))
    rows = np.array([2, 1, 1, 2, 0, 0, 2, 1])
    ids = roster["molecule_id"].to_list()
    observed = []
    forward = reader.raw._score_unique

    def measure(model, store, spectra, *args, **kwargs):
        observed.append(spectra.domain_id.tolist())
        return forward(model, store, spectra, *args, **kwargs)

    reader.raw._score_unique = measure
    actual = reader.score(scans, Store(), ids, rows)
    instruments = ("timsTOF", "Orbitrap", "QTOF", "Orbitrap")
    assert observed == [[_map_domain_name(k) for k in instruments]]
    np.testing.assert_array_equal(actual.scores["n_scans"], [1, 2, 0, 2, 1, 2, 1, 2])
    with pytest.raises(ValueError, match="unknown query"):
        reader.score(scans, Store(), ["missing"], [1])
    with pytest.raises(ValueError, match="acquisition"):
        reader.score(scans.drop("precursor_mz"), Store(), ids, rows)
    assert len(reader.raw.calls) == 1


def test_no_scans_keep_incumbent_order_without_running_forward(reader):
    out, ranks = reader.score_packed(
        Store(),
        SimpleNamespace(kept=[]),
        [[], []],
        [1, 0, 1],
        [2, 0, 1],
        keys=["B", "B", "A"],
        direct=np.array([2.0, 0.0, 2.0]),
    )
    assert not reader.raw.calls
    assert (out["n_scans"] == 0).all()
    assert all(np.isnan(out[k]).all() for k in serving.SCORES + ARMS)
    np.testing.assert_array_equal(ranks.order, [1, 2, 0])
    np.testing.assert_array_equal(ranks.start, [0, 1, 3])
    assert not ranks.order.flags.writeable and not ranks.scores.flags.writeable


def test_width_is_distinct_live_rivals_and_checked_before_any_block(reader):
    args = Store(), SimpleNamespace(kept=[1, 1]), [[0], [1]], [0] + [1] * 43
    with pytest.raises(ValueError, match="42"):
        reader.score_packed(*args, [0, *range(43)])
    assert not reader.raw.calls
    result = reader.score_packed(*args, [0, *range(42), 41])
    assert result.scores["full"][-1] == result.scores["full"][-2]
    assert np.isfinite(result.scores["full"]).all()
    result = reader.score_packed(Store(), SimpleNamespace(kept=[]), [[]], [0] * 43, list(range(43)))
    assert np.isnan(result.scores["full"]).all() and len(reader.raw.calls) == 1


def test_invalid_roster_or_rank_contract_stops_before_forward(reader):
    args = Store(), SimpleNamespace(kept=[1]), [[0]], [0, 0], [0, 1]
    ranking = dict(keys=["AA", "BB"], direct=np.ones(2))
    for bad in (
        dict(keys=["AA", "BB"]),
        dict(ranking, challenger="n_scans"),
        dict(ranking, direct=np.ones(3)),
        dict(ranking, direct=np.ones(2, np.float32)),
        dict(ranking, direct=[np.nan, 12.0]),
        dict(ranking, keys=["AA", "AA"]),
        dict(ranking, limit=0),
    ):
        with pytest.raises(ValueError):
            reader.score_packed(*args, **bad)
    with pytest.raises(ValueError, match="Missing candidate"):
        reader.score_packed(*args[:2], [[0], []], [0], [2])
    assert not reader.raw.calls


def test_bound_incumbent_survives_caller_mutation_and_multiple_challengers():
    start = np.array([0, 2, 3])
    direct = np.array([7.0, 1.0, 4.0])
    incumbent = ranking.validate(start, ["A", "B", "A"], direct)
    start[1] = 1
    direct[:] = np.nan
    valid = np.ones(3, dtype=bool)
    first = incumbent.apply(np.array([0.0, 1.0, 0.0]), valid)
    second = incumbent.apply(np.zeros(3), valid)
    np.testing.assert_array_equal(first.order, [1, 0, 2])
    np.testing.assert_array_equal(first.scores, [1, 7, 4])
    np.testing.assert_array_equal(second.order, [0, 1, 2])
    np.testing.assert_array_equal(second.scores, [7, 1, 4])
