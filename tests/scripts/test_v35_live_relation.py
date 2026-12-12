"""Synthetic ragged Forward blocks, with an independent scan-major issue and rank oracle."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.v34 import serving
from casmi.v34.physical_grid import PhysicalGrid
from casmi.v35.relational import ARMS, Relation
from scripts.v34 import raw_reader_check, slate_model
from scripts.v34.raw_reader import RawReader
from scripts.v35 import live_relation, relation_issue, submit_contract


def _serialize(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


@pytest.fixture(scope="module")
def weights():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(419)
        models = {arm: Relation(arm) for arm in ARMS}
        models["recycled"].recycle.weight.normal_(0, 0.05)
        payload = _serialize({arm: model.state_dict() for arm, model in models.items()})
    return payload, {arm: m.double().eval().requires_grad_(False) for arm, m in models.items()}


def test_verify_before_decoding_and_reject_invalid_fitted_state(weights, monkeypatch):
    (payload, pin), _ = weights
    calls = []
    decode = torch.load

    def load(*a, **kw):
        calls.append(kw)
        return decode(*a, **kw)

    monkeypatch.setattr(torch, "load", load)
    for data in (payload[:-1], bytearray(payload)):
        with pytest.raises(ValueError, match="digest"):
            live_relation.load(data, pin, "cpu")
    assert not calls
    live_relation.load(payload, pin, "cpu")
    assert calls == [{"weights_only": True, "map_location": "cpu"}]
    state = decode(io.BytesIO(payload), map_location="cpu", weights_only=True)
    with pytest.raises(ValueError, match="roster"):
        live_relation.load(*_serialize(dict(reversed(state.items()))), "cpu")
    w = state["paired"]["edge.weight"]
    for invalid in (w.double(), w[:1], w * float("nan"), w.clone().requires_grad_(), w.T.contiguous().T):
        state["paired"]["edge.weight"] = invalid
        with pytest.raises(ValueError, match="Invalid fitted"):
            live_relation.load(*_serialize(state), "cpu")


def _evidence(scan, row):
    # 24 and 25 tie everywhere. 8 and 9 have identical globals but distinct ions.
    j = 24 if row == 25 else row
    k = 8 if j == 9 else j
    g = np.array([-k / 2 - scan, -k / 4, (k % 4) / 5, -scan / 2], dtype="f")
    ions = np.zeros(((0, 48, 2, 0, 3, 2)[scan], 16), "f")
    p = (j + np.arange(len(ions))) % 7 / 8
    ions[:, 0] = p > 0
    ions[:, 1] = ions[:, 4] = p
    ions[:, 5] = np.log(np.where(p > 0, p, 1))
    ions[:, 6] = p == 0
    ions[:, 7] = 1 / max(len(ions), 1)
    ions[:, 9] = j / 5 - 2
    ions[:, 14:] = g[1::-1]
    return ions, g


def _arrays(pairs):
    ions, g = zip(*(_evidence(*p) for p in pairs), strict=True)
    return np.r_[0, np.cumsum(list(map(len, ions)))], np.concatenate(ions), np.stack(g)


class Store:
    status = np.arange(50, dtype=np.int8) % 2

    def __len__(self):
        return len(self.status)


@pytest.fixture
def reader(weights):
    raw = RawReader.__new__(RawReader)
    raw.model, raw.device, raw._projection, raw.calls = object(), "cpu", slate_model, []
    names = slate_model._LAYOUT
    raw.issuer = SimpleNamespace(
        names=names,
        scale=np.ones(len(names)),
        beta=np.linspace(0.01, 0.1, len(names)),
        shared=np.arange(len(names)) % 2 == 0,
    )

    def forward(model, store, spectra, ids, rows, device, **kw):
        assert model is raw.model and device == "cpu"
        assert kw == dict(graph_first=True, fragments=131071, instances=511)
        raw.calls.append((tuple(ids), tuple(rows)))
        pairs = sorted(set(zip(ids, rows, strict=True)), key=lambda p: p[::-1])
        scan, row = np.asarray(pairs).T
        off, obs, g = _arrays(pairs)
        return PhysicalGrid(scan, row, off, torch.from_numpy(obs), torch.from_numpy(g))

    raw._score_unique = forward
    return live_relation.LiveRelation(raw, *weights[0])


def _roster():
    groups = [[4, 1, 0], [], [2, 5], [3]]
    owners = np.repeat(np.arange(4), [42, 2, 3, 1])
    rows = np.r_[np.arange(42), 2, 7, 8, 9, 42, 10]
    perm = np.random.default_rng(58).permutation(len(owners))
    return Store(), SimpleNamespace(kept=np.ones(6)), groups, owners[perm], rows[perm]


def _reference(groups, owners, rows):
    # Intentionally reverse within each scan and construct the lookup by pairs.
    votes = [[(s, r) for s in groups[o]] for o, r in zip(owners, rows, strict=True)]
    pairs = sorted({v for slot in votes for v in slot}, key=lambda p: (p[0], -p[1]))
    off, ions, g = _arrays(pairs)
    start = np.r_[0, np.unique([s for s, _ in pairs], return_counts=True)[1].cumsum()]
    data = {"start": start, "ion_off": off, "obs": ions, "global": g}
    index = {v: i for i, v in enumerate(pairs)}
    return data, [[index[v] for v in slot] for slot in votes]


def test_exact_ragged_logits_and_no_metadata(weights):
    payload, original = weights
    data, _ = _reference(*_roster()[2:])
    expected = relation_issue.predict(original, data, "cpu")[0]
    rng = torch.random.get_rng_state()
    models = live_relation.load(*payload, "cpu")
    assert torch.equal(torch.random.get_rng_state(), rng)
    actual = live_relation.score(models, data, "cpu")
    assert tuple(actual) == ARMS
    for arm in ARMS:
        assert actual[arm].dtype == np.float64
        assert actual[arm].tobytes() == expected[arm].tobytes()
    with pytest.raises(ValueError, match="fields"):
        live_relation.score(models, dict(data, target=0), "cpu")
    models["local"].train()
    with pytest.raises(ValueError, match="frozen"):
        live_relation.score(models, data, "cpu")


def _rank(owners, keys, direct, scores):
    order, start, post = [], [0], direct.copy()
    for owner in range(4):
        incumbent = sorted(np.flatnonzero(owners == owner), key=lambda i: (-direct[i], keys[i]))
        final = sorted(incumbent, key=lambda i: -scores[i] if np.isfinite(scores[i]) else 0)
        post[final] = direct[incumbent]
        order.extend(final[:25])
        start.append(len(order))
    return post, np.array(order), np.array(start)


def _weak_order(values):
    return np.sign(np.subtract.outer(values, values))


def test_shared_blocks_registered_means_and_exact_tie_at_cutoff(weights, reader, monkeypatch):
    original = serving.blocks
    monkeypatch.setattr(serving, "blocks", lambda *a: original(*a, limit=7))
    store, packed, groups, owners, rows = args = _roster()
    control = reader.raw.score_packed(*args)
    calls = reader.raw.calls.copy()
    assert len(calls) == 2
    keys = np.array([f"K{50 - r:02}" for r in rows])
    direct = np.where(owners == 0, 1.0, rows.astype(float))
    data, votes = _reference(groups, owners, rows)
    original_scores = relation_issue.predict(weights[1], data, "cpu")[0]
    for arm, values in original_scores.items():
        reader.raw.calls.clear()
        actual, rank = reader.score_packed(*args, keys=keys, direct=direct, challenger="relation_" + arm)
        assert reader.raw.calls == calls
        for name, v in control.items():
            assert v.tobytes() == actual[name].tobytes()
        expected = np.array([values[v].mean() if v else np.nan for v in votes])
        scores = actual["relation_" + arm]
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-11, equal_nan=True)
        for owner in (0, 2, 3):
            live = owners == owner
            np.testing.assert_array_equal(_weak_order(scores[live]), _weak_order(expected[live]))
        assert np.ptp(scores[np.isin(rows, [24, 25])]) == 0
        assert rows[rank.order[24]] == 25 and 24 not in rows[rank.order[:25]]
        for a, b in zip(rank, _rank(owners, keys, direct, expected), strict=True):
            np.testing.assert_array_equal(a, b)
    # A repeated drawing shares the original votes even when the slot order flips.
    repeat = np.r_[np.flatnonzero(rows == 24), np.arange(len(rows))[::-1]]
    again, rank = reader.score_packed(store, packed, groups, owners[repeat], rows[repeat])
    assert rank is None
    for key in actual:
        np.testing.assert_array_equal(again[key], actual[key][repeat])


def test_bad_roster_and_conflicting_keys_fail_before_forward(reader):
    args = Store(), SimpleNamespace(kept=[1]), [[0]], [0] * 43, np.arange(43)
    with pytest.raises(ValueError, match="42"):
        reader.score_packed(*args)
    args = Store(), SimpleNamespace(kept=[1, 1]), [[0], [1]], [0, 1], [1, 1]
    with pytest.raises(ValueError, match="Conflicting"):
        reader.score_packed(*args, keys=["A", "B"], direct=np.ones(2))
    with pytest.raises(ValueError, match="challenger"):
        reader.score_packed(*args, challenger="full")
    assert not reader.raw.calls


def test_raw_table_scores_are_outside_the_csv_contract(reader):
    reader.raw.adducts = ["[M+H]+", "[M-H]-"]
    observations, roster = raw_reader_check.fixtures()
    # Omit the repeated last drawing for a ranked call.
    rows = np.array([2, 1, 1, 2, 0, 0, 2])
    keys = [chr(65 + row) * 14 for row in rows]
    direct = np.ones(len(rows))
    slots = (
        roster.head(len(rows))
        .with_row_index("slot")
        .with_columns(pl.Series("key", keys), pl.Series("direct", direct))
    )
    result = reader.score(observations, Store(), slots["molecule_id"], rows, keys=keys, direct=direct)
    assert len(reader.raw.calls) == 1
    np.testing.assert_array_equal(result.scores["n_scans"], [1, 2, 0, 2, 1, 2, 1])
    owners = tuple(observations["molecule_id"].unique(maintain_order=True))
    with pytest.raises(ValueError, match="Expected ranked reader"):
        submit_contract._check_slots(slots, owners, result, "relation_recycled")
