from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import join_proposals as issue


def test_explicit_ownership_and_no_cross_model_read(monkeypatch):
    owned = SimpleNamespace(
        training=False,
        mass=torch.empty((65536, 1024), device="meta"),
        query=SimpleNamespace(out_features=1024),
        log_odds=SimpleNamespace(out_features=9216),
    )
    module = issue.source("structure", issue.STRUCTURE)
    monkeypatch.setattr(module, "load", lambda *_: {"structure": owned, "other": object()})
    assert issue.network("structure", issue.STRUCTURE, None) is owned
    owned.query.out_features = 256
    with pytest.raises(ValueError, match="architecture"):
        issue.network("structure", issue.STRUCTURE, None)
    with pytest.raises(ValueError, match="unknown model"):
        issue.network("other", issue.STRUCTURE, None)
    with pytest.raises(ValueError, match="different Structure"):
        issue.network("structure", "0" * 64, None)


def test_cannot_relabel_fragment_or_db(monkeypatch):
    doc = dict(binding=issue.binding("structure", issue.STRUCTURE))
    monkeypatch.setattr(issue, "read_receipt", lambda *_: doc)
    assert issue.fragment_receipt("structure", "pin") is doc
    doc["binding"]["arm"] = "other"
    with pytest.raises(ValueError, match="fragment model"):
        issue.fragment_receipt("structure", "pin")
    with pytest.raises(ValueError, match="different control"):
        issue.validate_database("structure", issue.STRUCTURE, "0" * 64, None, None, None)


def _cache(start, keys, old):
    from scripts.discovery import join_graphs

    return dict(
        off=np.array([0, len(keys)]),
        exact=np.array(keys, np.int32).reshape(-1, 2),
        old=np.array(old, np.int64),
        packed=np.full((len(keys), join_graphs.WIDTH), start, np.uint8),
    )


def test_exact_reuse_uses_only_current_choices(monkeypatch):
    from scripts.discovery import join_graphs as graphs

    base = _cache(1, [[2, 1]], [0])
    prior = _cache(2, [[1, 1], [2, 1], [4, 1]], [-1, 0, -1])
    control = _cache(3, [[1, 1], [3, 1]], [-1, -1])
    rows = {0: np.array([-3, 0]), 1: np.array([-2, -1]), 2: np.array([], np.int64)}

    def encode(_keys, _length, left, right):
        assert left.tolist() == [23]
        assert right.tolist() == [33]
        return np.full((1, graphs.WIDTH), 4, np.uint8)

    monkeypatch.setattr(graphs.graphs.pack, "encode", encode)
    args = (
        0,
        rows,
        np.array([[1, 1], [3, 1], [5, 1]], np.int32),
        np.array([21, 22, 23]),
        np.array([31, 32, 33]),
        base,
        prior,
        control,
        {"key": None, "length": None},
    )
    assigned, exact, bits, (old, source, reference) = graphs.resolve(*args)
    assert old.tolist() == [-1, 0, -1, -1]
    assert source.tolist() == [0, 1, -1, -1]
    assert reference.tolist() == [0, -1, 1, -1]
    assert exact[:, 0].tolist() == [1, 2, 3, 5]
    assert bits[:, 0].tolist() == [2, 1, 3, 4]
    assert {k: v.tolist() for k, v in assigned.items()} == {0: [1, 3], 1: [0, 2], 2: []}
    prior["old"][1] = -1
    with pytest.raises(ValueError, match="lineage"):
        graphs.resolve(*args)


def test_absent_control_and_empty_inventory():
    from scripts.discovery import join_graphs as graphs

    blank = _cache(0, [], [])
    keys = np.empty((0, 2), np.int32)
    ids = np.array([], np.int32)
    assigned, exact, bits, status = graphs.resolve(0, {0: ids}, keys, ids, ids, blank, blank, None, None)
    assert assigned[0].size == len(exact) == len(bits) == 0
    assert not any(len(x) for x in status)


def test_sharing_physical_graphs_preserves_independent_slots():
    from scripts.discovery.join_prices import requests

    common = dict(owners=np.array([2, 4, 7]), formula=np.array([[1], [1], [1]]), group=np.zeros(3, int))
    a = dict(
        common,
        old=np.full(3, -1),
        prior=np.array([-1, 0, 1]),
        slots=np.array([0, 1, 2]),
        ptr=np.array([0, 2, 2, 3]),
    )
    b = dict(common, old=np.full(3, -1), slots=np.array([0, 2, 1, 2]), ptr=np.array([0, 2, 3, 4]))
    extra, ptr, slots, undo = requests(a, b)
    assert extra.tolist() == [2] and ptr.tolist() == [0, 3, 4, 6]
    assert slots.tolist() == [0, 1, 3, 2, 2, 3]
    values = np.repeat([10, 20, 30], np.diff(ptr)) + slots
    assert values[undo].tolist() == [10, 11, 32, 11, 13, 22, 33]
    a["prior"][0] = 1
    with pytest.raises(ValueError, match="physical"):
        requests(a, b)


def test_reject_shifted_owner_and_cross_model_price():
    from scripts.discovery.join_prices import requests, run

    with pytest.raises(ValueError, match="owner"):
        requests({"owners": np.array([1, 2])}, {"owners": np.array([2, 1])})
    with pytest.raises(ValueError, match="external"):
        run("structure", None, None, "other")


def test_audit_requires_identical_inputs_and_bitwise_same_model_output():
    from scripts.discovery import join_proposal_audit as audit

    owners = np.array([2, 5])
    a = dict(owners=owners, slots=np.array([0, 1, 1]), ptr=np.array([0, 2, 3]), prior=np.array([-1, 0]))
    b = dict(owners=owners, slots=np.array([0, 2]), ptr=np.array([0, 1, 2]))
    prices = (np.array([3, 1, 2], np.float32), np.array([1, 7], np.float32))
    assert audit.overlap(a, b, "prior", prices)["shared"] == 1
    prices[0][1] += 1
    with pytest.raises(ValueError, match="shared price"):
        audit.overlap(a, b, "prior", prices)
    with pytest.raises(ValueError, match="packed feature"):
        audit.validate_features(np.zeros((2, 5)), np.ones((3, 5)), a["prior"])
