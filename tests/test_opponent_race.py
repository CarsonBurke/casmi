import json

import numpy as np
import torch

from scripts.discovery import opponent_race as run


def test_queue_selection():
    pair = np.zeros((3, 10, 11))
    same = np.zeros((3, 10), bool)
    same[:, 0] = True
    same[1, [2, 5]] = True
    same[2] = True
    pair[:, [0, 4, 5, 9], :2] = 1
    pair[:, 4, 6] = 1
    q = run.queue.choose(pair, same)
    run.queue.check(q, same)
    assert q.tolist() == [[255] * 4, [5, 2, 255, 255], [5, 9, 1, 2]]


def test_rates_offsets_and_support():
    valid = torch.ones((2, 12), dtype=torch.bool)
    valid[:, -1] = False
    q = torch.tensor([[255] * 4, [8, 7, 255, 255]], dtype=torch.uint8)
    rank = run.rates(valid, q, "rank")
    treat = run.rates(valid, q, "balanced")
    premium = torch.zeros_like(rank)
    premium[1, [0, 8, 7]] = torch.tensor([1.5, 0.95, 0.75])
    torch.testing.assert_close(treat, rank + premium)
    assert torch.equal(treat > 0, valid)
    truth = torch.tensor([10, 10])
    mask, adj = run.horizon.supply.atom_race.race(treat, truth, clocks=torch.ones_like(rank))
    assert mask[1, 7:9].all() and not mask[0, 7:9].any()
    assert mask[:, 10].all() and (mask.sum(1) == 8).all()
    assert (adj[~mask] == 0).all()
    threshold = (1 / treat).masked_fill(mask, torch.inf).amin(1, keepdim=True)
    expected = -(1 - (-threshold * treat).exp()).log()
    torch.testing.assert_close(adj[mask], expected[mask])


def test_binding_and_width(monkeypatch):
    for arm in run.ARMS:
        spec = run.recipe(arm)
        identity = run.issue.binding(spec, "x")
        assert json.loads(json.dumps(identity)) == identity
        assert len(run.source.names(spec)) == len(spec.UPDATES) == 7
        assert not run.issue.deployment(spec)
    monkeypatch.setattr(run.twin.Reader, "molecules", lambda self, g: g)
    net = run.Reader.__new__(run.Reader)
    table = (None, torch.arange(5), None)
    raw, price = net.molecules(table)
    assert raw is table and not price.any() and price.shape == (5,)
    priced = (table, price + 1)
    assert net.molecules(priced) is priced
