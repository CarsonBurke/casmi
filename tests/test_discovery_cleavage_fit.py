import numpy as np
import pytest
import torch

from scripts.discovery import cleavage_fit as fit


@pytest.mark.parametrize("n,batch", [(31, 8), (8, 8), (1, 8), (205, 32)])
def test_budgeted_schedule_hits_each_owner_once(n, batch):
    cost = np.random.default_rng(19).integers(0, 500, size=(n, 2))
    ids, active, cap = fit.schedule(cost, 3, batch)
    assert ids.shape == active.shape and ids.shape[0] == 3
    assert (cost[ids].sum(2) <= cap).all()
    assert (ids >= 0).all() and (ids < n).all() and ids.dtype == np.int32
    for e in range(3):
        assert sorted(ids[e][active[e]]) == list(range(n))
    assert np.array_equal(ids, fit.schedule(cost, 3, batch)[0])


def test_unreachable_neither_charged_nor_given_a_rank_gradient():
    z = torch.tensor([[2.0, 1.0], [-torch.inf, 2.0], [1.0, 2.0], [1.0, -torch.inf]], requires_grad=True)
    out = fit.objective(z, torch.tensor([1, 2, 0, 0]), torch.tensor([True, True, False, True]))
    assert out[1:].tolist() == [1.0, 2.0]
    torch.testing.assert_close(out[0], -z[0].log_softmax(0)[1])
    out[0].backward()
    assert torch.isfinite(z.grad).all() and not z.grad[1:].any()
