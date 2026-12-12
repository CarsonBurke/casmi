"""The global denominator must include singleton and rare graph competitors unchanged."""

import numpy as np
import torch

from casmi.inverse import novel_graph as law


def test_mle_matches_exact_unpadded_differentiation():
    ptr = torch.tensor([0, 1, 4, 6])
    truth = torch.tensor([0, 2, 5])
    owners = torch.tensor([0, 1, 1, 1, 2, 2])
    z = torch.tensor(
        [[22.0, 0.1, 5.0, 2.0, -3.0, 0.01], [-50.0, 1.0, -0.5, 2.0, 3.0, 1.0]], requires_grad=True
    )
    loss, p = law.distribution(z, ptr, truth, owners, 4)
    independent = torch.stack(
        [z[:, a:b].logsumexp(-1) - z[:, truth[i]] for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:]))], dim=1
    )
    torch.testing.assert_close(loss, independent)
    grad = torch.autograd.grad(independent.sum(), z)[0]
    expected = p.detach().clone()
    expected[:, truth] -= 1
    torch.testing.assert_close(grad, expected)
    np.testing.assert_allclose(law.gate(z.T.detach(), ptr.numpy()), p.detach().T.log().numpy(), atol=1e-6)
    assert loss[:, 0].abs().max() == 0


def test_donor_evidence():
    raw = torch.ones(2, 50)
    cost = torch.tensor([3.0, 4.0])
    parent = torch.zeros(2, len(law.SOURCES))
    parent[:, 0] = torch.tensor([1.0, 5.0])
    parent[:, 1:3] = 1.0
    extra = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.6, 0.2, 7.3, 3.0, 5.0, 0.0, 1.0]])
    rows = law.prepare(raw, cost, parent, cost, extra, torch.tensor([False, True]))
    assert rows.shape == (2, 88)
    torch.testing.assert_close(rows[:, law.RAW - 1], torch.full((2,), 20.0))
    torch.testing.assert_close(law.anchor(rows), torch.tensor([5.0, 6.0]))
    assert rows[0, law.MULTIPLE : law.MULTIPLE + 8].abs().sum() == 0
    assert rows[1, law.MULTIPLE + 4] == -2.0
    assert rows[:, -1].sum() == 2


def test_exact_masked_fit():
    y = torch.tensor([False, True, False, True, False, True, False, True])
    slot = torch.arange(8) * 4
    ptr = torch.cat((slot, torch.tensor([32])))
    x = torch.zeros((32, law.D))
    x[slot, 0] = 1.0
    x[slot + 1, 1] = 1.0
    x[slot + 2, 2] = 1.0
    x[slot + 3, 3] = 1.0
    theta, report = law.fit(x, ptr, slot, y, 4, verify=True)
    before, after, curve, _ = np.array(report["trace"])
    assert np.all(after <= before)
    assert after[0] < 0.25 * before[0]
    assert after[law.ARMS.index("no_topology")] == before[0]
    assert np.all(curve < 1e-5)
    assert (theta * (1 - law.masks(x.device))).abs().amax() == 0
