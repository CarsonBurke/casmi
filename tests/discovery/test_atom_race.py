import torch

from scripts.discovery.atom_ion_train import draw
from scripts.discovery.atom_race import race, rates


def test_threshold_likelihood():
    # Target 2 and first two arrivals 1,3. The excluded set is exactly {0,4}.
    w = torch.tensor([[0.2, 0.3, 1.0, 0.1, 0.5]], dtype=torch.float64)
    mask, adjust = race(w, torch.tensor([2]), 3, clocks=w * torch.tensor([[7.0, 1.0, 10.0, 2.0, 4.0]]))
    assert mask.tolist() == [[False, True, True, True, False]]
    probs = 1 - (-4 * w[mask]).exp()
    outside = w[~mask].sum()
    density = torch.stack(
        [probs[torch.arange(3) != i].prod() * outside * (-4 * outside).exp() for i in range(3)]
    )
    torch.testing.assert_close(adjust[mask].softmax(0), density / density.sum())


def test_padded_and_permuted_sets():
    x = torch.arange(24).float().view(2, 12)
    valid = x >= 9
    target = torch.tensor([9, 0])
    w = rates(x, valid)
    assert w[0, -1] == 1 and not w[~valid].any()
    mask, adjustment = race(w, target, clocks=torch.ones_like(w))
    assert mask.sum(1).tolist() == [3, 8]
    assert not adjustment[0].any() and torch.isfinite(adjustment).all()
    slots = draw(torch.arange(2), target, x, torch.zeros_like(x), mask)
    assert torch.equal(slots[:, 0], torch.tensor([9, 12]))
    assert torch.equal(slots[slots >= 0].sort().values, mask.flatten().nonzero().flatten())
