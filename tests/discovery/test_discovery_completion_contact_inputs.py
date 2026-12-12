import numpy as np
import torch

from casmi.inverse import completion_contact_model as law
from scripts.discovery.rel_completion_fit_contact_inputs import split


def test_intervention_excludes_hypothetical_answer_from_all_summaries():
    g = torch.Generator().manual_seed(3)
    x = torch.rand((3, 129, 8), generator=g)
    x[..., -1] = 1
    x[..., 5:7] *= 32
    excluded = torch.tensor([0, 71, 128])
    before = law.features(law.menu(x, excluded))
    x[torch.arange(3), excluded] *= 12345
    x[:, :, [0, 1, 3]] += 1.5
    after = law.features(law.menu(x, excluded))
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-6)


def test_hard_groups_and_training_mass():
    family = np.array([5, 7, 3, 2, 7, 5, 5, 2, 3, 42])
    assert np.array_equal(split(family[::-1])[::-1], split(family))
    for k in np.unique(family):
        assert len(np.unique(split(family)[family == k])) == 1
    known = torch.tensor([True] * 10 + [False] * 3)
    w = law.mixture(known)
    assert w[0, ~known].sum() == 0 and w[1, known].sum() == 0
    torch.testing.assert_close(w[2, known].sum(), w[2, ~known].sum())
    torch.testing.assert_close(w.sum(1).square() / w.square().sum(1), w.sum(1))
    v = law.case_control(known)
    torch.testing.assert_close(v[:, :13].sum(1), v[:, 13:].sum(1))
