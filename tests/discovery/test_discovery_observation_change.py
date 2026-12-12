import numpy as np
import torch
from scipy.sparse import csr_matrix

from scripts.discovery import observation_change as obs


def test_common_intersection_retains_sign_and_zeros():
    x = csr_matrix([[2.0, 1.0, 0.0, 3.0], [1.0, 0.0, 1.0, 0.0]])
    y = csr_matrix([[1.0, 4.0, 2.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    diff = obs.common_change(x, y)
    np.testing.assert_array_equal(diff.toarray(), [[1, -3, 0, 0], [0, 0, 0, 0]])


def test_mixed_effects_are_symmetric():
    def scorer(z):
        return z[:, 0] * z[:, 1]

    x = torch.tensor([[2.0, 3.0]])
    y = torch.tensor([[1.0, 0.0]])
    shift = torch.tensor([[1.0, 0.0]])
    a, b, shared = obs.attribution(scorer, x, y, shift)
    assert shared.item() == 1.5 and (a - b - shared).item() == 4.5
    assert obs.attribution(scorer, y, x, -shift)[-1].item() == -1.5


def test_integrated_contributions_match_analytic_values():
    x = csr_matrix([[2.0, 3.0, 1.0]])
    y = csr_matrix([[1.0, 0.0, 1.0]])
    mass = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    ix, effect = obs.integrated(lambda t: t[:, 0] * t[:, 1], x, y, mass)
    np.testing.assert_allclose(dict(zip(ix.tolist(), effect.tolist(), strict=True))[0], 5)
    np.testing.assert_allclose(effect.sum(), 14)


def test_pooled_split_conserves_mass_and_exchange():
    a = torch.tensor([[1.0, 3.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[5.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 2.0]])
    delta = obs.pooled_shift(a, b)
    torch.testing.assert_close(delta, -obs.pooled_shift(b, a))
    shift = delta[:, None] * torch.tensor([1.0, -1.0])
    left, right = a + shift, b - shift
    torch.testing.assert_close(left.sum(1), a.sum(1))
    torch.testing.assert_close(right.sum(1), b.sum(1))
    torch.testing.assert_close(left + right, a + b)
    torch.testing.assert_close(left[:, 0] * right[:, 1], left[:, 1] * right[:, 0])
