from itertools import permutations

import numpy as np
import pytest
import torch

from scripts.discovery import measurement_assignment as exchange


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_exact_components_and_gradients(n):
    x = torch.sin(torch.arange(2 * n * n, dtype=torch.double)).reshape(2, n, n).requires_grad_()
    out = exchange.loss(x)
    z = x.log_softmax(-1)
    separate = torch.stack([z[:, range(n), cols].sum(-1) for cols in permutations(range(n))])
    distinct = -separate.logsumexp(0) / n
    conditional = -separate.log_softmax(0)[0] / n
    torch.testing.assert_close(out.distinct, distinct)
    torch.testing.assert_close(out.assignment, conditional)
    for actual, oracle in [(out.distinct, distinct), (out.assignment, conditional)]:
        lhs, rhs = [torch.autograd.grad(v.sum(), x, retain_graph=True)[0] for v in (actual, oracle)]
        torch.testing.assert_close(lhs, rhs)


def test_offsets_and_individual_failure():
    # Both prefer the first drawing, while conditional assignment is nearly perfect.
    x = torch.tensor([[[20.0, 0], [1, 0]]])
    result = exchange.loss(x)
    assert result.assignment < 1e-6 and result.individual > 0.5
    corrected = exchange.loss(x + torch.tensor([[[0.0, 4]]]))
    torch.testing.assert_close(corrected.assignment, result.assignment)
    assert corrected.individual < 0.05
    shifted = exchange.loss(x + torch.tensor([[[-50], [93.0]]]))
    torch.testing.assert_close(shifted.individual, result.individual)
    torch.testing.assert_close(shifted.distinct, result.distinct)
    complete = exchange.loss(torch.zeros(1, 8, 8, dtype=torch.bfloat16))
    assert complete.assignment.item() == pytest.approx(np.log(40320) / 8)
    assert complete.individual.item() == pytest.approx(np.log(8))


@pytest.mark.parametrize("x", [torch.ones(1, 2, 1), torch.ones(1, 9, 9), torch.tensor([[[torch.nan]]])])
def test_invalid_assignment(x):
    with pytest.raises(ValueError):
        exchange.loss(x)


def test_formulas_and_disjoint_components():
    a, b = exchange.pairs(np.array([[1, 2], [1, 2], [2, 1], [1, 2], [2, 1]]), np.array([1, 1, 2, 3, 4]))
    assert set(zip(a, b, strict=True)) == {(0, 3), (1, 3), (2, 4)}
    a, b = exchange.pairs(np.array([[1], [2]]), np.array([1, 2]))
    assert len(a) == len(b) == 0


def test_settings_count_multiplicity_and_unknowns():
    # 0,1 same settings in reverse order. 2 shares one, 3 an extra repeat.
    # 4,5 are both unknown. 6 differs by source. 7 has different collision.
    ce = np.array([10, 20, 20, 10, 10, 10, 20, 10, np.nan, np.nan, 10, 30], float)
    lib = np.zeros(len(ce), int)
    lib[10] = 1
    off = np.array([0, 2, 4, 5, 8, 9, 10, 11, 12])
    a, b = np.array([0, 0, 0, 4, 4, 0, 0]), np.array([1, 2, 3, 5, 2, 6, 7])
    ids = np.zeros_like(lib)
    out = exchange.contexts(a, b, off, lib, ids, ids, ce[:, None])
    assert out.carrier.tolist() == [True, True, True, True, True, False, True]
    assert out.energy.tolist() == [True, True, True, False, False, False, False]
    assert np.array_equal(out.bundle[4:6], [-1, -1])
    assert out.bundle[0] == out.bundle[1] >= 0
    assert len(set(out.bundle[[0, 2, 3, 4, 6, 7]])) == 6
