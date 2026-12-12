"""Compare full-population scalar reductions with the original frozen operator."""

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_residual, relational
from scripts.discovery import observed_early as early
from scripts.discovery import transfer_prior_lookup


def sites(n):
    out = np.zeros((n, 48, 8), np.uint8)
    for i in range(n):
        size = 1 + i % 48
        out[i, :size, :4] = np.arange(size * 4, dtype=np.uint8).reshape(size, 4) % 13 + 1
        out[i, :size, 3] += 140
        for j in range(size - 1):
            out[i, j, 4 + (j > 0)] = j + 2 + (j % 4) * 64
            out[i, j + 1, 4] = j + 1 + (j % 4) * 64
    return out


def test_signed_colors_and_exact_duplicate_membership():
    x = sites(63)
    result, count = early.codes(x)
    expected = conditional_residual.unique_codes(relational.rooted(torch.from_numpy(x))).numpy()
    for i, row in enumerate(expected):
        np.testing.assert_array_equal(np.sort(result[i, : count[i]]), np.sort(row[row > 0]))
    x[0, 0, 4] = 62
    with pytest.raises(ValueError, match="neighbor"):
        early.codes(x)


def test_aggregated_energies_per_owner_equal_direct_scoring():
    vocab = early.VOCAB
    a = torch.arange(5 * vocab, dtype=torch.float32).reshape(vocab, 5) / 1e5
    b = torch.linspace(-0.1, 0.1, 6 * vocab).reshape(2, -1)
    w = torch.linspace(-0.4, 0.1, 45)
    models = (conditional_residual.Memory(a, b), torch.tensor([3, 4]), {"joint": {"coeff": w}})
    observations = np.zeros((2, 96, 16), np.float32)
    observations[:, 0, 0] = [3, 4]
    observations[:, 0, 3] = 1
    table = early.scalar_table(models, observations)
    x = sites(12)
    code, count = early.codes(x)
    address = np.array([0, 3, 4, 7, 11])
    out = np.zeros(8, np.float32)
    early.accumulate(
        out,
        code,
        count,
        table,
        address,
        np.array([0, 1]),
        np.array([4, 5]),
        np.array([0, 4]),
        np.array([0, 1]),
    )
    direct = conditional_residual.unique_codes(relational.rooted(torch.from_numpy(x)))
    reference = models[0].summarize(direct[np.stack([address[:4], address[1:]])], torch.eye(2))
    np.testing.assert_allclose(out, (reference @ w[1:33]).numpy().ravel(), rtol=2e-6, atol=2e-5)


def test_packed_public_and_fitted_coefficients():
    rows = np.arange(256 * 7, dtype=np.uint8).reshape(256, 7)
    rows[:, 6] %= 64
    coeff = np.linspace(-0.5, 1.0, 12, dtype=np.float32)
    pub = early.public_prices(rows, early.public_table(coeff))
    np.testing.assert_allclose(pub, transfer_prior_lookup.decode(rows) @ coeff, rtol=1e-6, atol=2e-6)
    rows[0, 6] = 64
    with pytest.raises(ValueError):
        early.public_prices(rows, early.public_table(coeff))
