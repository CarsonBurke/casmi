import numpy as np
import pytest
import torch

from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search_regime_fit as fit


def problem(counts, target):
    counts = torch.as_tensor(counts)
    owner = torch.arange(len(counts)).repeat_interleave(counts)
    return model.Fit.from_arrays(
        torch.zeros(len(owner), dtype=torch.float64), owner, counts, torch.as_tensor(target)
    )


def test_signed_shards_match_dense_and_preserve_missing():
    parts = [
        (torch.arange(15, dtype=torch.float64).reshape(5, 3) / 8, problem([1, 4], [0, 2])),
        (torch.arange(12, dtype=torch.float64).reshape(4, 3) / -4, problem([2, 2], [0, -1])),
    ]
    complete = problem([1, 4, 2, 2], [0, 2, 0, -1])
    x = torch.cat([p[0] for p in parts])
    w = torch.tensor([0.1, -0.7, 0.2], dtype=torch.float64)
    for a, b in zip(fit.aggregate(parts, w), model.derivatives(x, complete, w), strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
    actual, _ = fit.solve(parts, (0, 2), 3)
    reference, _ = model.solve(x[:, [0, 2]], complete)
    torch.testing.assert_close(actual[[0, 2]], reference)
    assert actual[1] == 0


def test_assign_declared_positions_and_check_owner():
    c = np.array([2, 1, 2])
    full = np.array([4, 8, 3])
    answer = np.array([1, -1, 0])
    positions = np.array([0, 3, 4, 13, 14])
    assert fit.assign(c, full, positions, answer).tolist() == [3, -1, 1]
    positions[3] = 11
    with pytest.raises(ValueError, match="misplaced"):
        fit.assign(c, full, positions, answer)


def test_block_coverage():
    lengths = np.array([2, 1, 5, 1, 4, 7])
    x = list(fit.blocks(lengths, 5))
    assert [i for a, b in x for i in range(a.start, a.stop)] == list(range(len(lengths)))
    assert all(lengths[a].sum() == b.stop - b.start for a, b in x)
