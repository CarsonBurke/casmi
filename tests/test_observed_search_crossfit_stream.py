from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search_crossfit_stream as stream


def test_complete_partition_removes_declared_and_previously_covered():
    out = np.full(10, np.nan, dtype=np.float32)
    counts = np.array([3, 3, 4])
    channels = np.array([2, 1, 3, 4, 5, 7, 8, 2, 2, 1])
    covered = np.array([False, True, False])
    prior = np.array([3.0, 4.0, 5.0])
    public_counts = np.array([2, 2, 1])
    declared = np.array([1.0, 2.0, 4.0, 5.0, 9.0])
    fresh = stream.partition(out, counts, channels, covered, prior, public_counts, declared)
    np.testing.assert_array_equal(fresh, [0, 6, 7, 8])
    good = np.isfinite(out)
    np.testing.assert_array_equal(out[good], np.where(good)[0])
    with pytest.raises(ValueError, match="incomplete route"):
        stream.partition(out, counts, channels, covered, prior[:-1], public_counts, declared)


def test_streamed_family_readout_preserves_local_groups_and_empty_folds():
    grid = SimpleNamespace(formula=np.arange(5 * 16).reshape(5, 16), off=np.arange(5) * 3, reps=np.full(5, 3))
    owner = np.array([0, 1, 1, 2, 3, 3, 4, 4], np.int32)
    groups = np.array([1, 0, 1, 2, 3, 1, 2, 4], np.int32)
    indices = np.array([0, 2, 4, 5, 6, 7], np.int32)
    context = np.ones((5, 10), np.float32)
    context[:, 2] = np.arange(1, 6) * 5
    physical = np.arange(6 * 17, dtype=np.float32).reshape(6, 17) * 0.01
    fold = np.array([1, 2, 4, 3, 2])
    coeff = {j: np.cos(j + np.arange(30)).astype(np.float32) for j in range(1, 5)}
    out = np.full(8, -3.0, np.float32)
    counts = stream.evaluate(
        out, indices, owner, groups, grid, context, physical, fold, coeff, device="cpu", chunk=3
    )
    assert counts == [1, 3, 2, 0]
    x = model.arm_view(
        model.build(
            torch.as_tensor(grid.formula[groups[indices]], dtype=torch.float32),
            torch.full((len(physical),), 3.0),
            torch.tensor(context[owner[indices]]),
            torch.tensor(physical),
        ),
        "products",
    )
    expected = np.array(
        [row.dot(torch.tensor(coeff[int(fold[owner[i]])])).item() for i, row in zip(indices, x, strict=True)]
    )
    np.testing.assert_allclose(out[indices], expected, atol=2e-6)
    assert out[1] == out[3] == -3.0
