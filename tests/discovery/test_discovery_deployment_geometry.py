import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from casmi.inverse import refit
from scripts.discovery import deployment_geometry as geometry


def test_nonconstant_walsh_span():
    q = geometry.walsh(8)
    assert q.shape == (14, 8)
    assert not q.sum(0).any() and not q.sum(1).any()
    torch.testing.assert_close(q.T @ q, 16 * torch.eye(8) - 2 * torch.ones(8, 8))


@torch.inference_mode()
def test_sparse_and_direct_score_widths_match_with_both_channels():
    model = refit.Inverse("joint", width=12, bits=16, hidden=8).eval()
    dense = torch.eye(12)[:5]
    idx = torch.arange(5).view(-1, 1)
    q1, q2 = geometry.reference(model, csr_matrix(dense.numpy()))["unrelated"]
    control = model.spectrum(idx, torch.ones((5, 1)))[0]
    torch.testing.assert_close(torch.cat([q1, q2], 1), control)
    bits = np.array([[7, 1], [7, 2], [7, 1]], np.uint8)
    fixed, learned = geometry.candidates(model, bits)
    actual = geometry.spread(fixed[1:] - fixed[:2], learned[1:] - learned[:2], q1, q2)
    code = model.candidate(torch.tensor(np.unpackbits(bits, axis=1), dtype=torch.float32))
    expected = torch.std((code[1:] - code[:2]) @ control.T, dim=1, correction=0)
    torch.testing.assert_close(torch.from_numpy(actual["total"]), expected, atol=1e-5, rtol=1e-5)
    assert actual["total"][0] == pytest.approx(actual["total"][1])


def test_equal_formula_stat_does_not_weight_large_pair_group_twice():
    rows = geometry.aggregate({"x": np.array([5, 5, 1])}, np.ones(3, bool), np.array([1, 1, 2]))
    assert rows["x"]["equal_formula_mean"] == 3.0
    assert rows["x"]["mean"] == pytest.approx(11 / 3)
