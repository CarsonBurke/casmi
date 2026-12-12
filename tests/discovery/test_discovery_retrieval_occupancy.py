import numpy as np
import torch

from scripts.discovery import retrieval_occupancy as occ


def test_conditional_means_and_unseen_cell():
    ptr = np.array([0, 2, 4])
    indices = np.array([0, 2, 0, 1], dtype=np.int32)
    values = np.array([0.6, 0.8, 0.8, 0.6], dtype=np.float32)
    means, counts = occ.background(ptr, indices, values, 3)
    assert counts[96] == 2 and counts.sum() == 2
    np.testing.assert_allclose(means[0, [0, 96]], [[1, 0.5, 0.5]] * 2)
    np.testing.assert_allclose(means[1, 96, 1:], np.sqrt([0.6 / 1.4, 0.8 / 1.4]) / 2, rtol=1e-6)


def test_adduct_selection_and_depth():
    idx = torch.tensor([[2, 65286, 65283], [65284, 65304, 65536], [1, 2, 65536]])
    assert occ.regime(idx, torch.tensor([160, 161, 640])).tolist() == [12, 17, 99]


def test_negative_evidence_and_padding():
    idx = torch.tensor([[0, 1, 3]])
    x = torch.tensor([[0.8, 0.6, 0.0]])
    for arm in occ.ARMS:
        m = occ.Occupancy(arm, width=3, spectral=6, hidden=8, channels=(4,)).eval()
        with torch.no_grad():
            m.mass.copy_(torch.eye(3).repeat(1, 2))
            if arm != "event":
                m.mean.fill_(0.25)
        y = m.project(idx, x)
        second = torch.tensor([[1.0, 1.0, 0]]) if arm != "center" else occ.amplitude.compress(x)
        if arm != "event":
            second -= 0.25
        if arm != "center":
            second /= 2**0.5
        torch.testing.assert_close(y, torch.cat((x, second), dim=1))
