import numpy as np
import pytest
import torch

from scripts.discovery import context_issue, event_issue


def test_transfer_and_joint_keep_identical_increments_with_calibrated_miss():
    x = torch.tensor([[-torch.inf, 2.0, 3.0], [0.8, -0.5, -2.0]])
    y = x + torch.tensor([[0.0, -3.0, 2.0], [1.0, 1.0, 0.0]])
    m = torch.tensor([1.0, -0.2])
    n = torch.tensor([-0.5, 0.1])
    arms = context_issue.ARMS
    delta = torch.arange(len(arms) * 6).reshape(len(arms), 2, 3).float() / 7
    z, null = event_issue.decisions(arms, x, y, m, n, delta)
    for i, arm in enumerate(arms):
        off, prior = (y, n) if arm.endswith("_joint") else (x, m)
        torch.testing.assert_close(null[i] - z[i].logsumexp(1), prior - off.logsumexp(1))
        torch.testing.assert_close(z[i], off + delta[i])
    live = torch.isfinite(x).numpy()
    event_issue.validate(arms, z.numpy(), null.numpy(), live)
    z[1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        event_issue.validate(arms, z.numpy(), null.numpy(), live)
