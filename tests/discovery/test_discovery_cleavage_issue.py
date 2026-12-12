import numpy as np
import pytest
import torch

from scripts.discovery import cleavage_issue as issue


def test_outside_odds_preserved_without_contaminating_order():
    transfer = torch.tensor([[1.0, 2.0, -torch.inf], [-2.0, -torch.inf, -torch.inf]])
    joint = torch.tensor([[4.0, 0.5, -torch.inf], [4.0, -torch.inf, -torch.inf]])
    t, j = torch.tensor([0.5, 0.0]), torch.tensor([-2.0, 1.0])
    effects = torch.tensor(
        [
            [[1.0, -1.0, 3.0], [1.0, 1.0, 1.0]],
            [[0.0, 3.0, 0.0], [2.0, 2.0, 2.0]],
            [[3.0, 0.0, 0.0], [4.0, 4.0, 4.0]],
        ]
    )
    z, miss = issue.decisions(transfer, joint, t, j, effects)
    for i, name in enumerate(issue.ARMS):
        old, outside = (joint, j) if name.endswith("_joint") else (transfer, t)
        torch.testing.assert_close(miss[i] - z[i].logsumexp(1), outside - old.logsumexp(1))
    torch.testing.assert_close(z[2], joint + effects[1])
    torch.testing.assert_close(z[3], transfer + effects[2])
    assert z.argmax(2)[:, 0].tolist() == [0, 1, 0, 0, 0]
    live = torch.isfinite(joint).numpy()
    issue.validate(z.numpy(), miss.numpy(), live)
    for bad in (np.nan, np.inf, -2.0):
        damaged = z.numpy().copy()
        damaged[-1, 0, 2] = bad
        with pytest.raises(ValueError):
            issue.validate(damaged, miss.numpy(), live)
