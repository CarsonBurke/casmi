import torch

from scripts.discovery import detector_mark_issue as m


def test_conditional_ratio_and_uninformative_ties():
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0], [2.0, 2.0, 2.0, 2.0]])
    w = m.model.mark.assignments(x)
    p = torch.eye(4)[None, :, None, :].expand(2, -1, 2, -1) * 0.8 + 0.05
    z = m.evidence(p, w)
    torch.testing.assert_close(z[2], z[0] - z[1])
    torch.testing.assert_close(z[2], 0.5 * (z[5] + z[6]))
    torch.testing.assert_close(z[3], z[8] + z[9])
    assert z[2, 1] == 0 and z[3, 1] < 0 and z[2, 0] > 0 and z[4, 0] < 0
