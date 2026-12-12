import torch

from scripts.discovery import detector_issue as issue


def test_alias_and_multiplicity():
    rate = torch.tensor(issue.recipe.detector.RATES)
    masses = torch.tensor([[102.0, 102.0 + 2048 / rate[1], 102.0]])
    index = (masses[:, None] * rate[:, None]).round().long() % 2048
    assert index[0, 1, 0] == index[0, 1, 1]
    assert (index[0, 2:, 0] != index[0, 2:, 1]).all()
    x = torch.full((1, 5, 2048), 0.1 / 2048)
    x.scatter_add_(-1, index[:, :, :1], torch.full((1, 5, 1), 0.9))
    a = issue.interventions(x, index, masses, issue.broad_kernel(rate), rate)
    b = issue.interventions(x, index[:, :, :2], masses[:, :2], issue.broad_kernel(rate), rate)
    assert a[2] > a[3] and a[0] > a[2]
    torch.testing.assert_close(a[3], b[2])
    torch.testing.assert_close(a[2], (a[4] + a[5]) * 0.5)
    torch.testing.assert_close(a[8], a[2] - a[6])
