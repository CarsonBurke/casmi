import numpy as np
import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import path_reader
from scripts.discovery import path_opportunity as study


@pytest.mark.parametrize("random", [True, False])
def test_partner_sum_excludes_self_and_does_not_exceed_first(random):
    candidate = torch.tensor([0, 0, 0, 0, 1])
    group = torch.tensor([0, 0, 0, 1, 2])
    rate = torch.tensor([0.4, 0.3, 0.8, 0.05, 0.17])
    x = study.pressure(rate, group, 3)
    h, integral = study.normalize(rate, candidate, x, 2, random=random)
    explicit = sum(rate[i] * rate[j] * (h[i] + h[j]) / 2 for i in range(3) for j in range(3) if i != j)
    torch.testing.assert_close(integral[0], explicit)
    assert integral[0] <= rate[:3].sum() and integral[1] == 0
    assert torch.all(h <= 1) and torch.all(h > 0)
    assert h[3] == h[4] == 1


def test_exact_reader_and_marginals():
    args = fixture()
    net = path_reader.Reader("independent").eval()
    with torch.no_grad():
        y = study.readout(net, *args, torch.tensor([[2, 2, 0]]), torch.tensor([2]))
        assert torch.isfinite(y).all()
        d = dict(zip(study.COLUMNS, y, strict=True))
        torch.testing.assert_close(d["native"], net(*args))
        torch.testing.assert_close(d["no_pairs"], net(*args, remove="all"))
        torch.testing.assert_close(d["no_chain"], net(*args, remove="chain"))
        torch.testing.assert_close(d["no_ring"], net(*args, remove="ring"))
        torch.testing.assert_close(sum(d[k + "_share"] for k in study.CHANNELS), d["native"])
        torch.testing.assert_close(sum(d[k + "_pressure"] for k in study.CHANNELS), d["sensitivity"])
        assert torch.all(d["competition_area"] <= d["integral"] + 1e-7)
        assert torch.all(d["stopping_area"] <= d["competition_area"] + 1e-7)


def test_two_mechanisms_independent_prior():
    x = torch.tensor([[[0.3]]])
    y = torch.tensor([[[0.75]]])
    test = study.marginals(
        x, y, torch.tensor([[0.1]]), torch.tensor([[0.2]]), torch.ones(1, 1), torch.ones(1)
    )

    def likelihood(a, b):
        return (1 + a * 0.3 + b * 0.75) / (1 + a * 0.1 + b * 0.2)

    prior = list(zip(study.k1.SCALES, study.k1.PRIOR, strict=True))
    independent = sum(likelihood(a, b) * p * q / 256 for a, p in prior for b, q in prior)
    paired = sum(likelihood(a, a * a) * p / 16 for a, p in prior)
    assert np.isclose(test["independent_mix"].item(), np.log(independent), atol=1e-6)
    assert np.isclose(test["edge_mix"].item(), np.log(paired), atol=1e-6)
