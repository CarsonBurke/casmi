import pytest
import torch

from casmi.inverse import cleavage, ion_hazard
from casmi.inverse.cleavage_pack import Batch


def inputs():
    torch.manual_seed(13)
    cut = torch.zeros(3, 24, dtype=torch.uint8)
    hit = torch.zeros(4, 8, dtype=torch.uint8)
    hit[:, :3] = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 0, 0], [0, 0, 0]])
    b = Batch(
        cut,
        cut,
        cut.new_zeros(3, 2, 4),
        torch.tensor([0, 0, 1], dtype=torch.int32),
        torch.ones(3, dtype=torch.bool),
        hit,
        torch.tensor([0, 1, 2, 0], dtype=torch.int32),
        torch.arange(4) < 3,
        torch.tensor(False),
    )
    peaks = torch.zeros(1, 4, 16)
    peaks[0, :2, :5] = torch.tensor([[128.0, 64.0, 192.0, 0.7, 12.0], [64.0, 128.0, 192.0, 0.3, 4.0]])
    return (b, torch.randn(3, 2, 32), torch.randn(4, 32), torch.ones(1), 2, 4), peaks, torch.randn(3, 2, 32)


def test_partition_of_all_routes_charges_unobserved_sites():
    # Every mark density ratio equals one; the conditional score is neutral
    # for both molecules despite a tenfold difference in route abundance.
    rate = torch.tensor([[0.03, 0.3]])
    mass = rate[:, :, None].expand(1, 2, 3).flatten()
    score = ion_hazard.conditional(mass, rate, torch.tensor([[1.0, 2.0, 1.0]]), torch.tensor([1.0]))
    torch.testing.assert_close(score, torch.zeros_like(rate))
    z = ion_hazard.conditional(
        torch.zeros_like(mass), rate, torch.tensor([[1.0, 2.0, 1.0]]), torch.tensor([4.0])
    )
    torch.testing.assert_close(z, -2 * rate.log1p())


def test_uniform_weighting_and_zero_environment_at_initialization():
    b, p, e = inputs()

    def initial(arm):
        torch.manual_seed(123)
        return ion_hazard.Reader(arm)

    x = initial("count")(b, p, None)
    torch.testing.assert_close(x, initial("environment")(b, p, e))
    torch.testing.assert_close(x, initial("reliability")(b, p, None))
    torch.manual_seed(123)
    control = cleavage.Reader(True)(*b)
    torch.testing.assert_close(control, initial("original")(b, p, e))


@pytest.mark.parametrize("arm", ion_hazard.ARMS)
def test_padded_marks_disappear_and_chemistry_gradients_are_finite(arm):
    b, p, e = inputs()
    net = ion_hazard.Reader(arm)
    z = net(b, p, e)
    assert torch.isfinite(z).all()
    z.sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())
    if net.chemical is not None:
        assert net.chemical.weight.grad.abs().sum() > 0
    p[0, 2:, 0:2] = 1e2
    p[0, 2:, 3:5] = 1e4
    torch.testing.assert_close(z, net(b, p, e))
