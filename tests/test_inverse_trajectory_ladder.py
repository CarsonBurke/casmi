import pytest
import torch

from casmi.inverse import cleavage
from casmi.inverse import trajectory_ladder as model
from casmi.inverse.cleavage_pack import Batch


def _batch():
    torch.manual_seed(7)
    cut = torch.zeros(5, 24, dtype=torch.uint8)
    hit = torch.zeros(4, 8, dtype=torch.uint8)
    hit[:, :3] = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 1, 0], [0, 0, 1]])
    b = Batch(
        cut,
        cut,
        cut.new_zeros(5, 2, 4),
        torch.tensor([0, 0, 1, 3, 0], dtype=torch.int32),
        torch.arange(5) < 4,
        hit,
        torch.tensor([0, 1, 1, 2], dtype=torch.int32),
        torch.ones(4, dtype=torch.bool),
        torch.tensor(False),
    )
    return b, torch.randn(5, 2, 32), torch.randn(4, 32), torch.tensor([1.0, 2.0]), 2, 2


def test_gather_repeated_and_out_of_order():
    b, *_ = _batch()
    off = torch.tensor([0, 0, 1, 2, 3, 5, 6], dtype=torch.int32)
    alias = torch.tensor([4, 4, 0, 3, 1, 3], dtype=torch.int32)
    table = torch.arange(5, dtype=torch.uint8).view(-1, 1, 1).expand(-1, 2, 32)
    got = model.gather(torch.tensor([2, 0], dtype=torch.int32), 2, b, off, alias, table)
    assert got[:, 0, 0].tolist() == [3, 1, 3, 4, 0]


def test_native_is_exact_paired_reader():
    args = _batch()
    direct = model.Reader("direct")
    control = cleavage.Reader(paired=True)
    control.load_state_dict(direct.state_dict())
    torch.testing.assert_close(direct(*args, None), control(*args), rtol=0, atol=0)


@pytest.mark.parametrize("bf16", [False, True])
def test_directional_transfer_and_padding(bf16):
    b, sides, marks, *rest = _batch()
    net = model.Reader("ladder")
    moments = torch.randint(256, sides.shape, dtype=torch.uint8)
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        z = net(b, sides, marks, *rest, moments)
        z.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert net.condition.weight.grad.abs().sum() > 0
        reversed_hit = b.hit.clone()
        reversed_hit[:, 2] = 1 - reversed_hit[:, 2]
        flipped = net(b._replace(hit=reversed_hit), sides.flip(1), marks, *rest, moments.flip(1))
        torch.testing.assert_close(z, flipped)
        broken = net(b, sides, marks, *rest, moments, reverse=True)
        assert not torch.allclose(broken, z)
        moments[-1].zero_()
        torch.testing.assert_close(z, net(b, sides, marks, *rest, moments))
        # Candidate 3 has a real cut with no direct assignment.
        baseline = net(b, sides, marks, *rest, torch.zeros_like(moments))
        assert z[1, 1] > baseline[1, 1]
        assert z[1, 0] == 0
        with pytest.raises(ValueError, match="moments"):
            net(b, sides, marks, *rest, None)
