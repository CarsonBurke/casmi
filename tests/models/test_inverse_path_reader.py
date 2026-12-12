import pytest
import torch

from casmi.models.inverse import cleavage_pack, cleavage_two_pack, ion_hazard, path_reader


def fixture():
    torch.manual_seed(43)
    cut = torch.zeros(4, 24, dtype=torch.uint8)
    hit = torch.zeros(3, 8, dtype=torch.uint8)
    hit[:, 0] = torch.tensor([0, 1, 0])
    c = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    flag = torch.arange(4) < 3
    k = cleavage_pack.Batch(
        cut,
        cut,
        cut.new_zeros(4, 2, 4),
        c,
        flag,
        hit,
        torch.tensor([0, 1, 2], dtype=torch.int32),
        torch.ones(3, dtype=torch.bool),
        torch.tensor(False),
    )
    ring = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    h = torch.zeros(4, 8, dtype=torch.uint8)
    h[:, 0] = torch.tensor([1, 0, 1, 0])
    b = cleavage_two_pack.Batch(
        cut[:2],
        torch.tensor([[1, 0], [0, 2]]),
        cut,
        cut.new_zeros(4, 2, 4),
        ring,
        flag,
        torch.tensor([1, 1, 1, 0]),
        h,
        ring,
        torch.tensor([[0, 3], [10, 13], [11, 12], [0, 0]], dtype=torch.int32),
        flag,
        torch.tensor(False),
    )
    x = path_reader.Second(
        b, torch.randn(4, 2, 16), torch.randn(4, 2, 32), torch.randn(4, 2, 16), torch.randn(4, 32)
    )
    peaks = torch.zeros(1, 3, 16)
    peaks[0, :2, :5] = torch.tensor([[83.0, 40.0, 123.0, 0.7, 100.0], [43.0, 80.0, 123.0, 0.3, 60.0]])
    primary = (k, torch.randn(4, 2, 32), torch.randn(3, 32), torch.ones(1), 2, 3)
    return primary, peaks, torch.randn(4, 2, 32), x


def test_exact_partition_across_ring_classes_excludes_diagonal():
    owners = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)
    group = path_reader.group_index(owners, torch.tensor([1, 1, 1, 2, 2, 2, 2, 2, 4]))
    assert group.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 3]
    rate = torch.arange(1, 10, dtype=torch.float32, requires_grad=True)
    area = path_reader.pair_integral(rate, owners, group, len(group), 2)
    direct = torch.stack(
        [
            sum(
                rate[i] * rate[j]
                for i in range(9)
                for j in range(9)
                if i != j and group[i] == group[j] and owners[i] == k
            )
            for k in (0, 1)
        ]
    )
    torch.testing.assert_close(area, direct)
    torch.testing.assert_close(
        torch.autograd.grad(area.sum(), rate)[0], torch.autograd.grad(direct.sum(), rate)[0]
    )
    assert not path_reader.group_index(owners[:0], group[:0]).numel()


@pytest.mark.parametrize("arm", path_reader.ARMS)
def test_orientation_no_alias_and_training(arm):
    args = fixture()
    k, peaks, env, x = args
    net = path_reader.Reader(arm)
    val = net(*args)
    reverse = x._replace(batch=x.batch._replace(link=x.batch.link.flip(1)))
    torch.testing.assert_close(val, net(k, peaks, env, reverse))
    val.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    loss = net(*args, remove="chain")
    arc = net(*args, remove="ring")
    torch.testing.assert_close(loss[0, 1], val[0, 1])
    torch.testing.assert_close(arc[0, 0], val[0, 0])
    assert not torch.isclose(val[0, 0], loss[0, 0])
    assert not torch.isclose(val[0, 1], arc[0, 1])
    primary = ion_hazard.Reader("environment")
    primary.load_state_dict({p: v for p, v in net.state_dict().items() if p in primary.state_dict()})
    torch.testing.assert_close(net(*args, remove="all"), primary(k, peaks, env))
