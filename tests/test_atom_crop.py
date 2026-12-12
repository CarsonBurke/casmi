import torch

from scripts.discovery import atom_crop as crop


def test_identity_and_scan_selection():
    q = crop.q
    sizes = torch.tensor([1, 2, 4, 8])
    strides = torch.arange(q.POINTS)
    for view in range(q.VIEWS):
        v = torch.full_like(sizes, view)
        a, b = crop.addresses(sizes, sizes * 0, sizes, v, strides)
        assert (a == view).all() and (b == strides).all()
        a, b = crop.addresses(sizes, sizes - 1, torch.ones_like(sizes), v, strides)
        idx = q.VIEWS * b + (a - 3 * b) % q.VIEWS
        assert ((idx * sizes[:, None]) // (q.VIEWS * q.POINTS) == sizes[:, None] - 1).all()


def test_conceal():
    x = torch.randn(2, 128, 16)
    y = x.clone()
    crop.conceal(y, torch.tensor([False, True]))
    assert torch.equal(y[0], x[0]) and (y[1, :, 9] == 1).all()
    assert not y[1, :, [7, 8, 15]].any()
    assert torch.equal(y[1, :, 10:15], x[1, :, 10:15])
