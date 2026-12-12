import torch

from scripts.discovery import atom_strict as crop


def test_uneven_wrapped_intervals():
    q = crop.q
    sizes = torch.arange(1, 65)
    n = torch.repeat_interleave(sizes, sizes)
    start = torch.arange(len(n)) - torch.repeat_interleave(sizes.cumsum(0) - sizes, sizes)
    for width in (1, 2):
        span = n.clamp_max(width)
        for view in range(q.VIEWS):
            a, b = crop.addresses(n, start, span, torch.full_like(n, view), torch.arange(q.POINTS))
            idx = q.VIEWS * b + (a - 3 * b) % q.VIEWS
            scan = ((2 * idx + 1) * n[:, None]) // (2 * q.VIEWS * q.POINTS)
            assert (((scan - start[:, None]) % n[:, None]) < span[:, None]).all()
