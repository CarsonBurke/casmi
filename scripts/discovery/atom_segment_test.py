"""Synthetic mass witnesses with a chain, a branched star and a simple cycle."""

from types import SimpleNamespace

import torch

from casmi import usage
from casmi.inverse import atom_segment as paired


def cases(device):
    def vec(data, dtype=torch.int32):
        return torch.tensor(data, dtype=dtype, device=device)

    # DFS in native order. Second edge of chain points towards the root.
    one = SimpleNamespace(
        offsets=vec([0, 0, 3, 6, 6]),
        total=vec([0.0, 112.0, 112.0, 112.0], torch.float32),
        u=vec([0, 2, 2, 0, 0, 0], torch.uint8),
        v=vec([1, 1, 3, 1, 2, 3], torch.uint8),
        mass=vec([[10, 102], [81, 31], [65, 47], [91, 21], [78, 34], [65, 47]], torch.float32),
    )

    def span(a, b, child):
        return a + b * 128 + child * 16384

    two = SimpleNamespace(
        span=vec(
            [span(1, 3, 1), span(2, 3, 0), span(3, 3, 1), span(1, 1, 1), span(2, 2, 1), span(3, 3, 1)],
            torch.int16,
        ),
        offsets=vec([0, 0, 0, 0, 4]),
        layout=vec([[0, 0], [0, 0], [0, 0], [0, 6]]),
        pairs=paired.triangle(device)[:6],
        u=vec([3, 0, 1, 2], torch.uint8),
        v=vec([0, 1, 2, 3], torch.uint8),
        prefix=vec([0.0, 10.0, 31.0, 65.0], torch.float32),
    )
    mass = vec([21, 34, 55, 57, 31, 81, 21, 21], torch.float32)
    shift = vec([0, 0, 0, 0, 0, 0, 6, 7], torch.float32)
    proton = paired.first.H
    z = torch.ones_like(mass)
    query = torch.stack(
        (mass + (shift + 1) * proton - paired.first.E, 112 - mass - shift * proton, z * proton, z), -1
    )[None]
    return one, two, query


def check(device):
    one, two, query = cases(device)
    ids = torch.arange(4, device=device)
    out = torch.zeros(1, 8, 4, 4, device=device, dtype=torch.int32)
    paired.extend(out, one, two, paired.triangle(device), ids, query)
    expected = [
        (1, 0, [16, 40, 16, 0]),
        (1, 1, [0, 16, 40, 16]),
        (1, 2, [16, 40, 40, 16]),
        (2, 3, [40, 16, 16, 0]),
        (3, 4, [40, 40, 16, 16]),
        (3, 5, [16, 16, 40, 40]),
        (1, 6, [16, 40, 16, 0]),
        (1, 7, [0, 0, 0, 0]),
    ]
    for g, p, ref in expected:
        assert out[0, p, g].tolist() == ref, (g, p, out[0, p, g].tolist(), ref)
    assert not out[:, :, 0].any()
    x = torch.randn(1, 4, 8, 4, 4, device=device, requires_grad=True)
    out[0, 0, 1, 1] |= 5
    y = paired.Bias.apply(x, out, 1.0)
    torch.testing.assert_close((y - x)[0, :, 0, 1, 1], x.new_tensor([0.0, 4.0, 0.0, 7.0]))
    torch.testing.assert_close((y - x)[0, :, 1, 1, 2], x.new_tensor([0.0, 2.0, 0.0, 5.0]))
    y.square().sum().backward()
    torch.testing.assert_close(x.grad, 2 * y)


if __name__ == "__main__":
    with usage.Scope() as scope:
        check("cuda")
    print(usage.process(), scope.report())
