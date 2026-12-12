import pytest
import torch

from casmi.models.inverse import cluster_oracle, cluster_program


@pytest.mark.parametrize(
    "pairs",
    ["", "01", "01 12 20", "01 10 12 23 13", "01 02 12 13 23 03", "01 12 23 34 04 14 13", "01 23 45 35 34"],
)
def test_elimination(pairs):
    edges = [tuple(map(int, x)) for x in pairs.split()]
    n = 1 + max((max(e) for e in edges), default=0)
    src, dst = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T
    phase = torch.polar(torch.ones(n, 29, dtype=torch.double), torch.randn(n, 29, dtype=torch.double))
    h = torch.polar(torch.ones(29, dtype=torch.double), torch.randn(29, dtype=torch.double))
    charge = torch.randn(n, dtype=torch.double).softmax(0).requires_grad_()
    keep = torch.rand(len(edges), dtype=torch.double, requires_grad=True)
    rate = torch.randn(len(edges), 3, dtype=torch.double).softmax(-1)[:, :2].requires_grad_()
    grad = torch.randn(29, dtype=torch.complex128)

    def read(y):
        return y, *torch.autograd.grad(y, (charge, keep, rate), grad)

    expected = read(cluster_oracle.polynomial(phase, charge, keep, src, dst, rate, h))
    for order in (torch.arange(n), torch.arange(n).flip(0), torch.randperm(n)):
        _, code = cluster_program.build([0, n], [0, len(edges)], src, dst, order)
        y = cluster_program.replay(code, phase, charge, keep, rate, h)
        for a, b in zip(read(y), expected, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_invalid_order():
    with pytest.raises(ValueError):
        cluster_program.build([0, 2], [0, 1], [0], [1], [1, 1])


def test_live_operands_and_tape():
    bounds, raw = cluster_program.build(
        [0, 4, 7], [0, 6, 9], [0, 0, 0, 1, 1, 2, 0, 1, 2], [1, 2, 3, 2, 3, 3, 1, 2, 0], [0, 1, 2, 3, 2, 0, 1]
    )
    words, stats = cluster_program.pack(bounds, raw)
    for start, end, (slots, n) in zip(bounds[:-1], bounds[1:], stats, strict=True):
        live = {}
        tape = []
        for i, (x, y) in enumerate(zip(raw[start:end].tolist(), words[start:end].tolist(), strict=True)):
            assert x & 31 == y & 31
            if x & 15 >= 6:
                for k in range(2):
                    j = x >> (8 + 24 * k) & 0xFFFFFF
                    slot = y >> (16 + 8 * k) & 255
                    assert live[slot] == j
                    if y & (64 << k):
                        del live[slot]
                    if x & 15 == 6:
                        assert tape[y >> (32 + 16 * k) & 65535] == j
            else:
                assert x >> 8 == y >> 16 & 255
            if y & 32:
                tape.append(i)
            if not y & 16:
                out = y >> 8 & 255
                assert out not in live and out < slots
                live[out] = i
        assert not live and len(tape) == n
