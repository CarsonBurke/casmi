"""Check the accelerated endpoint witness against an independent enumeration."""

from types import SimpleNamespace

import torch
import triton

from casmi import usage
from casmi.inverse import atom_endpoint as e


def check():
    device = "cuda"
    table = SimpleNamespace(
        offsets=torch.tensor([0, 0, 3, 4], dtype=torch.int32, device=device),
        u=torch.tensor([0, 0, 0, 1], dtype=torch.uint8, device=device),
        v=torch.tensor([1, 2, 3, 0], dtype=torch.uint8, device=device),
        mass=torch.tensor([[71.0, 49.0], [71.0, 49.0], [34.0, 86.0], [30.0, 90.0]], device=device),
    )
    masses = torch.tensor([71.0, 49.0, 34.0, 86.0, 30.0, 90.0, 65.0, 10.0], device=device)
    query = torch.stack(
        (masses + e.H - e.E, 120 - masses, torch.full_like(masses, e.H), torch.ones_like(masses)), 1
    )
    query = query[None].repeat(2, 1, 1)
    query[1, :, 0] = masses - e.H + e.E
    query[1, :, 2:] = -query[1, :, 2:]
    ids = torch.tensor([1, 2, 0, 2, 1, 0], device=device)
    for swap in (True, False):
        out = e.marks(table, ids, query, 4, swap)
        expected = torch.zeros_like(out)
        for row, g in enumerate(ids.tolist()):
            b, k = divmod(row, 3)
            for j in range(table.offsets[g].item(), table.offsets[g + 1].item()):
                u, v = int(table.u[j]), int(table.v[j])
                if swap:
                    u, v = v, u
                for a, c in ((0, 1), (1, 0)):
                    bits = e.witness(*query[b].unbind(-1), table.mass[j, a], table.mass[j, c])
                    expected[b, :, k, u] |= bits & 5
                    expected[b, :, k, v] |= bits & 2
                    u, v = v, u
        torch.testing.assert_close(out, expected)
        x = torch.randn(2, 4, 8, 3, 4, device=device, requires_grad=True)
        bias = torch.stack([torch.zeros_like(out), 4 * (out & 1), 2 * (out & 2), 7 * ((out & 4) > 0)], 1)
        y = e.Bias.apply(x, out, 1.0)
        torch.testing.assert_close(y, x + bias)
        y.square().sum().backward()
        torch.testing.assert_close(x.grad, 2 * y)
    return table


if __name__ == "__main__":
    with usage.Scope() as scope:
        t = check()
        x = torch.randn(128, 4, 128, 8, 24, device="cuda", dtype=torch.bfloat16)
        query = torch.randn(128, 128, 4, device="cuda")
        query[:, :, 3] = 1
        ids = torch.ones(1024, dtype=torch.int32, device="cuda")

        def run():
            mask = e.marks(t, ids, query, 24)
            return e.Bias.apply(x, mask, 32**0.5)

        print("synthetic ms", triton.testing.do_bench(run, warmup=10, rep=30))
    print(scope.report(), usage.process())
