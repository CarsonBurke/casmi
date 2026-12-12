"""Independent hydrogen and carrier enumeration and product rule oracle."""

from types import SimpleNamespace

import torch

from casmi import usage
from casmi.inverse.atom_triad import E, H, Triad
from scripts.discovery.atom_events_test import stats


def check():
    def gpu(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)

    edges = [(0, 1), (2, 3), (0, 4)]
    graph = SimpleNamespace(bond_off=gpu([0, 0, 3]), bond=gpu([i + 256 * j for i, j in edges]))
    masses = [5.0] * 23 + [51.0] * 41 + [80.0] * 11 + [113.0] * 3
    paths = [((j % 3 + 1) << 27) | ((j & 1) << 8) | (1 << 9) | (258 << 18) for j in range(len(masses))]
    store = SimpleNamespace(
        offsets=gpu([0, 0, len(paths)]), mass=torch.tensor(masses, device="cuda"), path=gpu(paths)
    )
    z = torch.tensor([1.0, -1.0, 1.0, 1.0, 2.0, 1.0, -1.0] * 3)
    carrier = z * torch.tensor([H, H, 22.98977, 22.98977, H, H, H] * 3)
    actual = carrier.clone()
    actual[2::7] = H
    ion = (
        torch.tensor([51.0, 80.0, 113.0, 5.0, 51.0, 51.0, 80.0] * 3)
        + torch.tensor([9.0, -9.0, 0.0, 1.0, 0.0, 10.0, 0.0] * 3) * H
    )
    mz = ion + actual - z * E
    loss = 130 - ion + carrier - actual
    mz[-4:] += 0.012
    q = torch.stack((mz, loss, carrier, z), -1)[None].cuda()
    pot = torch.rand(1, 4, len(mz), 2, 5, requires_grad=True)
    ref = torch.zeros(1, 2, len(mz), 3, 8)
    for j, mass in enumerate(masses):
        w = torch.zeros_like(mz)
        hs = torch.arange(-9, 10)[:, None]
        for delta in [carrier, z * H]:
            dp = (mz + z * E - delta - mass - hs * H).abs()
            dl = (loss - 130 + mass - carrier + delta + hs * H).abs()
            weight = ((dp <= 0.02).float() + (dl <= 0.02).float() + 2 * ((dp <= 0.003) & (dl <= 0.003))) / (
                1 + hs.abs()
            )
            w = torch.maximum(w, weight.sum(0))
        w.masked_fill_((z.abs() != 1) | (loss <= 0.55), 0)
        cuts = [((1, 0) if j % 2 else (0, 1)), (2, 3), (4, 0)]
        ref[0, 1, :, j % 3] += stats(pot[0, :, :, 1], cuts, w)
    x = pot.detach().cuda().requires_grad_()
    out = Triad.apply(x, gpu([0, 1]), q, (store, graph, torch.tensor([0.0, 130.0], device="cuda")))
    torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)
    dy = torch.randn_like(ref)
    out.backward(dy.cuda())
    ref.backward(dy)
    torch.testing.assert_close(x.grad.cpu(), pot.grad, atol=3e-5, rtol=1e-5)


if __name__ == "__main__":
    with usage.Scope() as scope:
        check()
    print(usage.process(), scope.report())
