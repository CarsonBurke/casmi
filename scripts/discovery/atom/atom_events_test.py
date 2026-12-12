"""Enumerate vertex subsets independently of the device cut representations."""

import torch

from casmi import usage
from casmi.inverse.atom_events import E, Events, H
from scripts.discovery.atom_segment_test import cases, paired


def paths(edges):
    for mask in range(1, 15):
        keep = {i for i in range(4) if mask & (1 << i)}
        seen = {min(keep)}
        for _ in range(3):
            for a, b in edges:
                if a in keep and b in keep and seen.intersection((a, b)):
                    seen.update((a, b))
        cuts = [(i, j) if i in keep else (j, i) for i, j in edges if (i in keep) != (j in keep)]
        if keep == seen and len(cuts) <= 2:
            yield sum([10, 21, 34, 47][i] for i in keep), cuts


def stats(pot, cuts, weight):
    x = pot[:2, :, [i for i, j in cuts]].prod(-1)
    y = pot[2:, :, [j for i, j in cuts]].prod(-1)
    return torch.cat(
        ((weight > 0).float()[None], weight[None], (torch.stack((x, y, x * y), 1) * weight).flatten(0, 1))
    ).T


def oracle(pot, query):
    result = pot.new_zeros((len(pot), 4, query.size(1), 3, 8))
    chain = [(0, 1), (1, 2), (2, 3)]
    for b, row in enumerate(query):
        mz, loss, carrier, z = row.T
        for k, edges in enumerate([chain, [(0, 1), (0, 2), (0, 3)], chain + [(3, 0)]], 1):
            for mass, cuts in paths(edges):
                kind = 2 if k == 3 else len(cuts) - 1
                weight = torch.zeros_like(mz)
                bound = 3 * len(cuts)
                for delta in [carrier, z * H]:
                    shifts = torch.arange(-bound, bound + 1)[:, None]
                    a = (mz + z * E - delta - mass - shifts * H).abs()
                    d = (loss - 112 + mass - carrier + delta + shifts * H).abs()
                    prior = 1 / (1 + shifts.abs())
                    w = prior * (
                        (a <= 0.02).float() + (d <= 0.02).float() + 2 * ((a <= 0.003) & (d <= 0.003))
                    )
                    weight = torch.maximum(weight, w.sum(0))
                weight.masked_fill_((z.abs() != 1) | (loss <= 0.55), 0)
                result[b, k, :, kind] += stats(pot[b, :, :, k], cuts, weight)
    return result


def check():
    one, two, q = cases("cuda")
    q = q.repeat(2, 3, 1)
    q[1, :, 0] -= 2 * (H - E)
    q[1, :, 2:] *= -1
    q[1, :3, 0] += 0.01
    q[1, 4, 3] = 2
    pot = torch.rand(2, 4, 24, 4, 4, requires_grad=True)
    expect = oracle(pot, q.cpu())
    x = pot.detach().cuda().requires_grad_()
    y = Events.apply(x, torch.arange(4, device="cuda").repeat(2), q, (one, two, paired.triangle("cuda")))
    torch.testing.assert_close(y.cpu(), expect)
    dy = torch.randn_like(expect)
    y.backward(dy.cuda())
    expect.backward(dy)
    torch.testing.assert_close(x.grad.cpu(), pot.grad)


if __name__ == "__main__":
    with usage.Scope() as scope:
        check()
    print(usage.process(), scope.report())
