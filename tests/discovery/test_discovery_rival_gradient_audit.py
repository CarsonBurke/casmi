"""Independent update reference in one column per unique physical identity."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from casmi.inverse import crossfit_mass, rival_gradient


class Drawings:
    """The learned last component is an arbitrary additive candidate bias."""

    def __init__(self, shift=0.0):
        x = torch.arange(29 * 6, dtype=torch.float64).view(29, 6)
        self.fixed = (x[:, :3] % 5 - 2) / 8
        self.learned = torch.cos(x[:, 3:] * 0.219).clone()
        self.learned[13, -1] += shift
        self.learned.requires_grad_()

    def _structure_parts(self, index):
        return self.fixed[index], self.learned[index]


def fixture(shift=0.0):
    group = torch.tensor([0, 1, 2, 0, 3, 0, 1, 3, 4, 0, 3])
    n = torch.tensor([8, 3, 7, 0, 2])[group]
    ids = torch.tensor([*range(9), 0, 7])
    live = torch.arange(len(ids)) < 9
    shared = torch.tensor([9, 10, 11, 17, 18, 19, 20, 21, 22, 27, 28])
    # Same physical drawing can appear in private and public supports and
    # repeatedly under different owners with different overlap counts.
    heads = torch.tensor(
        [[9, 11], [0, 0], [20, 24], [10, 13], [0, 0], [13, 14], [0, 0], [0, 0], [0, 0], [9, 11], [0, 0]]
    )
    k = torch.arange(3)
    valid = k < n[:, None]
    local = (torch.tensor([0, 3, 6, 0, 9])[group, None] + k).masked_fill(~valid, 0)
    f = Drawings(shift)
    x = torch.arange(len(ids) * 5, dtype=torch.float64).view(-1, 5)
    vector = torch.sin(0.157 * x).requires_grad_()
    query = torch.cat((vector, torch.ones_like(x[:, :1])), 1)
    return SimpleNamespace(
        group=group,
        n=n,
        ids=ids,
        live=live,
        shared=shared,
        heads=heads,
        valid=valid,
        local=local,
        f=f,
        vector=vector,
        query=query,
    )


def actual(t, arm):
    neg = torch.cat((t.shared, t.heads.ravel()))
    a, d, h, x, r, private = rival_gradient.prices(
        t.f, t.query, t.ids, neg, len(t.shared), t.local, t.group, t.live, arm
    )
    hard = t.n > 3
    mask = crossfit_mass.residual_mask(t.shared[t.local], t.valid, t.heads, hard)
    u = crossfit_mass.expanded(d, t.group, t.live, x, t.valid, t.n, None, uncertainty=False)
    z = crossfit_mass.expanded(
        h,
        t.group,
        t.live,
        r,
        mask,
        t.n - 2 * hard,
        private.masked_fill(~hard[:, None], -torch.inf),
        uncertainty=False,
    )
    ordinary = (a[t.live][:, t.live].square()).mean()
    return ordinary + (z + (u - u.detach())).sum()


def literal(t, arm):
    drawings = torch.cat((t.f.fixed, t.f.learned), 1)
    prices = t.query @ drawings.T
    measured = prices[t.live][:, t.ids[t.live]]
    ordinary = measured.square().mean()
    uniform = ordinary
    extra = 0.0
    report = ordinary
    for i in torch.nonzero(t.live).flatten().tolist():
        peer = t.live & (t.group == t.group[i])
        pos = t.ids[peer]
        uniform_keys = t.shared[t.local[i, t.valid[i]]].tolist()
        size = int(t.n[i])
        leaders = t.heads[i].tolist() if size > 3 else []

        def term(score, use, *, leaders=leaders, pos=pos, uniform_keys=uniform_keys, size=size, i=i):
            top = leaders if use else []
            tail = [j for j in uniform_keys if j not in top]
            line = [score[pos], score[top]]
            if tail:
                line.append(score[tail] + math.log((size - len(top)) / len(tail)))
            return torch.cat(line).logsumexp(0) - score[t.ids[i]]

        uniform = uniform + term(prices[i], False)
        report = report + term(prices[i], True)
        q = t.query[i] - t.query[peer].mean(0)
        contrast = (drawings if arm == "centered" else drawings.detach()) @ q
        z = prices[i].detach() + (contrast - contrast.detach())
        extra = extra + term(z, True) - term(z, False)
    projected = uniform + extra
    return report.detach() + (projected - projected.detach()), uniform


@pytest.mark.parametrize("arm", rival_gradient.ARMS)
@pytest.mark.parametrize("shift", [0.0, 6.0])
def test_unique_identity_reference(arm, shift):
    t = fixture(shift)
    y = actual(t, arm)
    expected, uniform = literal(t, arm)
    parameters = (t.vector, t.f.learned)
    q, c = torch.autograd.grad(y, parameters, retain_graph=True)
    eq, ec = torch.autograd.grad(expected, parameters, retain_graph=True)
    uq, uc = torch.autograd.grad(uniform, parameters)
    for lhs, rhs in ((y, expected), (q, eq), (c, ec), (c[:, -1], uc[:, -1])):
        torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=0)
    if arm == "query":
        torch.testing.assert_close(c, uc, atol=1e-12, rtol=0)
    active = t.live & (t.group == 0)
    torch.testing.assert_close(q[~active], uq[~active], atol=1e-12, rtol=0)
    assert (q[active] - uq[active]).abs().max() > 1e-3


def test_bias_still_modulates_extra_query_gradient():
    """The additive gradient cancels, though the posterior still depends on bias."""
    extra = []
    for shift in (0.0, 6.0):
        t = fixture(shift)
        y = actual(t, "query")
        _, uniform = literal(t, "query")
        extra.append(torch.autograd.grad(y - uniform, t.vector)[0])
    assert (extra[0] - extra[1]).abs().max() > 1e-3
