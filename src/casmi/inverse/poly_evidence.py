"""Per-site score functions for measured ions under a frozen emitter."""

import torch

from casmi.inverse.poly_emitter import bins


def tangent(x, dx, axis=-1):
    """Softmax pullback. Also works when a category with zero adjoint is implicit."""
    return x * (dx - (x * dx).sum(axis, keepdim=True))


def sites(tree, paths, exchange, dq, dp, de):
    """Native atom order. Orient every transfer toward the atom receiving the message."""
    q = paths.charge
    p = paths.edge
    dq = tangent(q, dq, 1)
    cut = -p * (1 - p) * dp
    plus, minus = exchange.transpose(1, 2).unbind(-1)
    a, b = tangent(exchange, de).transpose(1, 2).unbind(-1)
    valid = tree.parent >= 0
    child = tree.atom.long()
    parent = child.gather(1, tree.parent.long().clamp_min(0))

    # Share bond messages between endpoints. Opposite endpoints reverse the H axis.
    def incident(x, y, dx, dy):
        messages = torch.cat((1 - p, cut, cut.abs(), x, y, dx, dy, dx.abs() + dy.abs()), -1)
        return messages * valid[..., None]

    idx = torch.cat((child, parent), 1)
    msg = torch.cat((incident(minus, plus, b, a), incident(plus, minus, a, b)), 1)
    gathered = msg.new_zeros((*child.shape, msg.size(2)))
    gathered.scatter_add_(1, idx[..., None].expand_as(msg), msg)
    return torch.cat((q, dq, gathered, dq.abs().sum(-1, keepdim=True), q.square().sum(-1, keepdim=True)), -1)


def evidence(net, graph, obs, tree):
    """Differentiate only the small set of local probabilities, never model parameters."""
    paths, rates = net.parameters_for(graph, obs, tree)
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        variables = (*paths[:4], rates)
        for x in variables:
            x.requires_grad_()
        law = net.spectrum(graph, obs, tree, (paths, rates))
        scores = law.gather(2, bins(obs.mz)).log()
        means = scores.mean(2)
        dq, dp, ds, dm, de = torch.autograd.grad(means.sum() * 0.5, variables)
    with torch.no_grad():
        local = sites(tree, paths, rates, dq, dp, de)
        shift = tangent(paths.shift, ds).sum(1)
        regime = tangent(paths.mix, dm)
        overall = torch.cat(
            (
                shift,
                paths.mix,
                regime,
                means,
                scores.std(2, correction=0),
                dq.mul(paths.charge).sum(1),
                local[..., 3:6].abs().sum(1),
            ),
            -1,
        )
        return local, overall
