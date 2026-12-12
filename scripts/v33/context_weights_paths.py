"""Path accounting and response to a promoted alternative in the fixed 35964 context head.

No answer indices enter this experiment. All opposing pairs in every mixed formula
are counted with equal weight per formula occurrence. Physical logits are simulated.
"""

from __future__ import annotations

import json
from itertools import batched

import numpy as np
import torch
import torch.nn.functional as F

from casmi.usage import process
from scripts.v33 import context_weights as cw

GRID = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)


def mixed_groups(bags):
    for bag in bags:
        gen = bag.ctx_feat[:, 0] > 0.5
        for f in np.unique(bag.formula_ids):
            mask = bag.formula_ids == f
            if gen[mask].any() and not gen[mask].all():
                yield bag, mask


def observed_inputs(head, state):
    _, _, comparisons, _ = cw._collect(head, state)
    for name, columns in (("source", [0]), ("cleared", cw.swap.LIVE_CTX), ("full", list(cw.COLUMNS))):
        mask = torch.zeros(24)
        mask[columns] = 1
        yield name, comparisons * mask


def _score(head, physical, comparisons, decompose):
    gate = torch.sigmoid(head.gate_fc2(F.gelu(head.gate_fc1(head.gate_norm(physical)))))
    n = head.ctx_norm(torch.cat((physical, comparisons.flatten(-2)), -1))
    z = head.ctx_fc1(n)
    raw = head.ctx_fc2(F.gelu(z))
    unclipped = gate * raw
    clipped = head.residual_clip * torch.tanh(unclipped / head.residual_clip)
    if not decompose:
        return clipped.squeeze(-1), None, None
    # GELU(z) = z Phi(z). Keep Phi, RMSNorm and the output limiter at
    # their observed values, assigning both learned additive biases separately.
    coef = torch.special.ndtr(z) * head.ctx_fc2.weight
    saturation = torch.where(unclipped.abs() > 1e-8, clipped / unclipped, 1.0)
    inputs = (coef @ head.ctx_fc1.weight) * n
    bias = (coef @ head.ctx_fc1.bias.unsqueeze(-1)) + head.ctx_fc2.bias
    contributions = torch.cat((inputs, bias), -1) * gate * saturation
    error = (contributions.sum(-1, keepdim=True) - clipped).abs().amax().item()
    if not error < 1e-5:
        raise ValueError(f"Path reconstruction error {error}")
    return clipped.squeeze(-1), contributions, error


def contest(head, state, mask, advantage, variants):
    """Only two candidate physical states per mixed formula are needed.

    For one promoted row, all rivals inside that formula share identical physical
    statistics. Moving the promotion leaves the same two states, assigned to
    different alternatives. The context comparisons are independent of it.
    Per-bag centering cancels in each comparison.
    """
    if not (mask.sum(1) >= 2).all() or (mask & ~state.valid).any():
        raise ValueError("Missing or incomplete group")
    i, j = mask.int().topk(2, dim=1).indices.unbind(1)
    index = torch.arange(len(mask))
    if not torch.equal(state.same[index, i], mask):
        raise ValueError("Require all rivals in one formula")
    ll = torch.zeros_like(state.ll)
    ll[index, i] = advantage
    summary = cw.pair.compute_stream_a_summary_stats(ll, state.valid, state.same)
    tail = torch.cat((state.unexplained, state.survival[:, None]), 1)
    winner = torch.cat((summary[index, i], tail), 1)[:, None, :].expand(-1, mask.shape[1], -1)
    loser = torch.cat((summary[index, j], tail), 1)[:, None, :].expand_as(winner)
    for name, comparisons in variants.items():
        high, terms, error = _score(head, winner, comparisons, advantage == 0)
        low = high if advantage == 0 else _score(head, loser, comparisons, False)[0]
        yield name, (high + advantage, low), terms, error


def comparisons(mask, generated, high, low):
    """Equally weight source pairs inside each formula occurrence."""
    cross = (mask & generated)[:, :, None] & (mask & ~generated)[:, None, :]
    n = cross.sum((1, 2))
    if not (n > 0).all():
        raise ValueError("A source lacks support")
    gen = high[:, :, None] - low[:, None, :]
    db = high[:, None, :] - low[:, :, None]

    def preference(gap):
        return (((gap > 0) & cross).sum((1, 2)) + 0.5 * ((gap == 0) & cross).sum((1, 2))) / n

    both = ((gen > 0) & (db > 0) & cross).sum((1, 2)) / n
    return torch.stack((preference(gen), preference(db), both), 1)


def term_gap(terms, mask, generated):
    def mean(valid):
        w = valid.float() / valid.sum(1, keepdim=True)
        return (terms * w.unsqueeze(-1)).sum(1)

    return mean(mask & ~generated) - mean(mask & generated)


def by_channel(gap):
    copies = gap[15:-1].reshape(3, 24)
    by_col = {name: v.tolist() for i, name in cw.COLUMNS.items() if (v := copies[:, i]).any()}
    return dict(
        total=gap.sum().item(),
        bias=gap[-1].item(),
        physical_inputs=gap[:15].sum().item(),
        raw_all_sf=copies.sum(1).tolist(),
        channels=by_col,
    )


@torch.no_grad()
def measure():
    bags, meta = cw._verified(False)
    del meta
    head = cw._head()
    eligible = cw._masks(bags)
    groups = list(mixed_groups(b for b, ok in zip(bags, eligible, strict=True) if ok))
    result, totals, paths = {}, {}, {}
    n_owners = len({b.owner_id for b, _ in groups})
    max_error = 0.0
    n_pairs = 0
    for chunk in batched(groups, 48):
        group_bags, masks = zip(*chunk, strict=True)
        state = cw.State.tied(group_bags)
        mask = torch.from_numpy(np.stack(masks))
        generated = state.ctx[..., 0] > 0.5
        n_pairs += int(((mask & generated).sum(1) * (mask & ~generated).sum(1)).sum())
        variants = dict(observed_inputs(head, state))
        for level in GRID:
            for tag, (high, low), terms, err in contest(head, state, mask, level, variants):
                rates = comparisons(mask, generated, high, low)
                totals.setdefault((tag, level), []).append(rates)
                if terms is not None:
                    paths.setdefault(tag, []).append(term_gap(terms, mask, generated))
                    max_error = max(max_error, err)
    for name, rows in paths.items():
        result[name] = dict(
            paths=by_channel(torch.cat(rows).double().mean(0)),
            grid={str(d): torch.cat(totals[name, d]).double().mean(0).tolist() for d in GRID},
        )
    return dict(
        simulated=True,
        head=cw._readout(head),
        mixed_formulas=len(groups),
        mixed_owners=n_owners,
        n_pairs=n_pairs,
        max_abs_err=max_error,
        arms=result,
    )


if __name__ == "__main__":
    result = measure()
    print(
        json.dumps(
            dict(allow_promotion=False, mode="paths", usage=process(), results=result), allow_nan=False
        )
    )
