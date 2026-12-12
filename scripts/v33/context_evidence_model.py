"""Support-conditional physical likelihood, choice and independent source calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy, softplus

from casmi.eval.replay import require
from casmi.v33.source_odds import CalibratedSource, _cell_shift
from scripts.v33.context_evidence_inputs import Inputs

RIDGE = 0.003
ARMS = (
    "raw",
    "physical",
    "pooled",
    "normalized",
    "agreement",
    "pooled_clear",
    "normalized_clear",
    "agreement_clear",
)


def _minimize(n: int, objective):
    def value(v):
        x = torch.as_tensor(v).requires_grad_()
        cost = objective(x) + 0.5 * RIDGE * x.square().sum()
        grad = torch.autograd.grad(cost, x)[0]
        return float(cost.detach()), grad.detach().numpy()

    result = minimize(value, np.zeros(n), method="L-BFGS-B", jac=True, options={"gtol": 1e-5, "ftol": 1e-8})
    require(np.isfinite(result.fun) and result.success, f"optimization failed {result.message}")
    return torch.tensor(result.x, dtype=torch.float32)


def _choice(features, mask, target, base=None):
    """One full-batch fit. Every coefficient uses the same fixed quadratic penalty."""
    features = features.double()
    if base is not None:
        base = base.double()

    def objective(v):
        score = features @ softplus(v) if base is None else base + features @ v
        return cross_entropy(score.masked_fill(~mask, -torch.inf), target)

    return _minimize(features.shape[-1], objective)


def _masks(data):
    return torch.stack((~data.gen & data.valid, data.gen & data.valid), 1)


def corroboration(e, d, data):
    """Log Bayes factor for catalogue agreement relative to same-formula alternatives."""
    catalogue = data.valid & ~data.gen
    adjusted = d + _cell_shift(torch.zeros_like(d), d, catalogue, data.cell)
    # Empty catalogues have no competition. Their change is zero.
    valid = catalogue.any(-1)
    a = (e + adjusted).masked_fill(~catalogue, -torch.inf).logsumexp(-1)
    b = e.masked_fill(~catalogue, -torch.inf).logsumexp(-1)
    return torch.where(valid, a - b, 0.0)


def _summary(data, physical):
    # Real agreement statistics replace the absent v33 live unexplained summaries.
    obs = data.evidence
    posterior = physical.masked_fill(~data.valid, -torch.inf).softmax(-1)
    typical = (posterior[..., None] * obs).sum(1)

    def compare(i, j):
        scores = obs[..., i].masked_fill(~data.valid, -torch.inf)
        leaders = scores == scores.amax(1, keepdim=True)
        return obs[..., j].masked_fill(~leaders, 0).sum(1) / leaders.sum(1).clamp_min(1)

    bag = torch.cat((typical, compare(0, 2)[:, None], compare(2, 0)[:, None]), -1)
    masks = _masks(data)
    e = physical[:, None].masked_fill(~masks, -torch.inf)
    present = masks.any(-1)
    peak = e.amax(-1).masked_fill(~present, 0.0)
    weights = e.masked_fill(~present[..., None], 0).softmax(-1).masked_fill(~masks, 0)
    deficits = (weights * (peak[..., None] - physical[:, None])).sum(-1).asinh()
    return bag, torch.cat((bag, deficits), -1), peak[:, 1] - peak[:, 0]


@dataclass
class Calibrator:
    model: CalibratedSource
    agreement: float


def _gate(stats, gap, agreement, truth):
    z, h, y = stats.double(), gap.double(), truth.double()
    n = z.shape[-1]

    def objective(v):
        offset = z @ v[:n] + v[n]
        scale = softplus(z @ v[n + 1 : 2 * n + 1] + v[2 * n + 1] + 0.541324854612918)
        pred = offset + scale * h
        if agreement is not None:
            pred = pred - softplus(v[-1]) * agreement.double()
        return binary_cross_entropy_with_logits(pred, y)

    p = _minimize(2 * (n + 1) + int(agreement is not None), objective)
    head = CalibratedSource()
    with torch.no_grad():
        weights = p[: 2 * (n + 1)].view(2, -1)
        head.calibration.weight[:, :n].copy_(weights[:, :-1])
        head.calibration.bias.copy_(weights[:, -1])
    return Calibrator(head.eval(), float(softplus(p[-1])) if agreement is not None else 0.0)


def _source_gap(scores, data):
    z = scores[:, None].masked_fill(~_masks(data), -torch.inf).logsumexp(-1)
    return z[:, 1] - z[:, 0]


def _conditional(data, physical, local, d, gate):
    """Use the shipped conditioned model exactly, then apply a source-only prior update."""
    bag, stats, gap = _summary(data, physical)
    ctx = physical.new_zeros((*physical.shape, 15))
    ctx[..., 0] = data.gen
    delta = gate.model(physical, local, ctx, bag[:, None], data.valid, data.cell)
    vote = gate.agreement * corroboration(physical, d, data)
    score = physical + delta - data.gen * vote[:, None]
    # Closed-form compact optimization must match the actual V33 head.
    offset, slope = gate.model.calibration(torch.nn.functional.pad(stats, (0, 3))).unbind(-1)
    expected = offset + softplus(slope + 0.541324854612918) * gap - vote
    mixed = _masks(data).any(-1).all(1)
    require(
        torch.allclose(_source_gap(score, data)[mixed], expected[mixed], atol=1e-5, rtol=1e-5),
        "candidate log odds disagree with trained calibration",
    )
    return score


@dataclass
class Model:
    physical: torch.Tensor
    prior: torch.Tensor
    proposal: torch.Tensor
    intercept: float
    normalized: Calibrator
    agreement: Calibrator

    @torch.no_grad()
    def predict(self, data: Inputs):
        physical = data.evidence @ self.physical
        outputs = dict(raw=data.evidence[..., 0], physical=physical)
        for suffix in ("", "_clear"):
            d = data.prior @ self.prior if not suffix else torch.zeros_like(physical)
            local = d + data.proposal @ self.proposal
            outputs["pooled" + suffix] = physical + local + data.gen * self.intercept
            for name in ("normalized", "agreement"):
                outputs[name + suffix] = _conditional(data, physical, local, d, getattr(self, name))
        return torch.stack([outputs[k] for k in ARMS], -1)


def fit(data: Inputs, target: torch.Tensor) -> Model:
    """Fit only supported training answers. No cohort, chemistry key or question ID enters the model."""
    idx = torch.where(target < data.valid.shape[1])[0]
    data, target = data.select(idx), target[idx]
    rows = torch.arange(len(target))
    require(data.valid[rows, target].all(), "unsupported choice")
    w = softplus(_choice(data.evidence, data.valid, target))
    physical = data.evidence @ w
    truth_gen = data.gen[rows, target]
    within = data.valid & (data.cell == data.cell[rows, target, None])
    require(not (within & (data.gen != truth_gen[:, None])).any(), "formula cell crosses sources")

    # Fit the two local experts independently, with the same ridge per positive.
    def local(features, group):
        require(group.any(), "source absent from training")
        return _choice(features[group], within[group], target[group], physical[group])

    p = local(data.prior, ~truth_gen)
    r = local(data.proposal, truth_gen)
    d = data.prior @ p
    raw = physical + d + data.proposal @ r
    mixed = _masks(data).any(-1).all(1)
    y = truth_gen[mixed].double()
    score = _source_gap(raw, data)[mixed].double()
    intercept = _minimize(1, lambda b: binary_cross_entropy_with_logits(score + b, y))
    _, stats, gap = _summary(data, physical)
    agreement = corroboration(physical, d, data)[mixed]
    return Model(
        w,
        p,
        r,
        float(intercept[0]),
        _gate(stats[mixed], gap[mixed], None, y),
        _gate(stats[mixed], gap[mixed], agreement, y),
    )
