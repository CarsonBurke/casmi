"""Matched-capacity controls on the same physical and conditional readouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.functional import cross_entropy, pad, softplus

from casmi.eval.replay import require
from casmi.v33.source_odds import SourceOdds
from scripts.v33.context_evidence_inputs import Inputs
from scripts.v33.context_evidence_model import (
    ARMS,
    Calibrator,
    Model,
    _conditional,
    _gate,
    _masks,
    _minimize,
    _source_gap,
    _summary,
)

EXTRA = ("partition", "partition_cell", "peak", "source_odds")
CONCENTRATION = ("old_temp", "normalized_temp", "old_mass", "normalized_mass")
SHARPNESS_EDGES = (
    ("old_temp", "source_odds"),
    ("normalized_temp", "normalized"),
    ("old_mass", "normalized"),
    ("normalized_mass", "source_odds"),
    ("old_mass", "source_odds"),
    ("normalized_mass", "normalized"),
)
EDGES = (
    ("partition", "pooled"),
    ("peak", "partition"),
    ("partition_cell", "partition"),
    ("normalized", "partition_cell"),
    ("normalized", "partition"),
    ("normalized", "peak"),
    ("normalized", "source_odds"),
)


def _shift(scores, data, logit):
    """Replace source probabilities but preserve the conditional softmax of each source."""
    mixed = _masks(data).any(-1).all(1)
    old = _source_gap(scores, data)
    offset = torch.where(mixed, logit - old, 0.0)
    return scores + data.gen * offset[:, None]


def _legacy_inputs(data, model):
    e = data.evidence @ model.physical
    local = data.prior @ model.prior + data.proposal @ model.proposal
    bag, stats, _ = _summary(data, e)
    # 'SUPPORT' in prepare_groups. Do not reconstruct the decoder route from zeros.
    routes = data.proposal
    ctx = e.new_zeros((*e.shape, 24))
    ctx[..., 0] = data.gen
    ctx[..., 19] = routes[..., 0]
    ctx[..., 20] = routes[..., 2]
    ctx[..., 21] = (routes[..., 1] + routes[..., 3] + routes[..., 4]).log1p()
    ctx[..., 22] = routes[..., 5].sinh().clamp(0, 1)
    return (e, local, ctx, bag[:, None].expand(-1, e.size(1), -1), data.valid), stats


@dataclass
class Controls:
    partition: Calibrator
    old: SourceOdds

    @torch.no_grad()
    def joint(self, args):
        return torch.cat(
            [
                args[0][i : i + 32] + self.old(*(a[i : i + 32] for a in args))
                for i in range(0, len(args[0]), 32)
            ]
        )

    @torch.no_grad()
    def predict(self, model: Model, data: Inputs, predictions):
        args, stats = _legacy_inputs(data, model)
        pooled = predictions[..., ARMS.index("pooled")]
        conditional = predictions[..., ARMS.index("normalized")]
        # Train and infer partition calibration on the unshifted aggregate.
        raw = args[0] + args[1]
        offset, slope = self.partition.model.calibration(pad(stats, (0, 3))).unbind(-1)
        logit = offset + softplus(slope + 0.541324854612918) * _source_gap(raw, data)
        partition = _shift(pooled, data, logit)
        partition_cell = _shift(conditional, data, logit)
        peak = _shift(pooled, data, _source_gap(conditional, data))
        return torch.stack((partition, partition_cell, peak, self.joint(args)), -1)


def _sharpness(logits, data, target):
    """Fit positive inverse temperatures on supported training choices within each source."""
    valid = target < logits.shape[1]
    idx = torch.where(valid)[0]
    generated = data.gen[idx, target[idx]]
    slopes = []
    for source in (False, True):
        take = idx[generated == source]
        mask = data.valid[take] & (data.gen[take] == source)
        scores = logits[take].double()

        def objective(raw, scores=scores, mask=mask, take=take):
            return cross_entropy(
                (scores * softplus(raw + 0.541324854612918)).masked_fill(~mask, -torch.inf), target[take]
            )

        slopes.append(softplus(_minimize(1, objective) + 0.541324854612918))
    return torch.cat(slopes)


def fit_sharpness(model, controls, data, target):
    args, _ = _legacy_inputs(data, model)
    with torch.no_grad():
        normalized = _conditional(data, args[0], args[1], data.prior @ model.prior, model.normalized)
    return torch.stack([_sharpness(s, data, target) for s in (controls.joint(args), normalized)])


def concentrate(data, predictions, slopes):
    old = predictions[..., (ARMS + EXTRA).index("source_odds")]
    normalized = predictions[..., ARMS.index("normalized")]

    def scaled(scores, temp):
        return _shift(scores * temp[data.gen.long()], data, _source_gap(scores, data))

    return torch.stack(
        (
            scaled(old, slopes[0]),
            scaled(normalized, slopes[1]),
            _shift(normalized, data, _source_gap(old, data)),
            _shift(old, data, _source_gap(normalized, data)),
        ),
        -1,
    )


def fit_controls(model: Model, data: Inputs, target: torch.Tensor) -> Controls:
    idx = torch.where(target < data.valid.shape[1])[0]
    data, target = data.select(idx), target[idx]
    args, stats = _legacy_inputs(data, model)
    mixed = _masks(data).any(-1).all(1)
    truth_gen = data.gen[torch.arange(len(target)), target]
    raw = args[0] + args[1]
    partition = _gate(stats[mixed], _source_gap(raw, data)[mixed], None, truth_gen[mixed])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35964)
        old = SourceOdds(64).train()
        opt = torch.optim.AdamW(old.parameters(), lr=0.003)
        for _ in range(8):
            for rows in torch.randperm(len(target)).split(32):
                opt.zero_grad(set_to_none=True)
                inputs = tuple(a[rows] for a in args)
                score = inputs[0] + old(*inputs)
                loss = cross_entropy(score.masked_fill(~inputs[-1], -torch.inf), target[rows])
                require(loss.isfinite(), "nonfinite source fit")
                loss.backward()
                opt.step()
    return Controls(partition, old.eval())
