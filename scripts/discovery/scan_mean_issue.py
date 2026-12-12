"""Replace the two projections of a frozen scan reader independently."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from scripts.discovery import event_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_issue as source

TRIAL = sys.modules[__name__]
ROOT = Path("data/tmp/discovery_scan_mean_20261212/issue")
TRAIN = source.TRAIN
Table = source.Table
EventTable = source.EventTable
EVENT_AXES = source.EVENT_AXES
DEPENDENCIES = (source, *source.DEPENDENCIES)
MODELS = (
    "complete",
    "erased",
    "reverse",
    "mean_scan",
    "mean_owner",
    "quality_aligned",
    "assignments_aligned",
    "quality_only",
    "assignments_only",
    "quality_scan",
    "assignments_scan",
    "cross",
    "repeat",
)
ARMS = (*MODELS, *(k + "_joint" for k in MODELS))
PRIMARY = ("complete", "mean_scan")
PAIRS = (
    PRIMARY,
    ("mean_scan", "mean_owner"),
    ("mean_owner", "erased"),
    ("quality_aligned", "mean_scan"),
    ("assignments_aligned", "mean_scan"),
    ("complete", "quality_aligned"),
    ("complete", "assignments_aligned"),
    ("complete", "quality_only"),
    ("complete", "assignments_only"),
    ("quality_only", "erased"),
    ("assignments_only", "erased"),
    ("quality_only", "quality_scan"),
    ("assignments_only", "assignments_scan"),
    ("mean_scan", "reverse"),
    ("complete", "reverse"),
    ("complete", "cross"),
    ("complete", "erased"),
)
COMPARISONS = (*PAIRS, *((a + "_joint", b + "_joint") for a, b in PAIRS))


def binding(fit, role):
    return dict(
        source.binding(fit, role),
        schema="casmi.discovery.scan-mean.issue.v1",
        issuer=data.digest(__file__),
        source=data.digest(source.__file__),
        arms=list(ARMS),
        deterministic=True,
    )


def group_means(peaks, embedding):
    """Equal-weight means in FP32, using only active anchor rows in each group."""
    with torch.autocast(peaks.device.type, enabled=False):
        active = peaks[..., 2] > 0
        key = peaks[..., 5]
        x = embedding.float().masked_fill(~active[..., None], 0)
        same = (key[:, :, None] == key[:, None, :]) & active[:, None, :] & active[:, :, None]
        scan = torch.bmm(same.float(), x) / same.sum(-1, keepdim=True).clamp_min(1)
        mean = x.sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        owner = mean[:, None] * active[..., None]
    return scan.to(embedding.dtype), owner.to(embedding.dtype)


def interventions(net, args, context):
    """One rate calculation for each assignment, reused across foreground alternatives."""
    p, peaks, env, second, neighbors = args
    aligned = net.encode(context.to(peaks.dtype))
    scan, owner = group_means(peaks, aligned)
    reverse = net.encode(TRAIN.model.reverse(peaks, context).to(peaks.dtype))
    scores = {}

    def evaluate(assignment, **qualities):
        left, right = p, second
        if assignment is not None:
            shifts = assignment[:, :, -64:].unflatten(-1, (2, 32))
            left, right = TRAIN.model.perturb(p, second, shifts)
        rates = net.rates(left, peaks, env, right)
        for name, quality in qualities.items():
            observation = neighbors if quality is None else (neighbors, quality[..., :16])
            scores[name] = net.marginal(rates, p[3], peaks, observation)

    evaluate(aligned, complete=aligned, assignments_aligned=scan, assignments_only=None)
    evaluate(scan, mean_scan=scan, quality_aligned=aligned, assignments_scan=None)
    evaluate(None, erased=None, quality_only=aligned, quality_scan=scan)
    evaluate(owner, mean_owner=owner)
    evaluate(reverse, reverse=reverse)
    return scores


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    context = table.scan_context[ids]
    baseline, earlier = source.reference(), source.parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = interventions(nets["complete"], args, context)
        scores["cross"] = baseline(*args)
        scores["repeat"] = earlier(*args)
    effects = tuple(scores[k] for k in MODELS)
    return torch.stack((*effects, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    event_issue.main(TRIAL)
