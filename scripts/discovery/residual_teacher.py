"""Build two family-disjoint physical first-pass predictions on the mixed FIT axis."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_lab
from scripts.discovery import atom_repriced as priced
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha

mixed = priced.mixed
base = mixed.contest.base
ROOT = Path("data/tmp/discovery_residual_teacher_20261212")
EPOCHS = 12


def split(family, owners, validation, fold):
    # Hash another bit than the high nibble that defines final validation.
    high = (family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> 59
    take = (high[owners] & 1) == fold
    fit = ~take & ~validation
    require(
        not np.intersect1d(family[owners[fit]], family[owners[take | validation]]).size,
        "receiving or validation family used",
    )
    return fit, take


def binding():
    return dict(code=digest(__file__), teacher=atom_lab.binding(priced, None), epochs=EPOCHS)


def prepare(fold):
    fit = priced.make(None)
    labels = mixed.bank.load(mixed.PIN)
    owners = fit.measurements.owners.cpu().numpy()
    valid = labels.held[owners]
    learned, test = split(labels.family, owners, valid, fold)
    keep = torch.as_tensor(learned[fit.rows.cpu().numpy()], device="cuda")
    fit.rows = fit.rows[keep]
    fit.positions = fit.positions[keep]
    fit.lengths = fit.lengths[keep]
    require(len(fit.rows) == learned.sum(), "incomplete train partition")
    # Replace the decoder background. Each unique training molecule contributes once.
    rows = torch.as_tensor(np.unique(owners[learned]), device="cuda")
    index, weight = [x.raw for x in fit.fine]
    background = torch.full((49152,), 1 / 49152, device="cuda", dtype=torch.float64)
    for block in rows.split(2048):
        ix = index[block].long()
        w = weight[block].double().masked_fill(ix >= 49152, 0.0)
        w = w / w.sum(1, keepdim=True).clamp_min(1.0e-12)
        background.scatter_add_(0, ix.clamp_max(49151).flatten(), w.flatten())
    fit.net.background.copy_((background / background.sum()).log())
    steps = EPOCHS * math.ceil(len(fit.rows) / mixed.BATCH)
    t = torch.arange(1, steps + 1, device="cuda") / steps
    fit.rates = 0.00045 * torch.where(
        t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
    )
    return (
        fit,
        np.flatnonzero(test),
        dict(
            train=int(learned.sum()),
            unique=len(rows),
            family=sha(labels.family),
            learned=sha(learned),
            test=sha(test),
            axis=fit.axis,
        ),
    )


@torch.inference_mode()
def evaluate(fit, rows, profile):
    net = fit.net.eval()
    ids = torch.as_tensor(rows, device="cuda")
    positions = ids[:, None] * fit.width + torch.arange(fit.width, device="cuda")
    lengths = fit.graph.lengths(positions.flatten()).view_as(positions).amax(1)
    bucket = torch.bucketize(lengths, torch.tensor(base.BUCKETS, device="cuda"))
    counts = bucket.bincount(minlength=len(base.BUCKETS)).tolist()
    out = torch.zeros((2, len(rows), fit.width), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for width, group in zip(base.BUCKETS, bucket.argsort().split(counts), strict=True):
            for block in group.split(32):
                if not len(block):
                    continue
                q = ids[block]
                z = net.molecules(fit.graph.gather(positions[block].flatten(), width))
                peaks = fit.measurements.get(q, 0)
                s = net.measurements(peaks)
                intensity = peaks.context[..., 0].square()
                weak = intensity < 0.01 * intensity.amax(1, keepdim=True)
                censored = s.query.clone()
                censored[..., 3].masked_fill_(weak, 0.0)
                scores = torch.stack([net.scores(z, x)[2] for x in (s, s._replace(query=censored))])
                out[:, block] = scores.float().masked_fill(~fit.valid[q][None], 0.0)
                if profile:
                    break
    result = out.cpu().numpy()
    require(np.isfinite(result).all(), "invalid teacher")
    return result


def run(fold, profile):
    spec = binding()
    root = ROOT / str(fold)
    if not profile:
        root.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        start = perf_counter()
        fit, rows, axis = prepare(fold)
        print("train", axis["train"], "receive", len(rows), flush=True)
        epochs = []
        for _ in range(1 if profile else EPOCHS):
            epochs.append(fit.epoch(96 if profile else None))
            print(json.dumps(epochs[-1]), flush=True)
        infer = perf_counter()
        scores = evaluate(fit, rows, profile)
        last = perf_counter()
        stats = dict(
            elapsed=last - start, issue=last - infer, reserved=torch.cuda.max_memory_reserved() / 2**30
        )
        require(binding() == spec, "code changed")
        if not profile:
            pin = archive.save(root / "prices.npz", rows=rows, scores=scores)
    if profile:
        print(json.dumps(stats | dict(scope=scope.report(), process=usage.process())))
    else:
        archive.publish(
            root / "issue.json",
            scope,
            binding=spec,
            axis=axis,
            fold=fold,
            epochs=epochs,
            sha256=pin,
            allow_promotion=False,
            allow_evaluation=False,
            **stats,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=(0, 1))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    base.refit_model.configure()
    torch.manual_seed(37883)
    run(args.fold, args.profile)
