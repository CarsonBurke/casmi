"""Compare the signed sketch to uncompressed held-family ion transfer in paired margins."""

from __future__ import annotations

import json

import numpy as np
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import refit
from casmi.inverse import trajectory_tied as tied
from scripts.discovery import (
    catalogue_replay,
    fit_projection,
    rel_ions,
    trajectory_tied_depth,
)
from scripts.discovery import trajectory_tied_fit as trainer
from scripts.discovery import trajectory_tied_grade as grade
from scripts.discovery import trajectory_tied_probe as probe
from scripts.discovery.refit_model_data import require


def target_margins(bits, group, folds, difference, sketch, *, chunk=2048):
    """Distribute each d or P Pᵀ d through centering and the transfer expression."""
    axes = np.concatenate((difference, (difference @ sketch) @ sketch.T), axis=0)
    raw = np.empty((len(bits), len(axes)), dtype=np.float32)
    for lo in range(0, len(bits), chunk):
        sl = slice(lo, lo + chunk)
        y = np.unpackbits(bits[sl], axis=1).astype(np.float32)
        y /= np.sqrt(y.sum(1))[:, None]
        raw[sl] = y @ axes.T
    _, local, count = np.unique(
        np.stack((group, folds), axis=1),
        return_inverse=True,
        return_counts=True,
        axis=0,
    )
    local = local.reshape(-1)
    totals = np.zeros((len(count), len(axes)), dtype=raw.dtype)
    np.add.at(totals, local, raw)
    totals /= count[:, None]
    raw -= totals[local]
    return raw


def unit_bits(packed):
    x = np.unpackbits(packed, axis=1).astype(np.float32)
    return x / np.sqrt(x.sum(1))[:, None]


def pooled(x, recipient, target):
    # Match the BF16 input cells, promoting the sufficient statistics to FP32.
    quantized = np.empty(x.values.shape, dtype=np.float32)
    for lo in range(0, len(quantized), 1 << 20):
        sl = slice(lo, lo + (1 << 20))
        quantized[sl] = torch.tensor(x.values[sl]).bfloat16().float().numpy()
    matrix = sparse.csr_matrix((quantized, x.indices, x.indptr), shape=(len(target), x.width), copy=False)
    moment = matrix.T @ target
    np.square(quantized, out=quantized)
    if not np.shares_memory(quantized, matrix.data):
        np.square(matrix.data, out=matrix.data)
    power = np.asarray(matrix.sum(axis=0)).ravel()
    return recipient @ (moment / (1 + power[:, None]))


def physical(ions, recipient, target, *, chunk=384):
    """Only target-reachable coordinates need first and second moments."""
    active = recipient.ne(0).any(0).nonzero().flatten()
    q = recipient[:, active].bfloat16().float()
    moment = torch.zeros((len(active), target.shape[1]))
    power = torch.zeros(len(active))
    dependent = torch.from_numpy(target)
    for lo in range(0, len(ions), chunk):
        sl = slice(lo, lo + chunk)
        x = tied.ion_moments(torch.tensor(ions[sl])).index_select(1, active).bfloat16().float()
        moment.addmm_(x.T, dependent[sl])
        power.add_(x.square().sum(0))
    return (q @ (moment / (1 + power[:, None]))).numpy(), len(active)


def paired(a, b, values):
    n = len(a)
    require(values.shape[1] == 2 * n and np.isfinite(values).all(), "bad margins")
    out = {}
    for k, score in zip(("full", "sketch"), np.split(values, 2, axis=1), strict=True):
        rows = np.arange(n)
        u, v = score[a, rows], -score[b, rows]
        out[k] = dict(
            assigned=float((u + v > 0).sum() + 0.5 * (u + v == 0).sum()),
            both=int(((u > 0) & (v > 0)).sum()),
            directional=float(((u > 0).sum() + (v > 0).sum()) * 0.5),
            response_rms=float(np.sqrt(np.mean(((u + v) * 0.5) ** 2))),
            offset_rms=float(np.sqrt(np.mean(((u - v) * 0.5) ** 2))),
        )
    return out


@torch.inference_mode()
def run():
    lab = grade.lab
    root = grade.issuer.ROOT
    signed = lab.prior.entry(root / "grade/grade.json", trajectory_tied_depth.PIN)
    fit = lab.prior.entry(root / "fit/fit.json", signed["fit"])
    require(fit["contract"] == trainer.contract(), "changed fit recipe")
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    _, _, pairs, subsets, _ = lab.reciprocal_indices(c)
    matched = pairs[subsets["close_complete"]]
    selected, ix = np.unique(matched, return_inverse=True)
    a, b = ix.reshape(matched.shape).T
    require(len(a) == 169 and (c.answers[selected] >= 0).all(), "changed pairs")
    pooled_query, ions, _ = probe.inputs(c, selected)
    raw_query = tied.ion_moments(ions)
    truth = unit_bits(c.bank.bits[c.answers[selected]])
    difference = truth[a] - truth[b]
    donor = fit_projection.load()
    projection = tied.sketch(refit.BITS, tied.RANK, "cpu").numpy()
    target = target_margins(donor.bits, donor.groups, trainer.folds(), difference, projection)
    obs = pooled(donor.spectra, pooled_query.numpy(), target)
    del donor
    values, support = physical(rel_ions.load_fit().values, raw_query, target)
    summary = dict(owners=len(selected), active=support, pooled=paired(a, b, obs), ions=paired(a, b, values))
    for key, both, direction in (("pooled", 15, 89.5), ("ions", 18, 92.0)):
        old = summary[key]["sketch"]
        require(
            abs(old["both"] - both) <= 2 and abs(old["directional"] - direction) <= 2,
            "changed sketch replay",
        )
    return summary


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=grant()):
        doc = run()
    print(json.dumps(doc, allow_nan=False))
    print(usage.process(), scope.report())
