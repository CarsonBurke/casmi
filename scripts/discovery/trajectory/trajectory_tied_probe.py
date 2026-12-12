"""Analyze the frozen pre-neural transfer measurements on close same-composition peers."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from casmi.inverse import trajectory_tied as tied
from scripts.discovery import (
    catalogue_replay,
    panel_nested,
    refit_spectra,
    rel_ions,
    trajectory_tied_depth,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_tied_grade as grade
from scripts.discovery.refit_model_data import require


def estimate(q, target, indices, use):
    a, b = indices[use].T
    delta = target[a] - target[b]
    u = (q[a] * delta).sum(1)
    v = -(q[b] * delta).sum(1)
    return dict(
        n=len(u),
        assigned=float((u + v > 0).sum() + 0.5 * (u + v == 0).sum()),
        both=int(((u > 0) & (v > 0)).sum()),
        directional=float(((u > 0).sum() + (v > 0).sum()) * 0.5),
        response_rms=float(((u + v) * 0.5).square().mean().sqrt()),
        offset_rms=float(((u - v) * 0.5).square().mean().sqrt()),
    )


def inputs(c, selected):
    x = refit_spectra.load().for_fit(panel_nested.Plan().rows(0))
    ions = rel_ions.load_receiver()
    require(
        np.array_equal(x.owners, ions.owners)
        and np.array_equal(ions.owners, c.bank.owners)
        and (c.answers[selected] >= 0).all(),
        "incomplete support",
    )
    rows = torch.zeros((len(selected), refit.WIDTH))
    index = x.indices
    values = x.values
    for j, i in enumerate(selected):
        sl = slice(x.indptr[i], x.indptr[i + 1])
        rows[j, torch.tensor(index[sl])] = torch.tensor(values[sl])
    packed = torch.tensor(c.bank.bits[c.answers[selected]])
    bits = refit.unpack(packed, torch.arange(7, -1, -1).byte()).float()
    projected = F.normalize(bits) @ tied.sketch(refit.BITS, tied.RANK, "cpu")
    return rows.bfloat16().float(), torch.tensor(ions.values[selected]), projected


def measurements(plain, ions, state):
    pool, physical = state["transfer"].float()
    codes = {"pooled": tied.apply(plain, pool)}
    raw = tied.ion_moments(ions)
    codes["ions"] = tied.apply(raw.bfloat16().float(), physical)
    original = raw.view(len(raw), -1, tied.MOMENTS)
    for key, coords in (("no_context", range(9, 16)), ("coarse", (3, 4, 7, 8)), ("nominal", range(1, 16))):
        cut = original.clone()
        cut[:, :, list(coords)] = 0
        normalized = F.normalize(cut.flatten(1))
        codes[key] = tied.apply(normalized.bfloat16().float(), physical)
        del normalized, cut
    return codes


def rms(x):
    return float(x.square().mean().sqrt())


@torch.inference_mode()
def run():
    lab = grade.lab
    root = grade.issuer.ROOT
    signed = lab.prior.entry(root / "grade/grade.json", trajectory_tied_depth.PIN)
    fit = lab.prior.entry(root / "fit/fit.json", signed["fit"])
    path = root / "fit/weights.pt"
    require(
        fit["weights"] == data.digest(path)
        and fit["contract"] == grade.issuer.trajectory_tied_fit.contract()
        and signed["arms"] == list(grade.ARMS),
        "unverified weights or role",
    )
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")["both"]
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    _, _, pairs, subsets, _ = lab.reciprocal_indices(c)
    selected, indices = np.unique(pairs, return_inverse=True)
    x, ions, z = inputs(c, selected)
    codes = measurements(x, ions, state)
    effects = {
        tag: {k: estimate(v, z, indices.reshape(pairs.shape), use) for k, v in codes.items()}
        for tag, use in subsets.items()
    }
    mass = state["mass"]
    base = x @ mass[: refit.WIDTH]
    extra = torch.cat((codes["pooled"], codes["ions"]), dim=1).bfloat16().float() @ mass[refit.WIDTH :]
    return dict(
        owners=len(selected),
        base=rms(base),
        extra=rms(extra),
        ratio=rms(extra) / rms(base),
        both=rms(base + extra),
        outcomes=effects,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    print(json.dumps(doc, allow_nan=False), flush=True)
    print(usage.process(), scope.report())
