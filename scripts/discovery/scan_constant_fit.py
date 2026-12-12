"""Fit population intercepts using only signed FIT acquisition statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import yield_reader
from scripts.discovery import event_fit, panel_ancestry, rel_ions
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_fit as source
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_event_20261212/scan_constant_issue")
FIT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
CHECKPOINTS = ("complete", "quality")
LIMITS = (1, 3, 8)
CELLS = ("single", "two_three", "four_eight", "many")
WIDTH = {"inputs": 48, "complete": 80, "quality": 16}


def binding():
    return dict(
        schema="scan.constants.v1",
        checkpoint=FIT,
        role="fit",
        trainer=data.digest(source.__file__),
        code=data.digest(__file__),
        cache=data.digest(yield_reader.__file__),
        features=scan.release.FIT,
        observations=rel_ions.FIT,
        limits=list(LIMITS),
        carrier="suppressed",
        allow_promotion=False,
    )


def models():
    doc = event_fit.verify(source, FIT)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == source.ARMS, "changed checkpoint")
    nets = {}
    for name in CHECKPOINTS:
        net = source.make(name)
        net.load_state_dict(states[name])
        nets[name] = net.eval()
    require(identity == panel_ancestry._identity(path), "modified checkpoint")
    return nets


def response(nets, peaks, context):
    """The two checkpoints see identical acquisition rows and identical coincidences."""
    active = peaks[..., 2] > 0
    require(
        torch.equal(active, context[..., 0] > 0)
        and not torch.any(peaks[..., 6])
        and active.any(1).all()
        and torch.isfinite(context).all(),
        "empty, charged or mismatched acquisition",
    )
    count = active.sum(1).double()
    neighbors = yield_reader.cache(peaks)

    def mean(v):
        return (v * active[..., None]).sum(1, dtype=torch.float64) / count[:, None]

    vectors = {"inputs": mean(context)}
    moments = {}
    for name, net in nets.items():
        encoded = net.encode(context)
        vectors[name] = mean(encoded)
        erased = net.reliability(peaks, neighbors)
        aligned = net.reliability(peaks, (neighbors, encoded[..., :16]))
        moments[name] = mean(torch.stack((erased, aligned), dim=-1))
    return vectors, moments


def group_summary(mask, counts, moments):
    def weights(x):
        erased, aligned = x[mask].mean(0)
        require(min(erased, aligned) > 0, "invalid foreground weight")
        return dict(erased=float(erased), aligned=float(aligned), scale=float(aligned / erased))

    sizes = counts[mask].astype(np.float64)
    require(len(sizes) > 0, "empty exposure group")
    return dict(
        owners=len(sizes),
        scans_equal_owner_ess=len(sizes),
        anchors=int(sizes.sum()),
        anchor_pooled_owner_ess=float(sizes.sum() ** 2 / np.square(sizes).sum()),
        moments={k: weights(v) for k, v in moments.items()},
    )


@torch.no_grad()
def estimate(nets, observations, features, *, block=64):
    n, k, _ = observations.shape
    require(
        tuple(nets) == CHECKPOINTS
        and observations.dtype == np.float32
        and features.shape == (n, k, WIDTH["inputs"])
        and features.dtype == np.uint16,
        "wrong population inputs",
    )
    valid = observations[..., 2] > 0
    counts = valid.sum(1)
    length = observations[:, 0, 9]
    require(
        counts.min() > 0
        and (length >= 1).all()
        and np.array_equal(length.astype(int), length)
        and np.all(valid == (np.arange(k) < counts[:, None]))
        and (observations[..., 9][valid] == np.repeat(length, counts)).all(),
        "wrong acquisition length",
    )
    order = counts.argsort(kind="stable")
    sums = {k: torch.zeros(width, dtype=torch.float64) for k, width in WIDTH.items()}
    moments = {k: np.empty((n, 2), np.float64) for k in nets}
    pairs = 0
    for start in range(0, n, block):
        idx = order[start : start + block]
        width = int(counts[idx[-1]])
        pairs += len(idx) * width**2
        x = torch.from_numpy(features[idx, :width]).view(torch.bfloat16).float()
        p = torch.from_numpy(observations[idx, :width])
        p[..., 6] = 0
        vectors, weights = response(nets, p, x)
        for key in sums:
            sums[key].add_(vectors[key].sum(0))
        for key in weights:
            moments[key][idx] = weights[key].numpy()
    bands = np.searchsorted(LIMITS, length)
    masks = dict(all=np.ones(n, bool), **{k: bands == i for i, k in enumerate(CELLS)})
    return dict(
        scans=int(length.sum()),
        vectors={k: (v / n).tolist() for k, v in sums.items()},
        groups={k: group_summary(m, counts, moments) for k, m in masks.items()},
        pairs=dict(valid=int(np.square(counts).sum()), computed=pairs, padded=n * k**2),
    )


def fit():
    nets = models()
    doc, columns = scan.columns("fit")
    raw = rel_ions.load_fit()
    require(
        doc["owners"] == len(raw) == 70902
        and data.sha(raw.values) == doc["values"]
        and data.sha(raw.owners) == doc["roster"],
        "wrong acquisition archive",
    )
    estimates = estimate(nets, raw.values, columns["features"].read()[0])
    require(
        estimates["scans"] == doc["scans"] and estimates["groups"]["all"]["anchors"] == raw.valid.sum(),
        "changed scan counts",
    )
    return estimates


def load(pin):
    path = ROOT / "fit.json"
    require(
        path.is_file() and not path.is_symlink() and len(pin) == 64 and data.digest(path) == pin,
        "changed intercept estimate",
    )
    doc = json.loads(path.read_text())
    require(
        doc["binding"] == binding()
        and doc["groups"]["all"]["owners"] == 70902
        and tuple(doc["groups"]) == ("all", *CELLS)
        and all(len(doc["vectors"][k]) == size for k, size in WIDTH.items()),
        "wrong intercept ancestry",
    )
    return doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        proof = binding()
        estimate_doc = fit()
        require(binding() == proof, "changed sources")
    ROOT.mkdir(parents=True, exist_ok=True)
    result = dict(binding=proof, **estimate_doc, scope=scope.report(), usage=usage.process())
    with (ROOT / "fit.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(data.digest(ROOT / "fit.json"), result["pairs"], result["usage"], result["scope"])
    print(result["groups"])
