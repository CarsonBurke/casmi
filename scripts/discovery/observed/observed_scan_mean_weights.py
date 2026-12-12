"""Attribute the signed 39963 quality response on nominal raw anchors without labels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import ion_hazard, yield_reader
from scripts.discovery import event_fit, observed_bridge_issue, observed_bridge_release, panel_ancestry
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_mean_issue as issue
from scripts.discovery.refit_model_data import require

FIT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
OUT = Path("data/tmp/discovery_observed_event_20261212/scan_mean_issue")
BLOCKS = {
    "density": (0, 8),
    "exposure": (8, 14),
    "direct": (14, 24),
    "calibration": (24, 28),
    "preference": (28, 32),
    "loss": (32, 36),
    "echo": (36, 42),
    "isotope": (42, 48),
}
SECTIONS = {"quality": (0, 16), "primary": (16, 48), "secondary": (48, 80)}


def reader():
    header = event_fit.verify(issue.TRAIN, FIT)
    path = Path(header["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == issue.TRAIN.ARMS, "changed measurements")
    net = issue.TRAIN.make("complete")
    net.load_state_dict(states["complete"])
    require(panel_ancestry._identity(path) == identity, "modified weights")
    return net.eval()


def observations(role):
    require(role in observed_bridge_issue.ROLES, "raw development roles only")
    doc, fields = scan.columns(role)
    root = observed_bridge_issue.ROOT / role
    pin = observed_bridge_release.PINS[role]
    receipt = root / "receipt.json"
    require(data.digest(receipt) == pin, "changed observation receipt")
    files = json.loads(receipt.read_text())["files"]
    path = root / "values.npy"
    require(data.digest(path) == files["values"], "wrong foreground measurements")
    peaks = np.load(path, allow_pickle=False)
    require(
        data.sha(peaks) == doc["values"]
        and peaks.dtype == np.float32
        and peaks.shape == (doc["owners"], 96, 16),
        "wrong nominal observation axes",
    )
    x = fields["features"].read()[0]
    require(
        x.dtype == np.uint16
        and x.shape == (*peaks.shape[:2], len(scan.FIELDS))
        and np.array_equal(x[..., 0] > 0, peaks[..., 2] > 0),
        "changed acquisition mask",
    )
    return (
        torch.from_numpy(peaks),
        torch.from_numpy(x.copy()).view(torch.bfloat16),
        dict(owners=doc["roster"], observations=pin, acquisition=getattr(scan.release, role.upper())),
    )


def _secant(a, b, *, silu=False):
    """Smooth activations. The midpoint derivative is stable at coincident endpoints."""
    a, b = a.double(), b.double()
    fa, fb = a.sigmoid(), b.sigmoid()
    m = (a + b) * 0.5
    p = m.sigmoid()
    d = p * (1 - p)
    if silu:
        fa, fb, d = a * fa, b * fb, p + m * d
    width = b - a
    small = width.abs() < 1e-7
    return torch.where(small, d, (fb - fa) / width.masked_fill(small, 1))


def contributions(net, x, peaks, neighbors, embedding):
    """Split foreground changes additively given the actual SiLU gates."""
    first, active, read = net.exposure.rule
    base = first(ion_hazard.exposure_features(peaks)) + net.repeat(neighbors.float())
    original, shifted = net.encode[0], net.encode[-1]
    require(
        original.bias is shifted.bias is None
        and isinstance(net.encode[1], torch.nn.SiLU)
        and isinstance(active, torch.nn.SiLU),
        "unexpected measurement map",
    )
    gate = original(x).sigmoid().double()
    after = base + embedding[..., :16]
    slope = 2 * _secant(read(active(base)), read(active(after)))
    local = _secant(base, after, silu=True) * read.weight.double()
    gain = ((local @ shifted.weight[:16].double()) * gate) @ original.weight.double()
    effect = x.double() * gain * slope * (peaks[..., 2:3] > 0)
    return effect, gate


def projections(net, x, gate, z, by_scan, by_owner):
    """Split projected squared norm by scale and column under fixed learned gates."""
    result = {}
    first, _, second = net.encode
    for section, (a, b) in SECTIONS.items():
        own = by_owner[:, a:b].double()
        scan_mean = by_scan[:, a:b].double()
        full = z[:, a:b].double()
        residual = full - scan_mean
        total = full.square().sum()
        scale = torch.stack([v.square().sum() for v in (own, scan_mean - own, residual)])
        require(torch.isclose(scale.sum(), total, rtol=1e-6), "nonorthogonal means")

        def split(vector, block=slice(a, b)):
            hidden = (vector @ second.weight[block].double()) * gate
            fields = ((hidden @ first.weight.double()) * x.double()).sum(0)
            require(torch.isclose(vector.square().sum(), fields.sum(), rtol=1e-5, atol=1e-7), "lost term")
            return fields

        result[section] = (scale, split(full), split(residual))
    return result


def summary(x):
    return dict(mean=x.mean().item(), rms=x.square().mean().sqrt().item())


def moment(x):
    return {k: summary(v) for k, v in zip(scan.FIELDS, x.unbind(1), strict=True)}


def shares(raw):
    result = {}
    for name, parts in raw.items():
        scale, all_features, within = (torch.stack(v).sum(0) for v in zip(*parts, strict=True))
        levels = ("owner", "between", "within")
        mapping = dict(zip(levels, (scale / scale.sum()).tolist(), strict=True))
        for axis, value, denominator in (("all", all_features, scale.sum()), ("residual", within, scale[2])):
            weight = value / denominator.clamp_min(1e-20)
            mapping[axis] = dict(
                fields=dict(zip(scan.FIELDS, weight.tolist(), strict=True)),
                groups={k: weight[a:b].sum().item() for k, (a, b) in BLOCKS.items()},
            )
        result[name] = mapping
    return result


@torch.no_grad()
def inspect(net, peaks, context):
    valid = peaks[..., 2] > 0
    weights = []
    changes = []
    parts = {k: [] for k in SECTIONS}
    for i in range(0, len(peaks), 32):
        block = slice(i, i + 32)
        p, x, mask = peaks[block], context[block].float(), valid[block]
        if not mask.any():
            continue
        neighbors = yield_reader.cache(p)
        z = net.encode(x)
        scan_mean, owner = issue.group_means(p, z)
        effects, gate = contributions(net, x, p, neighbors, z)
        measured = [net.reliability(p, neighbors)]
        measured += [net.reliability(p, (neighbors, v[..., :16])) for v in (owner, scan_mean, z)]
        weights.append(torch.stack(measured, dim=-1)[mask].double())
        changes.append(effects[mask])
        section = projections(net, x[mask], gate[mask], z[mask], scan_mean[mask], owner[mask])
        for k, v in section.items():
            parts[k].append(v)
    erased, owner, scan_mean, aligned = torch.cat(weights).unbind(1)
    terms = torch.cat(changes)
    discrepancy = ((aligned - erased) - terms.sum(1)).abs().max().item()
    require(discrepancy < 1e-5, "foreground decomposition failed")
    dense = context[..., 0].float()[valid] > math.log1p(96)
    heavy = peaks[..., 2][valid] >= 550
    rows = {}
    for k, mask in (("all", torch.ones_like(dense)), ("dense", dense), ("sparse", ~dense), ("heavy", heavy)):
        if not mask.any():
            continue
        rows[k] = dict(
            anchors=mask.sum().item(),
            erased=summary(erased[mask]),
            aligned=summary(aligned[mask]),
            owner=summary((owner - erased)[mask]),
            scan=summary((scan_mean - owner)[mask]),
            individual=summary((aligned - scan_mean)[mask]),
            delta=summary((aligned - erased)[mask]),
            fields=moment(terms[mask]),
            groups={k: summary(terms[mask, a:b].sum(1)) for k, (a, b) in BLOCKS.items()},
        )
    return dict(cells=rows, projections=shares(parts), discrepancy=discrepancy)


def main():
    with usage.Scope() as scope:
        net = reader()
        reports = {}
        for role in observed_bridge_issue.ROLES:
            peaks, context, proof = observations(role)
            reports[role] = dict(proof=proof, **inspect(net, peaks, context))
            print(role, reports[role]["cells"]["all"]["groups"], flush=True)
    result = dict(
        schema="observed.scan.mean.attribution.v1",
        fit=FIT,
        script=data.digest(__file__),
        dependencies={k.__name__: data.digest(k.__file__) for k in (issue, scan, ion_hazard, yield_reader)},
        reports=reports,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    path = OUT / "weights.json"
    with path.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(data.digest(path), result["usage"], result["scope"])


if __name__ == "__main__":
    main()
