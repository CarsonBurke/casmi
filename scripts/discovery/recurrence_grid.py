"""Probe the shifted residual grid on signed observations, without candidate labels."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import event_fit, panel_ancestry, recurrence_batch
from scripts.discovery import recurrence_contrast_fit as trial
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_recurrence_grid_20261212")
FIT = "7e59540f0b222db1c949ab006c4350f1f8b23e5dbb2142fbedc7187a9ab08af2"
UNIT = 1e-5
FRACTION = rr.SHIFT / UNIT - round(rr.SHIFT / UNIT)
STEP = np.array([0.0, FRACTION, -FRACTION])
BOUNDS = (100.0, 250.0)


def bf16(value):
    return torch.from_numpy(np.array(value, dtype=np.float32, copy=True)).bfloat16().float().numpy()


LEVEL = bf16(np.arange(-127, 128) / 127.0)


def probe(mz, residual):
    """Nearest of three modulo-one tick centers, without the window byte."""
    ticks = mz * residual * (5e-6 / UNIT)
    signed = ticks - np.rint(ticks)
    return np.where(signed >= FRACTION / 2, 1, np.where(signed <= -FRACTION / 2, 2, 0))


def snap(mass, code, delta):
    """Integer-shift counterfactual for the nearest compatible raw tick."""
    bins = mass * (5e-6 / UNIT / 127)
    original = np.rint(code * bins - delta)
    replayed = np.rint((original + delta) / bins)
    changed = np.clip(np.rint(original / bins), -127, 127).astype(np.int32)
    changed[delta == 0] = code[delta == 0]
    return changed, replayed != code


def sensitivity(head):
    """Log-rate Lipschitz constants for direct and loss residuals."""
    first = head.attributes.weight.double().abs() * head.scale.double().abs()
    final = head.intensity[1].weight.double().abs()
    combined = (1.1 * (final @ first))[0].detach().numpy()
    return combined[16:18] + combined[18:20]


def heads():
    info = event_fit.verify(trial, FIT)
    path = Path(info["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(tuple(states) == trial.ARMS, "wrong fit")
    out = {}
    for arm, state in states.items():
        net = trial.make(arm)
        net.load_state_dict(state)
        out[arm] = net.eval().omitted
    require(panel_ancestry._identity(path) == identity, "changed fit")
    return out


def features(x, obs):
    h1, _, h3 = obs["hit"].T
    second = obs["second"]
    group = obs["component"]
    projected = obs["projected"]
    branch = obs["carrier"]
    degree = x.starts[group + 1] - x.starts[group]
    return bf16(
        np.column_stack(
            (
                x.context[group],
                obs["errors"],
                np.abs(obs["errors"]),
                np.where(second, (h1 & 15) - 6, (h3 & 7) - 4),
                np.where(second, (h1 >> 4) & 1, h3 >> 3),
                obs["isotope"],
                second,
                second & (h1 >= 64),
                (branch & 15) > 0,
                (branch & 16) > 0,
                (branch & 32) > 0,
                projected,
                projected / degree,
                obs["siblings"],
                obs["supported"],
            )
        )
    )


def score(head, fields, family):
    rates = head(SimpleNamespace(features=torch.from_numpy(fields)), torch.empty(0))
    return np.bincount(family, weights=rates.numpy())


def census(x, obs, fields, mz, phase, g0, g1):
    """Give each distinct supported component-window one unit, splitting aliases."""
    g = obs["component"] - g0
    keys = g * 3 + phase
    count = np.bincount(keys, minlength=(g1 - g0) * 3)
    weights = 1.0 / count[keys]
    band = np.searchsorted(BOUNDS, x.context[g0:g1, 0].astype(np.float32) * 1e3, side="right")[g]
    raw = probe(mz, obs["errors"][:, 0].astype(np.float64))
    observed = probe(fields[:, 0].astype(np.float64) * 1e3, fields[:, 16])
    return np.stack(
        [
            np.bincount(9 * band + 3 * phase + k, weights=weights, minlength=27).reshape(3, 3, 3)
            for k in (observed, raw)
        ]
    )


def summarize(values):
    pos = []
    for table in values:
        bands = [*table, table.sum(0)]
        result = []
        for b in bands:
            n = b.sum(1)
            require(np.all(n > 0), "missing displacement window")
            result.append(
                dict(
                    count=n.round().astype(int).tolist(),
                    accuracy=float(np.mean(np.diag(b) / n)),
                    confusion=(b / n[:, None]).tolist(),
                )
            )
        pos.append(result)
    return dict(bf16=pos[0], strongest=pos[1])


def assess(role, rates, limit):
    x = rr.load(role, recurrence_batch.segments.PINS[role])
    segments = recurrence_batch._read_segments(role, None)
    local = segments["local"][0]
    span = segments["span"][0]
    stats = np.zeros((2, 3, 3, 3), np.float64)
    changes, bounds = [], []
    shifted = ambiguous = changed = 0
    first = np.r_[0, np.flatnonzero(np.diff(x.owner)) + 1, len(x.owner)]
    for q in range(0, len(first) - 1, 32):
        stop = min(q + 32, len(first) - 1)
        lo, hi = first[q] * 128, first[stop] * 128
        if x.off[hi] == x.off[lo]:
            continue
        obs = x.decode(np.arange(lo, hi, dtype=np.int32))
        fields = features(x, obs)
        phase = obs["phase"]
        slot = obs["slot"]
        source = slice(x.off[lo], x.off[hi])
        family = span[slot, 0] - span[lo, 0] + (local[source] & 65535)
        mz = x.mark[obs["member"], 0].astype(np.float64)
        pmz = x.scan[obs["scan"], 0].astype(np.float64)
        stats += census(x, obs, fields, mz, phase, x.axis[q], x.axis[stop])
        code = x.events[source, 8:10].astype(np.int32) - 128
        a, failed_a = snap(mz, code[:, 0], STEP[phase])
        b, failed_b = snap(np.hypot(mz, pmz), code[:, 1], -STEP[phase])
        displaced = phase != 0
        shifted += int(displaced.sum())
        ambiguous += int((displaced & (failed_a | failed_b)).sum())
        before = score(rates, fields, family)
        replacement = np.column_stack((LEVEL[a + 127], LEVEL[b + 127]))
        diff = np.abs(replacement - fields[:, 16:18])
        changed += int((diff.max(1) > 0).sum())
        bounds.append(diff[displaced] @ limit)
        fields[:, 16:18] = replacement
        fields[:, 18:20] = np.abs(replacement)
        after = score(rates, fields, family)
        axis = np.arange(hi - lo)
        owner = np.repeat(axis, np.diff(span[lo : hi + 1, 0]))
        active = np.bincount(slot[displaced] - lo, minlength=len(axis)) > 0
        # Numerator unchanged, as only displaced events move.
        impact = np.bincount(owner, weights=np.log1p(before / 3) - np.log1p(after / 3), minlength=len(axis))
        changes.append(impact[active])
    perturbation = np.abs(np.concatenate(changes))
    upper = np.concatenate(bounds)
    return dict(
        observed=summarize(stats),
        shifted=shifted,
        changed=changed,
        inconsistent=ambiguous,
        active_offers=len(perturbation),
        median_p95_p99_max=np.percentile(perturbation, [50, 95, 99, 100]).tolist(),
        conditional_bound=np.percentile(upper, [50, 95, 99, 100]).tolist(),
    )


@torch.no_grad()
def run():
    model = heads()
    lipschitz = {k: sensitivity(v) for k, v in model.items()}
    report = dict(
        fit=FIT,
        verifier=data.digest(__file__),
        analytic={
            k: dict(direct=float(v[0]), loss=float(v[1]), one_step=float(v.sum() * np.diff(LEVEL).max()))
            for k, v in lipschitz.items()
        },
    )
    print("analytic", report["analytic"], flush=True)
    for role in ("history", "prospective"):
        row = assess(role, model["centered"], lipschitz["conditional"])
        print(
            role,
            {k: v for k, v in row.items() if k != "observed"},
            [x["accuracy"] for x in row["observed"]["bf16"]],
            usage.process(),
            flush=True,
        )
        report[role] = row
    path = ROOT / "grid.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(data.digest(path), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(scope.report(), flush=True)
