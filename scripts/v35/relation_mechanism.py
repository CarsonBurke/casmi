"""Where do shared-ion relations change trained logits? Anonymous fit observations only."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.functional import silu

from casmi.compile_cache import grant
from casmi.usage import Scope, process
from scripts.v35 import provenance, relation_fit, train

FIT = "e182def85f3bc6dbe08ba9e82257782d385c16721e7ee73d84f87156ff5e3a28"
OUTPUT = Path("data/tmp/v35_relation_mechanism_20261211/report.json")
ARMS = ("paired", "recycled")
MODES = ("native", "independent", "diagonal", "no_project")
EXTRA = ("no_recycle", "independent_first", "independent_last")
TOL = 1e-11


def sample(grid, count=1024):
    """Uniform sampling targets acquisitions. No source drawing IDs enter the resulting grid."""
    start, off = grid["start"], grid["ion_off"]
    eligible = np.flatnonzero(np.diff(start) >= 4)
    take = np.sort(np.random.default_rng(37632).choice(eligible, count, replace=False))

    def gather(boundaries, rows):
        sizes = boundaries[rows + 1] - boundaries[rows]
        offsets = np.r_[0, sizes.cumsum()]
        pos = np.arange(offsets[-1]) + np.repeat(boundaries[rows] - offsets[:-1], sizes)
        return offsets, pos

    small, slots = gather(start, take)
    ions, peaks = gather(off, slots)
    return {
        "start": small,
        "ion_off": ions,
        "global": grid["global"][slots],
        "obs": grid["obs"][peaks],
    }, hashlib.sha256(take.astype("<i8")).hexdigest()


def parameters(models):
    initial, _ = relation_fit.initialize()
    result = {}
    for arm, m in models.items():
        layers = {}
        for name, layer in m.named_children():
            old = getattr(initial[arm], name)
            a, b = [torch.nn.utils.parameters_to_vector(mod.parameters()).double() for mod in (layer, old)]
            layers[name] = dict(norm=a.norm().item(), displacement=(a - b).norm().item())
            if name in ("project", "recycle"):
                s = torch.linalg.svdvals(layer.weight)
                layers[name]["spectral_norm"] = s[0].item()
                layers[name]["stable_rank"] = (s.square().sum() / s[0].square()).item() if s[0] else 0.0
        result[arm] = layers
    return result


class Step(NamedTuple):
    state: torch.Tensor
    relation: torch.Tensor
    projected: torch.Tensor


def steps(model, z, valid, live, modes):
    """Share the factors across lesions of one incoming edge state."""
    x = model.factors(model.norm(z))
    keep = valid[:, None, :, None] & live[:, None, None, :]
    a, b, v, gate = x.permute(0, 3, 1, 2).masked_fill(~keep, 0).chunk(4, dim=1)
    count = live.sum(1).clamp_min(1)[:, None, None, None]
    width = valid.sum(1)[:, None, None, None]
    out = {}
    if "native" in modes:
        joint = (a @ b.transpose(-1, -2)) / count
    if "independent" in modes or "diagonal" in modes:
        mean_a, mean_b = a.sum(-1, keepdim=True) / count, b.sum(-1, keepdim=True) / count
        marginal = mean_a * mean_b.transpose(-1, -2)
        independent = mean_a * ((mean_b.transpose(-1, -2) @ v) / width)
    for mode in modes:
        if mode == "native":
            relation, message = joint, (joint @ v) / width
        elif mode == "independent":
            relation, message = marginal, independent
        elif mode == "diagonal":
            # Restore E[a_i b_i] - E[a_i]E[b_i] only on i=j. Keep all independent rival terms.
            delta = (a * b).sum(-1, keepdim=True) / count - mean_a * mean_b
            relation = marginal + torch.diag_embed(delta.squeeze(-1))
            message = independent + delta * v / width
        elif mode == "no_project":
            relation = a.new_zeros((*a.shape[:-1], a.shape[-2]))
            message = torch.zeros_like(v)
        else:
            raise ValueError("Unknown intervention")
        projected = model.project((gate.sigmoid() * message).permute(0, 2, 3, 1))
        u = z + projected
        out[mode] = Step(u + model.transition(u), relation.permute(0, 2, 3, 1), projected)
    return out


class Readout(NamedTuple):
    pool: torch.Tensor
    correction: torch.Tensor
    logits: torch.Tensor


def replay(model, x, g, w, valid):
    """Apply each intervention at both passes and at each pass in isolation."""
    live = w > 0
    g = g.masked_fill(~valid[..., None], 0)
    x = x.masked_fill(~(live[:, None, :] & valid[..., None])[..., None], 0)
    z = model.edge(x) + model.graph(g).unsqueeze(2)
    first = steps(model, z, valid, live, MODES)
    phases = {"first": (first["native"], first["independent"])}
    if model.arm == "paired":
        final = first
    elif model.arm == "recycled":
        final = {"no_recycle": first["native"]}
        for key, before in first.items():
            state = z + model.recycle(model.norm(before.state))
            both = key in ("native", "independent")
            after = steps(model, state, valid, live, ("native", "independent") if both else (key,))
            final[key] = after[key]
            if key == "native":
                final["independent_last"] = after["independent"]
            if key == "independent":
                final["independent_first"] = after["native"]
        phases["last"] = final["native"], final["independent_last"]
    else:
        raise ValueError("Expected a fitted shared-ion model")
    count = live * torch.rsqrt(live.sum(-1, keepdim=True).clamp_min(1).to(w.dtype))
    weight = w * torch.rsqrt(w.square().sum(-1, keepdim=True).clamp_min(1e-16))
    scale = torch.stack((count, weight), dim=1)[:, None]
    outputs = {}
    for key, step in final.items():
        pool = (scale @ silu(step.state)).flatten(2)
        correction = model.read(torch.cat((pool, g), -1)).squeeze(-1)
        outputs[key] = Readout(pool, correction, g[..., 0] + correction)
    return phases, outputs


def power(x, valid, support=None):
    """Within-scan mean square after subtracting common candidate offsets on every axis."""
    x = x.reshape(*valid.shape, -1) if support is None else x
    keep = valid.reshape(*valid.shape, *([1] * (x.ndim - 2)))
    width = keep.sum(1, keepdim=True)
    m = x.masked_fill(~keep, 0).sum(1, keepdim=True) / width
    centered = (x - m).masked_fill(~keep, 0)
    n = valid.sum(1) * x.shape[-1]
    if support is not None:
        centered.masked_fill_(~support[:, None, :, None], 0)
        n *= support.sum(1)
    return centered.square().flatten(1).sum(1) / n.clamp_min(1)


def movement(native, trial, valid):
    """Follow the original leader and runner-up while also checking the entire winner set."""
    a, b = [s.masked_fill(~valid, -torch.inf) for s in (native, trial)]
    top, ids = a.topk(2, dim=1)
    leader, second = b.gather(1, ids).unbind(1)
    gap = top[:, 0] - top[:, 1]
    best = b.amax(1)
    return {
        "gap": gap,
        "shift": (leader - second - gap).abs(),
        "changed": ((a == top[:, :1]) != (b == best[:, None])).any(1),
        "strict": (gap > TOL) & (best - leader > TOL),
    }


@torch.no_grad()
def trace(models, args):
    x, g, w, valid = args
    raw = g[..., 0].masked_fill(~valid, -torch.inf)
    local = models["local"](*args).masked_fill(~valid, 0)
    metrics = {"raw_gap": -raw.topk(2, dim=1).values.diff(dim=1).squeeze(1)}
    for arm in ARMS:
        model = models[arm]
        phases, paths = replay(model, *args)
        actual = model(*args)
        base = paths["native"]
        torch.testing.assert_close(actual, base.logits.masked_fill(~valid, -torch.inf), atol=TOL, rtol=0)
        metrics[f"{arm}.error"] = (actual - base.logits).masked_fill(~valid, 0).abs().amax(1)
        for stage, (full, independent) in phases.items():
            for channel, support in (("relation", valid), ("projected", w > 0)):
                a, b = getattr(full, channel), getattr(independent, channel)
                key = f"{arm}.{stage}.{channel}"
                metrics[key] = power(a, valid, support)
                metrics[key + ".cov"] = power(a - b, valid, support)
        for field, value in base._asdict().items():
            metrics[f"{arm}.{field}"] = power(value, valid)
        for key, result in paths.items():
            if key != "native":
                metrics[f"{arm}.{key}.pool"] = power(base.pool - result.pool, valid)
        trials = {k: row.logits for k, row in paths.items() if k != "native"}
        for key, trial in (trials | {"trained_local": local}).items():
            name = f"{arm}.{key}"
            metrics[name] = power(trial - base.logits, valid)
            metrics.update({f"{name}.{k}": v for k, v in movement(base.logits, trial, valid).items()})
    return metrics


def summarize(values, keep):
    data = {k: v[keep] for k, v in values.items()}

    def rms(key):
        return float(np.sqrt(data[key].mean()))

    def ratio(a, b):
        return rms(a) / rms(b) if rms(b) else None

    def quantiles(a):
        return np.quantile(a, [0.5, 0.9]).tolist() if len(a) else None

    report = dict(scans=int(keep.sum()), raw_gap=quantiles(data["raw_gap"]))
    if not keep.any():
        return report
    for arm in ARMS:
        paths, activation = {}, {}
        for stage in ("first", "last") if arm == "recycled" else ("first",):
            for channel in ("relation", "projected"):
                key = f"{arm}.{stage}.{channel}"
                activation[f"{stage}.{channel}"] = dict(
                    rms=rms(key), cov_rms=rms(key + ".cov"), ratio=ratio(key + ".cov", key)
                )
        modes = (*MODES[1:], "trained_local", *(EXTRA if arm == "recycled" else ()))
        for mode in modes:
            name = f"{arm}.{mode}"
            gap, shift = data[name + ".gap"], data[name + ".shift"]
            use = gap > TOL
            effects = dict(
                logit_rms=rms(name),
                relative_to_logits=ratio(name, f"{arm}.logits"),
                relative_to_correction=ratio(name, f"{arm}.correction"),
                absolute_margin_shift=quantiles(shift),
                shift_over_gap=quantiles(shift[use] / gap[use]),
                reaches_gap=int((use & (shift >= gap)).sum()),
                changed_winner_sets=int(data[name + ".changed"].sum()),
                strict_flips=int(data[name + ".strict"].sum()),
            )
            if mode != "trained_local":
                effects.update(
                    pool_rms=rms(name + ".pool"), relative_to_pool=ratio(name + ".pool", arm + ".pool")
                )
            paths[mode] = effects
        report[arm] = dict(
            error=float(data[arm + ".error"].max()),
            gap=quantiles(gap),
            unresolved_leaders=int((~use).sum()),
            activation=activation,
            correction_rms=rms(arm + ".correction"),
            logit_rms=rms(arm + ".logits"),
            paths=paths,
        )
    return report


def analyze():
    models = relation_fit.load(FIT, "cpu")
    data, subset = sample(provenance.load("fit", relation_fit.GRID_SHA))
    rows = defaultdict(list)
    for b in train.prepare(data, "cpu", training=False):
        limit = max(1, 8192 // (b.x.shape[1] * b.x.shape[2]))
        for start in range(0, len(b.slots), limit):
            take = slice(start, start + limit)
            args = b.x[take].double(), b.g[take].double(), b.w[take].double(), b.valid[take]
            for key, x in trace(models, args).items():
                rows[key].append(x.numpy())
    values = {k: np.concatenate(v) for k, v in rows.items()}
    if any(v.shape != (1024,) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Incomplete mechanism probe")
    return dict(
        source=train.sha(__file__),
        role="fit",
        allow_promotion=False,
        fit=FIT,
        grid=relation_fit.GRID_SHA,
        sampled_indices=subset,
        slots=len(data["global"]),
        ions=len(data["obs"]),
        quantiles=[0.5, 0.9],
        parameters=parameters(models),
        all=summarize(values, np.ones(1024, bool)),
        ambiguous=summarize(values, values["raw_gap"] <= 1),
    )


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(grant())
    with Scope() as scope:
        result = analyze()
    result.update(usage=process(), scope=scope.report())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(OUTPUT, train.sha(OUTPUT), result["usage"], result["scope"])
