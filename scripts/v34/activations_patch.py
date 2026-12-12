"""Locate how structural contrasts move the frozen reader through two attention blocks."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_judge_forward as control
from scripts.v34 import activations as probes
from scripts.v34 import activations_read as replay
from scripts.v34 import fit_response as fit

PRIOR = "03cfb123a0ce8bc6539d9ce67959566500157938e950d39975969161870344b0"
OUT = replay.OUT.with_name("patch.json")
# Bit i toggles the same route in both exchange blocks to its attenuated state.
ROUTES = ("local", "routing", "values")


def capture(model, inputs):
    """Record Q,K,V before any interventions, in native scan and candidate order."""
    states = []

    def save(_layer, _args, out):
        states.append(out.split([2 * out.size(-1) // 3, out.size(-1) // 3], dim=-1))

    with ExitStack() as scope:
        for block in model.exchange:
            scope.enter_context(block.qkv.register_forward_hook(save))
        result = model(*inputs).margin
    return result, states


def patch(model, inputs, routing, values):
    """Clamp both layers. The later layer must not recompute routes from hybrid states."""
    with ExitStack() as scope:
        for block, (qk, _), (_, v) in zip(model.exchange, routing, values, strict=True):
            fixed = torch.cat((qk, v), -1)
            scope.enter_context(
                block.qkv.register_forward_hook(lambda _layer, _args, _out, state=fixed: state)
            )
        return model(*inputs).margin


def factorial(full, donors, inputs, check=False):
    anchor, base = capture(full, inputs)
    result = {"cpu": anchor}
    if check:
        torch.testing.assert_close(patch(full, inputs, base, base), anchor, atol=0, rtol=0)
    for name, altered in donors.items():
        changed, donor = capture(altered, inputs)
        if check:
            torch.testing.assert_close(patch(altered, inputs, donor, donor), changed, atol=0, rtol=0)
        table = [anchor]
        for code in range(1, 7):
            model = altered if code & 1 else full
            qk = donor if code & 2 else base
            v = donor if code & 4 else base
            table.append(patch(model, inputs, qk, v))
        table.append(changed)
        result[name] = torch.stack(table)
    return result


def allocate(table):
    """Three exact factorial Shapley effects, including all interaction terms."""
    require(len(table) == 8, "three-factor table required")
    out = {}
    for i, name in enumerate(ROUTES):
        bit = 1 << i
        out[name] = sum(
            (table[k | bit] - table[k]) * (1 / 3 if k.bit_count() != 1 else 1 / 6)
            for k in range(8)
            if not k & bit
        )
    np.testing.assert_allclose(sum(out.values()), table[-1] - table[0], rtol=1e-10, atol=1e-10)
    return out


def explain(table):
    """A signed share is the inner product with total change divided by its energy."""
    result = {}
    for name, series in (
        ("margin", table),
        ("offset", table.mean(-1)),
        ("response", (table[..., 0] - table[..., 1]) / 2),
    ):
        effects = allocate(series)
        delta = series[-1] - series[0]
        denom = np.square(delta).mean()
        require(denom > 0, "no perturbation energy")
        result[name] = {
            "rms": float(np.sqrt(denom)),
            "share": {route: float((e * delta).mean() / denom) for route, e in effects.items()},
            "route_rms": {route: float(np.sqrt((e**2).mean())) for route, e in effects.items()},
        }
    metrics = [replay.read(row) for row in table]
    for metric in ("single", "both", "exchange", "repeated"):
        scores = np.array([m[metric].mean() for m in metrics], dtype=float)
        result[metric] = {k: float(v) for k, v in allocate(scores).items()}
    return result


def gather(blocks, off, query, ids):
    """Gather only close pairs in original s,t order. Each scan is a separate batch row."""
    scans = (torch.as_tensor(ids)[:, None] * 2 + torch.arange(2)).flatten()
    index, valid = fit.positions(off, scans)
    features = [fit.standardize(x[index], mu, scale).bfloat16() for x, mu, scale in blocks]
    return torch.cat(features, -1).float(), query[index].bfloat16().float(), valid


@torch.inference_mode()
def run():
    prior = json.loads(checked(replay.OUT, PRIOR).read_bytes())
    for mod in (probes, replay):
        path = Path(mod.__file__)
        checked(path, prior["sources"][path.name])
    reader, off, query, blocks, held, near, raw = replay.load()
    donors = {
        name: probes.ablate(reader, probes.GROUPS["nonphysical"], f)
        for name, f in (("half", 0.5), ("zero", 1.0))
    }
    indices = np.flatnonzero(near)
    parts = {name: [] for name in donors}
    for start in range(0, len(indices), replay.BLOCK):
        batch = indices[start : start + replay.BLOCK]
        inputs = gather(blocks, off, query, batch)
        table = factorial(reader, donors, inputs, check=start == 0)
        for name in donors:
            parts[name].append(table[name].view(8, -1, 2).numpy())
    grids = {name: np.concatenate(seq, axis=1).astype(float) for name, seq in parts.items()}
    cpu = grids["half"][0]
    tape, _, masks, _, signatures = control.load()
    require(signatures == prior["signatures"], "different input receipts")
    held_close = held[near]
    np.testing.assert_array_equal(near[held], masks["near"])
    np.testing.assert_array_equal(raw[near][held_close], tape["ll_fwd"][masks["near"]])
    np.testing.assert_array_equal(np.sign(cpu[held_close]), np.sign(tape["full"][masks["near"]]))
    output = dict(prior=PRIOR, source=fit.digest(__file__), groups={})
    for group, mask in (("near", held_close), ("fit_near", ~held_close)):
        values = {"folda": raw[near][mask], "cpu": cpu[mask]}
        effects = {}
        for name, table in grids.items():
            effects[name] = explain(table[:, mask])
            for code in range(1, 8):
                suffix = "_".join(route for i, route in enumerate(ROUTES) if code & (1 << i))
                values[f"{name}_{suffix}"] = table[code, mask]
        rows = replay.report_group(values)
        for source, ref in (
            ("cpu", "cpu"),
            ("half_local_routing_values", "half_nonphysical"),
            ("zero_local_routing_values", "nonphysical"),
        ):
            for metric in ("single", "exchange", "both", "repeated"):
                require(rows[source][metric] == prior["groups"][group][ref][metric], "changed intervention")
        output["groups"][group] = dict(effects=effects, rows=rows)
    return output


if __name__ == "__main__":
    require(not OUT.exists(), "already issued")
    torch.set_num_threads(grant())
    with Scope() as scope:
        output = run()
    output.update(scope=scope.report(), usage=process())
    blob = json.dumps(output, allow_nan=False, indent=2)
    with OUT.open("x") as file:
        file.write(blob)
    print(fit.digest(OUT), output["usage"], output["scope"])
