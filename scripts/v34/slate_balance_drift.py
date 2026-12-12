"""Account for full-slate context effects on fixed X−Y nominations. No grade access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as base
from scripts.v33 import response_balance as rb
from scripts.v34 import slate_balance as sb
from scripts.v34 import slate_balance_fit as fit
from scripts.v34 import slate_inputs, slate_physics

TRANSFER = "af5df12bf4fdd5e5ba6efbdc6bd39d96e1a1d4f978e64d8832e61752f0139508"
EPS = 1e-10


def groups(names):
    def category(name):
        if name in ("raw", "obs", "unmatched", "smooth"):
            return "global"
        if name.startswith("evidence."):
            return "evidence"
        if name.endswith((".cos", ".cos_sqrt")):
            return "cosine"
        if name.startswith("conditional.unique."):
            return "unique"
        if name.startswith("conditional.shared."):
            return "shared"
        raise ValueError(f"unknown coordinate: {name}")

    return np.asarray([category(k) for k in names])


def drift(old, full, terms):
    """Split the squared shift by signed inner product, allowing cancellations."""
    require(
        old.shape == full.shape
        and old.ndim == 1
        and np.isfinite(old).all()
        and np.isfinite(full).all()
        and all(v.shape == old.shape for v in terms.values())
        and np.allclose(sum(terms.values()), full - old, atol=EPS, rtol=0),
        "drift attribution does not close",
    )
    delta = full - old
    energy = delta @ delta
    ties = (abs(old) <= EPS) | (abs(full) <= EPS)
    return dict(
        count=len(old),
        ties=int(ties.sum()),
        tied_old=int((abs(old) <= EPS).sum()),
        tied_full=int((abs(full) <= EPS).sum()),
        reversed=int(((old * full < 0) & ~ties).sum()),
        changed=int((np.abs(delta) > EPS).sum()),
        max_change=float(np.max(abs(delta))),
        rms_change=float(np.sqrt(energy / len(old))),
        rms_old=float(np.sqrt(np.mean(old**2))),
        share={k: float(v @ delta / energy) for k, v in terms.items()} if energy > EPS**2 else None,
    )


def compare(old, full, terms, empty, off):
    """Match historical zero votes, including all-empty duels, for both readers."""
    lengths = np.diff(off)
    require(
        off[0] == 0
        and off[-1] == len(old)
        and (lengths > 0).all()
        and empty.dtype == np.bool_
        and empty.shape == old.shape
        and np.all(old[empty] == 0),
        "wrong nomination layout",
    )
    full = np.where(empty, 0, full)
    terms = {k: np.where(empty, 0, v) for k, v in terms.items()}

    def mean(a):
        return np.add.reduceat(a, off[:-1]) / lengths

    return dict(
        votes=drift(old, full, terms),
        duels=drift(mean(old), mean(full), {k: mean(v) for k, v in terms.items()}),
    )


def run(scores_sha):
    current = slate_physics.receipt(fit.ROOT, scores_sha)
    model = slate_physics.receipt(sb.MODEL, current["model"])
    projection = slate_physics.receipt(slate_inputs.ROOT, sb.PROJECTION)
    old = slate_physics.receipt(rb.ROOT, TRANSFER)
    prior = slate_physics.receipt(slate_inputs.TRANSFER, slate_inputs.TRANSFER_SHA)
    calibration = json.loads(checked(fit.ROOT / "temperature.json", sb.TEMPERATURE).read_bytes())
    require(
        current["projection"] == model["projection"] == sb.PROJECTION
        and current["frozen"] == old["frozen"] == fit.FROZEN
        and current["temperature"] == sb.TEMPERATURE
        and current["multiplier"] == calibration["multiplier"]
        and old["adapter"] == slate_inputs.TRANSFER_SHA
        and old["transfer_physics"] == rb.PHYSICAL_SHA,
        "different evidence or model",
    )
    keys = ("scan_ids", "rows", "off", "reuse")
    axes = sb.load_arrays(slate_inputs.ROOT, projection, *(k + ".npy" for k in keys))
    original = slate_physics.archive()
    _, pos = slate_physics.plan(dict(zip(keys, axes, strict=True)), original)
    (bounds,) = sb.load_arrays(slate_inputs.TRANSFER, prior, "duel_off.npy")
    raw, basis = sb.load_arrays(sb.MODEL, model, "forward.npy", "basis.npy")
    issuer, beta = fit.frozen()
    control = json.loads(checked(base.MODEL, rb.CONTROL_SHA).read_bytes())
    empty = np.diff(original["off"]) == 0
    require(
        pos.shape == (9212, 2) and len(bounds) == 3500 and empty.sum() == 99,
        "wrong nomination count",
    )
    names, x, _, _ = base.extract(original["obs"], original["global"], original["off"], np.arange(len(pos)))
    reference, direct = rb.design(control, names, x)
    raw_old = reference["raw"]
    raw_new = raw[pos[:, 0]] - raw[pos[:, 1]]
    full = basis[pos[:, 0]] - basis[pos[:, 1]]
    channels = groups(issuer.names)
    results = {}
    weights = dict(raw=np.zeros_like(beta), conditional=issuer.beta, balance=beta)
    with np.load(checked(rb.ROOT / "transfer.npz", old["transfer"]["sha256"]), allow_pickle=False) as tape:
        for arm, b in weights.items():
            scale = current["multiplier"] if arm == "balance" else 1.0
            previous = tape[arm]
            require(
                np.allclose(np.where(empty, 0.0, raw_old + direct @ b), previous, atol=EPS, rtol=0),
                f"{arm} transfer replay changed",
            )
            pieces = (full - direct) * b * scale
            terms = {k: pieces[:, channels == k].sum(axis=1) for k in np.unique(channels)}
            terms["global"] += scale * (raw_new - raw_old)
            results[arm] = compare(previous * scale, (raw_new + full @ b) * scale, terms, empty, bounds)
    require(results["raw"]["votes"]["changed"] == 0, "raw difference changed across support")
    return dict(
        code=base.digest(Path(__file__)),
        scores=scores_sha,
        reference=TRANSFER,
        empty=int(empty.sum()),
        results=results,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-sha", required=True)
    args = parser.parse_args()
    with Scope() as scope:
        result = run(args.scores_sha)
    result.update(usage=process(), scope=scope.report())
    path = fit.ROOT / "drift.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"sha": base.digest(path), **result}))
