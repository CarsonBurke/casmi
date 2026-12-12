"""Fit and seal energy response calibrations, or grade one previously sealed study."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as judge
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_model as model
from scripts.v33 import response_energies_series as pack


def sources():
    paths = [Path(x.__file__) for x in (data, model, model.pc, pack, pack.src, judge)]
    paths += [Path(__file__), Path(__file__).with_name("response_energies_projection.py")]
    return {str(p.resolve().relative_to(Path.cwd())): data.sha(p) for p in paths}


def fit(series, z, folds):
    """An owner pair has a fixed total weight regardless of the number of doses or channels."""
    require(set(folds) in ({1, 2, 3}, {1, 2, 3, 4}), "unexpected fitting folds")
    g = series.groups
    ids = g["pair"].to_numpy().astype(np.int64)
    keep = np.repeat(np.isin(g["fold"].to_numpy(), folds), 2)
    n = np.diff(series.off)
    signs = np.tile([1.0, -1.0], len(g))
    weight = np.where(g["similarity"].to_numpy() >= 0.5, 4.0, 1.0)
    grouped = np.repeat(weight / np.bincount(ids)[ids], 2)
    total = np.bincount(ids, weights=g["conditions"].to_numpy())[ids]
    expanded = np.repeat(np.repeat(weight / total, 2), n)
    require(
        np.isclose(expanded.sum(), grouped.sum())
        and np.array_equal(n[::2], n[1::2])
        and np.array_equal((series.index % 2 == 0), np.repeat(signs > 0, n)),
        "inconsistent side or pair weight",
    )
    arms = {}
    for name, select, w in (
        ("anchor", series.selected, np.repeat(np.repeat(weight, 2), n)),
        ("expanded", np.ones(len(z.scans), bool), expanded),
    ):
        mask = np.repeat(keep, n) & select
        arms[name] = model.calibrate(
            z.names[: z.scans.shape[1]], z.scans[mask], np.repeat(signs, n)[mask], w[mask]
        )
    for name, width in (("pooled", z.scans.shape[1]), ("dose", z.dose_width), ("trajectory", len(z.names))):
        arms[name] = model.calibrate(z.names[:width], z.grouped[keep, :width], signs[keep], grouped[keep])
    return arms


def issue(series, z, models, fold):
    """Emit paired margins only after scoring individual owner series independently."""
    target = series.groups["fold"].to_numpy() == fold
    target &= series.groups["selected"].to_numpy()
    query = np.repeat(target, 2)
    n = np.diff(series.off)
    take = np.repeat(query, n)
    lengths = n[query]
    starts = np.r_[0, lengths.cumsum()[:-1]]

    def pool(s):
        return np.add.reduceat(s, starts) / lengths

    out = {}
    x = z.scans[take]
    singles = {"raw": x[:, 0]}
    for name in ("anchor", "expanded"):
        singles[name] = model.predict(models[name], z.names, x)
    anchor = series.selected[take]
    require((np.add.reduceat(anchor.astype(int), starts) == 1).all(), "each evaluation requires one anchor")
    for name, score in singles.items():
        out[name] = score[anchor]
        out[("base" if name == "anchor" else name) + "_mean"] = pool(score)
    for name in ("pooled", "dose", "trajectory"):
        out[name] = model.predict(models[name], z.names, z.grouped[query])
    return series.groups.filter(target), {k: v.reshape(-1, 2) for k, v in out.items()}


def difference(y, components):
    """Mean paired difference and finite-cluster corrected linearized interval."""
    _, idx = np.unique(components, return_inverse=True)
    value = float(y.mean())
    totals = np.bincount(idx, weights=y - value)
    k = len(totals)
    ci = None
    if k > 1:
        radius = np.linalg.norm(totals) / len(y) * np.sqrt(k / (k - 1)) * t.ppf(0.975, k - 1)
        ci = [float(value - radius), float(value + radius)]
    return dict(delta=value, ci=ci, increases=int((y > 0).sum()), decreases=int((y < 0).sum()))


def report(groups, margins):
    contrasts = (
        ("anchor", "raw"),
        ("expanded", "anchor"),
        ("base_mean", "anchor"),
        ("expanded_mean", "base_mean"),
        ("pooled", "expanded_mean"),
        ("dose", "pooled"),
        ("trajectory", "dose"),
        ("trajectory", "pooled"),
        ("trajectory", "expanded_mean"),
        ("trajectory", "anchor"),
    )
    near = groups["similarity"].to_numpy() >= 0.5
    multi = groups["conditions"].to_numpy() > 1
    cells = {
        "all": np.ones(len(near), bool),
        "near": near,
        "near_multi": near & multi,
        "near_single": near & ~multi,
        "near_distinct": near & groups["distinct_mean"].to_numpy(),
        "near_stepped": near & groups["stepped"].to_numpy(),
        "near_clear": near & ~groups["guard_target"].to_numpy(),
        "multi": multi,
    }
    results = {}
    for key, mask in cells.items():
        if not mask.any():
            continue
        comp = groups["component"].to_numpy()[mask]
        metrics = {arm: judge.measures(v[mask]) for arm, v in margins.items()}
        values = {k: {m: float(v.mean()) for m, v in arm.items()} for k, arm in metrics.items()}
        deltas = {
            f"{a} - {b}": {
                metric: difference(metrics[a][metric] - metrics[b][metric], comp)
                for metric in ("single", "both", "exchange", "nll")
            }
            for a, b in contrasts
        }
        results[key] = dict(
            pairs=int(mask.sum()), components=len(np.unique(comp)), arms=values, differences=deltas
        )
    return results


def run(args):
    training = args.role == "fit"
    label = "internal" if training else "held"
    require(not (data.TARGET / f"{label}.json").exists(), "results already issued")
    if training:
        require(not data.SEAL.exists() and bool(args.held), "fit requires a new seal and held digest")
    with Scope() as scope:
        start = time.monotonic()
        table = data.cohort(args)
        series = pack.arrange(table)
        old = pack.original(table)
        new = pack.addition(args, table)
        read = time.monotonic()
        print(
            "tapes", len(old.obs), len(new.obs), "channel groups", len(series.groups), process(), flush=True
        )
        z = pack.extract(series, old, new)
        del old, new
        computed = time.monotonic()
        print("evidence", z.scans.shape, z.grouped.shape, process(), flush=True)
        if training:
            models = fit(series, z, [1, 2, 3])
            locked = fit(series, z, [1, 2, 3, 4])
        else:
            models = json.loads(data.SEAL.read_bytes())["models"]
        trained = time.monotonic()
        groups, margins = issue(series, z, models, 4 if training else 0)
        results = report(groups, margins)
        end = time.monotonic()
    metadata = dict(
        schema=data.SCHEMA,
        role=args.role,
        cohort=args.cohort,
        projection=args.projection,
        training=data.TRAINING,
        sources=sources(),
    )
    with TemporaryDirectory(dir=data.TARGET) as tmp:
        stage = Path(tmp)
        if training:
            seal = stage / data.SEAL.name
            sealed = dict(metadata, fit_folds=[1, 2, 3, 4], held=args.held, models=locked)
            seal.write_text(json.dumps(sealed, allow_nan=False, separators=(",", ":")) + "\n")
        tape = stage / f"{label}.npz"
        np.savez(tape, pair=groups["pair"].to_numpy(), **margins)
        document = stage / f"{label}.json"
        result = dict(
            metadata,
            seal=data.sha(seal) if training else args.seal,
            margins=data.sha(tape),
            evaluation_fold=4 if training else 0,
            orientation="x minus y on s, t. One independent series per column.",
            cells=results,
            fit=models if training else None,
            seconds=dict(
                read=read - start, features=computed - read, fit=trained - computed, grade=end - trained
            ),
            usage=process(),
            scope=scope.report(),
        )
        document.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        for f in ([seal] if training else []) + [tape, document]:
            os.link(f, data.TARGET / f.name)
        print(
            json.dumps(
                dict(
                    sha=data.sha(document),
                    seal=result["seal"],
                    tape=result["margins"],
                    seconds=result["seconds"],
                    usage=result["usage"],
                    near=results["near"]["pairs"],
                    single={k: round(v["single"], 5) for k, v in results["near"]["arms"].items()},
                )
            )
        )


if __name__ == "__main__":
    parser = data.arguments()
    parser.add_argument("--projection", required=True)
    parser.add_argument("--held", help="precommit held role digest from the cohort guard")
    run(parser.parse_args())
