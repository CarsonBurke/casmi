"""Independent-source opportunity and copy exclusions on real FIT measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import metric, usage
from casmi.inverse import analog_memory_exact as exact
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import counterjoin_vocab, fit_projection, rel_oof, round_grade
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_analog_memory_20261212")
METHODS = ("entropy", "fragment", "mean_entropy", "same_adduct", "coverage")


def issued(groups, starts, sources):
    marked = np.minimum.reduceat(sources, starts[:-1])
    qs = np.flatnonzero(marked != np.maximum.reduceat(sources, starts[:-1]))
    counts = np.bincount(groups)
    ptr = np.r_[0, counts.cumsum()]
    length = counts[groups[qs]]
    offsets = np.r_[0, length.cumsum()]
    rows = np.repeat(qs, length)
    cells = np.arange(len(rows)) + np.repeat(ptr[groups[qs]] - offsets[:-1], length)
    refs = np.argsort(groups, kind="stable")[cells]
    require(np.array_equal(groups[rows], groups[refs]), "changed composition")
    return qs, marked[qs], offsets, rows, refs


def score(profile):
    owners, _ = inputs.groups()
    meta = inputs.metadata("fit")
    raw = inputs.Raw.from_role("fit", owners)
    names, src = np.unique(meta["lib"].to_numpy().astype(str), return_inverse=True)
    require(names[0] == "enveda-180", "changed primary source")
    adduct = np.unique(meta["adduct"].to_numpy().astype(str), return_inverse=True)[1]
    groups = np.frombuffer(counterjoin_vocab.column("groups"), "<i8")
    qs, held, offsets, rows, refs = issued(groups, raw.starts, src)
    require(len(qs) == 4253 and len(groups) == len(owners), "unrecognized physical population")
    full = len(refs)
    if profile:
        q = np.argsort(np.diff(offsets), kind="stable")[np.linspace(0, len(qs) - 1, 512).round().astype(int)]
        keep = np.repeat(np.isin(np.arange(len(qs)), q), np.diff(offsets))
        rows, refs = rows[keep], refs[keep]
    selected = np.repeat(np.isin(np.arange(len(owners)), refs), np.diff(raw.starts))
    start = perf_counter()
    prepared = exact.prepare(raw, selected)
    middle = perf_counter()
    held_by_owner = np.full(len(owners), -1, np.int64)
    held_by_owner[qs] = held
    x = exact.source_pairs(prepared, src, adduct, raw.negative, raw.starts, rows, held_by_owner[rows], refs)
    stop = perf_counter()
    stats = dict(
        total_pairs=full,
        actual_pairs=len(refs),
        prepared=int(selected.sum()),
        comparisons=int(x[:, 6].sum()),
        centroid_s=middle - start,
        comparison_s=stop - middle,
        mirror_slots=int(x[:, 5].sum()),
    )
    print(stats, flush=True)
    if profile:
        return None
    require(
        np.isfinite(x).all() and (x >= 0).all() and (x[:, 1:5] < 0.95 + 1e-12).all() and len(x) == full,
        "invalid exact result",
    )
    return (names, qs, held, offsets, refs, x, stats)


def credits(qs, offsets, refs, values):
    live = values[:, 0] > 0
    windows = np.repeat(np.arange(len(qs)), np.diff(offsets))
    answers = np.flatnonzero(refs == qs[windows])
    require(np.array_equal(windows[answers], np.arange(len(qs))), "missing or duplicated reference")
    present = live[answers]
    count = np.add.reduceat(live.astype(int), offsets[:-1])
    scores = np.column_stack((values[:, 1:5], np.ones(len(values))))
    above, tied = metric.place(scores, scores[answers][windows])
    higher = np.add.reduceat((above & live[:, None]).astype(int), offsets[:-1])
    equal = np.maximum(0, np.add.reduceat((tied & live[:, None]).astype(int), offsets[:-1]) - 1)
    rr = metric.expected_rr(higher, equal) * present[:, None]
    first = (higher == 0) * present[:, None] / (equal + 1)
    return present, count, np.stack((rr, first), -1)


def judge(pin):
    path = ROOT / "cross.npz"
    require(data.digest(path) == pin and not path.is_symlink(), "wrong exact tape")
    with np.load(path, allow_pickle=False) as a:
        names, qs, held, offsets, refs, values = (
            a[key] for key in ("names", "qs", "held", "offsets", "refs", "values")
        )
    present, count, out = credits(qs, offsets, refs, values)
    plan = rel_oof._plan()
    axis = plan._a
    family = axis.family[axis.assignment[axis.family] != 0][qs]
    masks = dict(
        all=np.ones(len(qs), bool),
        visible=present,
        visible_rivals=present & (count > 1),
        rivals=count > 1,
        single=count == 1,
        tims=held == 0,
        other=held != 0,
    )
    result = {}
    for name, mask in masks.items():
        if mask.sum() < 2:
            continue
        rows = out[mask]
        basis = rows[:, -1:]
        delta = rows[:, :-1] - basis
        _, sim = round_grade.intervals(family[mask], delta)
        result[name] = dict(
            count=int(mask.sum()),
            visible=int(present[mask].sum()),
            families=len(np.unique(family[mask])),
            methods=dict(zip(METHODS, rows.mean(0).tolist(), strict=True)),
            vs_coverage=sim.tolist(),
        )
    return dict(
        tape=pin,
        judge=data.digest(__file__),
        axes=["rr25", "first"],
        held=dict(zip(names.tolist(), np.bincount(held, minlength=len(names)).tolist(), strict=True)),
        result=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("profile", "issue", "judge"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.kind == "judge":
            report = judge(args.pin)
            print(report["result"]["all"], report["result"].get("visible_rivals", {}), flush=True)
            filename = "cross-grade.json"
        else:
            a = score(args.kind == "profile")
            if a is None:
                print(scope.report(), usage.process())
                return
            names, qs, held, offsets, refs, x, stats = a
            ROOT.mkdir(exist_ok=True)
            path = ROOT / "cross.npz"
            with path.open("xb") as f:
                np.savez(f, names=names, qs=qs, held=held, offsets=offsets, refs=refs, values=x)
            report = dict(
                schema="casmi.analog.acquisition.v1",
                fit=fit_projection.RECEIPT_SHA,
                stats=stats,
                issuer=data.digest(__file__),
                reader=data.digest(exact.__file__),
                source=data.digest(inputs.__file__),
                matcher=data.digest(exact.reference.__file__),
                tape=data.digest(path),
                allow_promotion=False,
            )
            filename = "cross.json"
            print("Tape", report["tape"], flush=True)
    report.update(scope=scope.report(), process=usage.process())
    print(usage.process(), report["scope"])
    with (ROOT / filename).open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
