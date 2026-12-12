"""Freeze unmodified 39963 prices, counters and all decisions before the judge."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.inverse import selection_work as work
from scripts.discovery import selection_depth_score as scores
from scripts.discovery.refit_model_data import digest, require, sha

inputs = scores.inputs
plan = inputs.plan
budget = plan.budget
ROOT = plan.ROOT / "issue"
PIN = "7aa6d1f57608f6f2fb07f68cedb3829c2bfabf2c1264cacff8108ebd97fa1467"
MODES = (*budget.MODES, *(k + "_work" for k in budget.MODES[1:]))
PAIRS = tuple((k, "fixed") for k in MODES[1:]) + tuple(
    ("value" + suffix, k + suffix) for suffix in ("", "_work") for k in budget.MODES[1:-1]
)
BOXES = (0.001, 0.01)


def binding():
    return dict(
        schema="casmi.depth.issue1",
        issuer=digest(__file__),
        reader=scores.binding(),
        pin=PIN,
        modes=list(MODES),
        comparisons=[list(k) for k in PAIRS],
        sensitivity=list(BOXES),
        helpers={m.__name__: digest(m.__file__) for m in (scores, work)},
        allow_promotion=False,
    )


def compose(menus, layout, owner, slot, out, source):
    q, p, s = inputs.mapping(layout, menus)
    require(
        np.array_equal(q, owner)
        and np.array_equal(p, slot)
        and np.array_equal(s, source)
        and out.dtype == np.float32
        and out.shape == slot.shape
        and np.isfinite(out).all()
        and not out[slot < 0].any(),
        "changed physical issue",
    )
    i, j = np.nonzero(slot >= 0)
    fresh = source[slot[i, j]] < 0
    dest = slot[i[fresh], j[fresh]]
    require(np.array_equal(dest, np.flatnonzero(source < 0)), "missing or repeated response")
    result = np.full(len(source), np.nan, np.float32)
    result[dest] = out[i[fresh], j[fresh]]
    start = 0
    for role in plan.ROLES:
        menu = layout[role]
        choices = source[start : start + len(menu.sid)]
        loc = np.repeat(np.arange(len(menu.offset) - 1), np.diff(menu.offset))
        previous = np.hstack([menus[role][k][1] for k in ("products", "full")])
        keep = np.flatnonzero(choices >= 0)
        result[start + keep] = previous[loc[keep], choices[keep]]
        idx = np.flatnonzero((choices >= 0) & (choices < inputs.WIDTH))
        valid = menus[role]["products"][0].valid
        require(
            np.array_equal(result[start + idx], previous[:, : inputs.WIDTH][valid]),
            "changed original products responses",
        )
        start += len(choices)
    require(np.isfinite(result).all(), "incomplete price restoration")
    return result


def scheduling(m, owner, pos, cost, profile, depth, *, pilot):
    """Exact carrier counts; capacities estimated under the signed balanced scheduler."""
    stages = []
    total = np.zeros(4, np.int64)
    measured = np.zeros(4, np.int64)
    virtual = physical = 0
    paths = scores.path_reader_fit
    for lower, upper, width in (
        [(0, budget.PAID, 32), (budget.PAID, len(pos), 128)] if pilot else [(0, len(pos), 128)]
    ):
        use = np.flatnonzero((pos >= lower) & (pos < upper) & (pos < depth[owner]))
        nrow = int(np.sum((depth == 0) & (lower == 0)))
        # Split in owner position order. Each raw row is split again by its
        # carrier, preserving one empty row where the original API has one.
        block = (pos[use] - lower) // width
        row = owner[use]
        channel = profile[use]
        seq = np.lexsort((channel, block, row))
        split = (np.diff(row[seq]) != 0) | (np.diff(block[seq]) != 0) | (np.diff(channel[seq]) != 0)
        start = np.r_[0, np.flatnonzero(split) + 1]
        records = np.add.reduceat(cost[use[seq]], start, axis=0, dtype=np.int64)
        assigned = row[seq[start]]
        if nrow:
            ix = np.r_[assigned, np.flatnonzero(depth == 0)]
            records = np.vstack((records, np.zeros((nrow, 4), np.int64)))[np.argsort(ix, kind="stable")]
        require(np.array_equal(records.sum(0), cost[use].sum(0)), "lost physical work")
        _, _, capacity = paths.budget(records[:, :2], records[:, 2:], 1)
        batches = (len(records) + paths.BATCH - 1) // paths.BATCH
        total += np.asarray(capacity) * batches
        measured += records.sum(0)
        physical += batches * paths.BATCH * width
        virtual += len(records)
        stages.append(
            dict(width=width, virtual=len(records), batch=batches, capacity=list(capacity), live=len(use))
        )
    require(np.array_equal(measured, cost[pos < depth[owner]].sum(0)), "incomplete schedule")
    return dict(virtual=virtual, padded_slots=physical, padded_events=total.tolist(), stages=stages)


def select(m, cost, profile):
    q = np.repeat(np.arange(len(m.offset) - 1), np.diff(m.offset))
    p = np.arange(len(q)) - m.offset[q]
    require(
        len(cost) == len(q) == len(profile)
        and (cost >= 0).all()
        and np.array_equal(m.lengths.max(0), np.diff(m.offset)),
        "missing accounting",
    )
    sizes = dict(zip(budget.MODES, m.lengths, strict=True))
    fixed = sizes["fixed"]
    profit = dict(
        confidence=sizes["confidence"][q] / (1.0 + p),
        coverage=np.exp(m.mass),
        static=m.static,
        value=0.5 * (m.lower + m.upper),
    )
    for k, y in profit.items():
        sizes[k + "_work"] = work.project(m.offset, fixed, sizes[k], y, cost)
    require(tuple(sizes) == MODES, "wrong allocation list")
    report = {}
    cache = {}
    for k, n in sizes.items():
        valid = p < n[q]
        units = cost[valid].sum(0)
        require(
            n.sum() == fixed.sum() and np.all(n >= np.minimum(fixed, budget.PAID)),
            "changed budget or mandatory pilot",
        )
        if k.endswith("_work"):
            require((units <= report["fixed"]["work"]).all(), "overdrawn account")
        modes = (False, True) if k == "fixed" else (k.startswith(("static", "value")),)
        diagnostics = {}
        for pilot in modes:
            key = (sha(n), pilot)
            if key not in cache:
                cache[key] = scheduling(m, q, p, cost, profile, n, pilot=pilot)
            diagnostics["two" if pilot else "one"] = cache[key]
        report[k] = dict(
            work=units.tolist(),
            live=int(n.sum()),
            new=int(np.maximum(n - fixed, 0).sum()),
            restored=int(np.maximum(n - sizes[k.removesuffix("_work")], 0).sum()),
            schedule=diagnostics,
            forecast=float(profit["value"][valid].sum() / len(n)),
            lengths=sha(n),
        )
    return np.stack(tuple(sizes.values())), report


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    proof = binding()
    started = perf_counter()
    layout = plan.load(inputs.ORDER)
    menus = inputs.reference()
    owner, slot, out = scores.load(PIN)
    cost, profile, source = inputs.load(scores.PIN, scheduling=True)
    checks = scores.check(owner, slot, out)
    effect = compose(menus, layout, owner, slot, out, source)
    prepared = perf_counter()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        reports = {}
        begin = 0
        for role in plan.ROLES:
            m = layout[role]
            end = begin + len(m.sid)
            take = slice(begin, end)
            lengths, stats = select(m, cost[take], profile[take])
            path = stage / (role + ".npz")
            np.savez(path, lengths=lengths, source=source[take], delta=effect[take])
            reports[role] = dict(
                stats=stats,
                sha=digest(path),
                owner=m.owners,
                pos=sha(m.positions),
                scores=sha(m.scores + effect[take]),
                control=checks[role],
            )
            print(role, {k: (v["new"], v["restored"]) for k, v in stats.items()}, flush=True)
            begin = end
        require(proof == binding() and begin == len(effect), "changed release")
        doc = dict(
            binding=proof,
            reports=reports,
            load=prepared - started,
            allocation=perf_counter() - prepared,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), doc["load"], doc["allocation"], doc["usage"], doc["scope"])


def load(pin):
    receipt = ROOT / "receipt.json"
    require(receipt.absolute() == receipt.resolve() and digest(receipt) == pin, "wrong adaptive decisions")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == plan.ROLES, "wrong experiment family")
    layout = plan.load(inputs.ORDER)
    result = {}
    for role, m in layout.items():
        rep = doc["reports"][role]
        path = ROOT / (role + ".npz")
        require(not path.is_symlink() and digest(path) == rep["sha"], "changed choices")
        with np.load(path, allow_pickle=False) as f:
            d = SimpleNamespace(**{k: f[k] for k in f.files})
        require(
            d.delta.dtype == np.float32
            and m.owners == rep["owner"]
            and rep["pos"] == sha(m.positions)
            and rep["scores"] == sha(m.scores + d.delta)
            and np.array_equal(d.lengths[: len(budget.MODES)], m.lengths)
            and all(sha(n) == rep["stats"][k]["lengths"] for k, n in zip(MODES, d.lengths, strict=True)),
            "changed offers or responses",
        )
        result[role] = m, d
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
