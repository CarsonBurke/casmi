"""Authenticate raw FIT + B4 placement, schedule on physical owners only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    cross_formula_fit as cross,
)
from scripts.discovery import (
    deployment_mix_plan as mix,
)
from scripts.discovery import (
    deployment_repeat as repeat,
)
from scripts.discovery import (
    fit_routes_table,
    fit_routes_target,
    fit_routes_two,
    path_archive,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import (
    trajectory_site_hybrid_build as build,
)
from scripts.discovery.refit_model_data import require

PIN = "8fcdc44562175476507d8c9b42d7def72d2b64bbe1389a654bac2fdf62ef81cb"


def manifest():
    return path_archive._receipt(build.ROOT, PIN, build.binding())


def policy():
    return dict(
        **repeat.POLICY,
        role=mix.path.source.ROLE,
        paths=cross.PATHS,
        menu=cross.MENU,
        target=cross.TARGET,
        receipt=repeat.PATH,
        labels=repeat.LABELS,
        chemistry=PIN,
    )


@dataclass(frozen=True, slots=True)
class Prepared:
    inputs: tuple
    slots: mix.Layout
    plan: mix.mixing.Plan
    targets: np.ndarray
    groups: np.ndarray
    addressing: tuple
    proof: dict


def routes(v, b):
    """Append one real carrier row per selected B4 owner to the raw FIT router."""
    first, n, back = fit_routes_table.addresses(v)
    starts = np.r_[first, len(v.index) + np.arange(len(b), dtype=np.int32)]
    length = np.r_[n, np.ones(len(b), np.int32)]
    identity = np.where(b != 0, np.arange(b.shape[1], dtype=np.int32), np.int32(-1))
    return starts, length, np.vstack((back, identity))


def _left():
    x = fit_routes_two.archive(cross.PATHS)
    left = SimpleNamespace(
        bridge=x.bridge, sites=x.sites.unique, two=x.paths, offsets=x.offsets, owners=x.bridge.source.owners
    )
    labels = fit_routes_target.load(cross.TARGET)
    require(
        labels.menu == cross.MENU == x.proof["menu"] == x.offsets.menu
        and x.proof["paths"] == cross.PATHS
        and x.proof["role"] == "fit"
        and len(labels.target) == len(left.owners) == 70902
        and np.count_nonzero(labels.target < 128) == 65960,
        "different route ancestry",
    )
    return left, labels.target.astype(np.int64)


def prepare(*, epochs=4, batch=128):
    doc = manifest()
    if grant() >= 2:
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(mix.supplement, repeat.PATH, repeat.LABELS)
            left, y = _left()
            right, z = task.result()
    else:
        left, y = _left()
        right, z = mix.supplement(repeat.PATH, repeat.LABELS)
    require(
        doc["geometry"]["sid"] == [data.sha(x.bridge.sid) for x in (left, right)]
        and not np.intersect1d(left.owners, right.owners).size
        and right.menu.role == mix.path.source.ROLE
        and right.sha256 == repeat.PATH
        and len(right.owners) == 70662,
        "unbound or overlapping physical origins",
    )
    physical = left.bridge.source.index
    a = np.arange(len(left.bridge.index))
    b, _ = mix.mixing.select(right.bridge.index, z, 1.0, None, False)
    identity = right.bridge.index[b]
    starts, length, back = routes(left.bridge, identity)
    require(
        len(a) == 90896
        and len(b) == 63190
        and len(physical) == len(y)
        and int(length.sum()) == len(a) + len(b)
        and (starts[1:] == (starts[:-1] + length[:-1])).all(),
        "unexpected route exposure",
    )
    groups = np.vstack((left.bridge.source.groups, np.where(identity > 0, np.int32(0), np.int32(-1))))
    targets = np.r_[y, z[b]]
    valid = groups >= 0
    hit = targets < 128
    for field in ("joint", "transfer"):
        expected = np.vstack(
            [np.isfinite(getattr(left.offsets, field)), np.isfinite(getattr(right.offsets, field)[b])]
        )
        require(np.array_equal(valid, expected), "different physical eligibility")
    require(
        valid.any(1).all()
        and np.array_equal(valid, back >= 0)
        and valid[np.flatnonzero(hit), targets[hit]].all()
        and np.array_equal(valid[: len(y)], physical > 0),
        "invalid carrier inversion",
    )
    inputs = (left, right)
    slots = mix.layout(inputs, (a, b))
    costs = np.add.reduceat(slots.costs, starts, axis=0, dtype=np.int64)
    plan = mix.mixing.schedule(costs, len(y), np.ones(len(targets)), epochs, batch)
    count = int(length[plan.order].sum(2).max())
    require(
        np.array_equal(slots.index > 0, np.vstack((left.bridge.index > 0, identity > 0)))
        and all(
            np.array_equal(np.sort(ids[active]), np.arange(len(targets)))
            for ids, active in zip(plan.order, plan.valid, strict=True)
        ),
        "incomplete mixed pass",
    )
    proof = dict(
        **policy(),
        n=len(targets),
        virtual=len(slots.index),
        max_virtual=count,
        selected=[len(y), len(b)],
        picks=[data.sha(x) for x in slots.picks],
        ordered=[data.sha(x) for x in slots.draws],
        unique=len(slots.cut_off) - 2,
        shared=slots.repeated,
        index=data.sha(slots.index),
        groups=data.sha(groups),
        targets=data.sha(targets),
        reached=int(hit.sum()),
        order=data.sha(plan.order),
        valid=data.sha(plan.valid),
        cap=list(plan.cap),
        useful=list(plan.useful),
        events=[int(x[-1]) for x in (slots.cut_off, slots.ring_off, slots.h_off, slots.e_off)],
        epochs=epochs,
        batch=batch,
    )
    return Prepared(inputs, slots, plan, targets, groups, (starts, length, back), proof)
