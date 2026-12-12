"""Instrument signed recurrent matches and cost a native projection on raw FIT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import recurrence_routes as model
from scripts.discovery import recurrence_routes_inputs as inputs
from scripts.discovery import recurrence_routes_match as match
from scripts.discovery.refit_model_data import require

profile = model.audit
ROOT = Path("data/tmp/discovery_recurrence_routes_20261212")


def stats(q, c, off, events):
    idx = np.repeat(np.arange(len(off) - 1, dtype=np.uint64), np.diff(off))
    groups = events[:, 0].astype(np.uint64) + 256 * events[:, 1].astype(np.uint64)
    keys = ((idx << 16) + groups) * 4 + (events[:, 5] & 3)
    v, length = np.unique(keys, return_counts=True)
    any_window = np.bincount((v & 3).astype(np.int32), minlength=3)
    projected = events[:, 7].astype(np.int32) + ((events[:, 5].astype(np.int32) & 192) << 2)
    return dict(
        owners=int(q),
        components=int(c.axis[-1]),
        max_component=int(np.diff(c.axis).max()),
        max_degree=int(np.diff(c.starts).max(initial=0)),
        omitted=int(c.omitted),
        excluded=int(c.excluded),
        members=len(c.marks),
        events=len(events),
        two=int((events[:, 2] >= 128).sum()),
        windows=np.bincount(events[:, 5] & 3, minlength=3).tolist(),
        memberships=any_window.tolist(),
        projected=int(projected.sum()),
        multi=int((projected > 2).sum()),
        max_slot=int(np.diff(off).max(initial=0)),
        max_alternatives=int(length.max(initial=0)),
        raw_bytes=int(events.nbytes + off.nbytes),
    )


def _ordered(x):
    a = x.copy().view(f"V{x.shape[1]}").ravel()
    return np.sort(a)


def compare(rows, a, b):
    live = np.flatnonzero(np.diff(a[0]) != np.diff(b[0]))
    if len(live):
        pos = live[0]
        extract = [x[1][x[0][pos] : x[0][pos + 1]] for x in (a, b)]
        raise ValueError("different event count", rows[pos // 128], pos % 128, len(live), str(extract)[:600])
    nontrivial = np.flatnonzero(np.diff(a[0]) > 0)
    # Canonicalize molecule-local order only. Exact byte identity includes
    # the best supporting acquisition and its residuals.
    for pos in nontrivial:
        start, end = a[0][pos : pos + 2]
        x = a[1][start:end]
        y = b[1][start:end]
        if not np.array_equal(x, y) and not np.array_equal(_ordered(x), _ordered(y)):
            raise ValueError("changed event payload", rows[pos // 128], pos % 128, str((x, y))[:600])


def raw(role):
    t = perf_counter()
    v = profile.resolve.load(role)["products"]
    two = profile.dual.load(role, "products", bridge=v)
    inc = profile.pages.load(role, v, two)
    x, batch, owners = profile.prior.observations.observed(role)
    require(np.array_equal(owners, v.source.owners), "different archive")
    carriers = profile.prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    data = model.components(x, batch, carriers)
    source = match.profiles(v, batch, x, carriers)
    measurements = np.zeros((len(batch.mz), 5))
    measurements[:, 4] = np.repeat(carriers[:, 0], np.diff(x.peaks))
    archive = profile._incidence(inc.bridge, inc.two, inc.occurrences, inc.isotope, inc.channel, measurements)
    start = np.searchsorted(inc.origin, np.arange(len(v.owner) + 1))
    a = np.argsort(np.diff(data.axis)[v.owner])
    rows = np.unique(
        np.r_[
            np.arange(0, len(v.owner), max(1, len(v.owner) // 128)),
            a[-4:],
            np.flatnonzero(v.heavy.any(1))[:24],
        ]
    ).astype(np.int32)
    print("open", role, perf_counter() - t, len(rows), usage.process(), flush=True)
    certificate = model.reference(rows, start, v.index.shape[1], data.row, archive)
    t0 = perf_counter()
    actual = match.project(rows, v.index, source, data, match.geometry(v, two), match.chemistry())
    elapsed = perf_counter() - t0
    compare(rows, certificate, actual)
    counts = stats(len(owners), data, *actual)
    counts.update(sample=len(rows), virtual=len(v.owner), direct_s=elapsed, time=perf_counter() - t)
    print(role, counts, usage.process(), flush=True)
    return counts


def fit():
    t = perf_counter()
    archive = inputs.fit()
    print("fit authenticated", perf_counter() - t, usage.process(), flush=True)
    v, x, batch, take = inputs.sample(archive)
    carriers = profile.prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    data = model.components(x, batch, carriers)
    source = match.profiles(v, batch, x, carriers)
    rows = np.arange(len(take), dtype=np.int32)
    start = perf_counter()
    table = match.chemistry()
    # One compiled type for the production call. Separate its first rows.
    first = min(20, len(rows))
    results = [match.project(rows[:first], v.index, source, data, archive.geometry, table)]
    middle = perf_counter()
    results.append(match.project(rows[first:], v.index, source, data, archive.geometry, table))
    end = perf_counter()
    off = np.r_[results[0][0], results[1][0][1:] + len(results[0][1])]
    events = np.concatenate([r[1] for r in results])
    counts = stats(len(batch.owners), data, off, events)
    counts.update(
        virtual=len(rows),
        placements=int(np.count_nonzero(v.index)),
        warm=first,
        warm_s=middle - start,
        direct_s=end - middle,
        time=end - t,
    )
    print("fit", counts, usage.process(), flush=True)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-only", action="store_true")
    fit_only = parser.parse_args().fit_only
    with usage.Scope() as scope:
        summary = {} if fit_only else {role: raw(role) for role in ("history", "prospective")}
        summary["fit"] = fit()
    doc = dict(results=summary, usage=usage.process(), scope=scope.report())
    with (ROOT / "profile.json").open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(doc["scope"], flush=True)
