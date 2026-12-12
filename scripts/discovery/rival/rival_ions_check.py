"""Measure label-free compression and movement on the released v8 observation axis."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from itertools import combinations_with_replacement
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.replay import require
from casmi.forward.peak_comparative import pack_bag_per_peak
from scripts.discovery import common_e, uniform_spelling
from scripts.discovery import rival_ions as ions
from scripts.v35 import common_forward

NATIVE = "fa6c32786fac5e2382060c31311d3e5e04e9f3c33f98c6a604714c54b66cace2"


def inputs():
    d, sp = common_forward.load(ions.FORWARD)
    raw = common_e.load(NATIVE)
    formula = uniform_spelling._base().formula
    return SimpleNamespace(owner=d["owner"], start=d["start"]), dict(formula=formula), raw, d, sp


def centered(values, menu):
    counts = np.bincount(menu.owner)
    return values - (np.add.reduceat(values, menu.start, axis=0) / counts[:, None])[menu.owner]


def retained(bag, sp, ids):
    """Broadcast the native query selector to all candidates using their canonical first weight."""
    per_peak = dict(
        packed_sp=sp,
        q_valid_sids=[ids],
        inst_spec=ids,
        inst_cand=np.zeros(len(ids), np.int64),
        inst_pk_off=bag.off,
        peak_w_safe=bag.obs[0, :, 4],
        peak_matched=bag.obs[0, :, 0],
        peak_explained=bag.obs[0, :, 1],
        peak_llr=bag.obs[0, :, 2],
        peak_ll=np.arange(len(bag.mz), dtype=np.float32),
    )
    result = pack_bag_per_peak(per_peak, 0, np.array([0]), np.array([0]), np.array([0.0]), max_peaks=256)
    indices = result["peak_ll"][0].astype(np.int64)
    require(
        len(indices) == min(len(bag.mz), 256) and np.unique(indices).size == len(indices), "selection drift"
    )
    keep = np.zeros(len(bag.mz), bool)
    keep[indices] = True
    return keep


def _group_contrast(p, formula):
    labels = np.unique(formula, axis=0, return_inverse=True)[1].ravel()
    known = np.flatnonzero(formula.any(axis=1))
    group = known[np.argsort(labels[known])]
    best = np.zeros(p.shape[1])
    for i in np.split(group, np.flatnonzero(np.diff(labels[group])) + 1):
        if len(i) >= 2:
            best = np.maximum(best, np.ptp(p[i], axis=0))
    return best >= 0.5


def measure(bag, keep, counts):
    w = bag.obs[:, :, 4].mean(axis=0, dtype=np.float64)
    live = (w > 0) & (bag.mz > 1) & (bag.mz < np.repeat(bag.precursor - 1.5, np.diff(bag.off)))
    p = bag.obs[:, :, 1].astype(np.float64)
    i, j = np.argsort(-bag.energy, kind="stable")[:2]
    contrast = np.ptp(p, axis=0) >= 0.5
    local = _group_contrast(p, bag.formula)
    main = abs(p[i] - p[j]) >= 0.5
    for name, mask in (("fragment", live), ("contrast", contrast), ("same", local), ("first_two", main)):
        full = mask & live
        for channel, measured in (("all", full), ("dropped", full & ~keep)):
            key = name + "_" + channel
            counts[key + "_n"] += int(measured.sum())
            counts[key + "_owners"] += int(measured.any())
            counts[key + "_w"] += float(w[measured].sum())
    counts["all"] += len(w)
    counts["kept"] += int(keep.sum())
    counts["cells"] += int(keep.sum()) * len(p)
    counts["two_scans"] += int(len(bag.adduct) > 1)
    counts["first_two_equal_formula"] += int(
        bag.formula[i].any() and np.array_equal(bag.formula[i], bag.formula[j])
    )
    if not live.any():
        return
    w2 = np.where(live, w**2, 0.0)
    w2 /= w2.sum()
    # Same list leader and same candidate-specific deficit in both reductions.
    # The pointwise comparator is free to change the alleged rival at every ion.
    losses = w2 * (1.0 - p[i]) * np.delete(p, i, axis=0)
    union = float(losses.max(axis=0).sum())
    single = float(losses.sum(axis=1).max())
    counts["per_ion"] += union
    counts["coherent"] += single
    counts["gap_gt_001"] += int(union - single > 0.01)
    counts["eligible"] += 1


def projection_error(x, y, menu):
    residual = np.empty_like(y)
    for i in range(5):
        held = menu.owner % 5 == i
        beta = np.linalg.lstsq(x[~held], y[~held], rcond=None)[0]
        residual[held] = y[held] - x[held] @ beta
    return np.mean(residual**2, axis=0) / np.mean(y**2, axis=0)


def gaps(menu, raw):
    heads = np.column_stack([raw[k] for k in ("ll_fwd", "log_L_E")])
    best = np.maximum.reduceat(heads, menu.start, axis=0)
    return 0.5 * np.arcsinh((heads - best[menu.owner]) / 5.0)


def compression(values, capped, menu, raw):
    x = centered(gaps(menu, raw), menu)
    y = centered(values, menu)
    partial = centered(capped, menu)
    variance = np.mean(y**2, axis=0)
    return {
        k: dict(sd=float(sd), scalar_residual=float(var), p256_delta=float(diff))
        for k, sd, var, diff in zip(
            ions.NAMES,
            np.sqrt(variance),
            projection_error(x, y, menu),
            np.mean((partial - y) ** 2, axis=0) / variance,
            strict=True,
        )
    }


def diagnostics(values, menu, tape, raw, d, sp):
    counts = Counter()
    capped = values.copy()
    for slot, bag in ions.bags(menu, tape, raw, d, sp):
        row = slot[0]
        ids = d["scan_ids"][d["slot_instance"][d["slot_off"][row] : d["slot_off"][row + 1]]]
        keep = retained(bag, sp, ids)
        measure(bag, keep, counts)
        if not keep.all():
            obs = bag.obs.copy()
            obs[:, ~keep, 4] = 0.0
            capped[slot] = 0.5 * np.arcsinh(ions.raw(replace(bag, obs=obs)) / ions.SCALE)
    require(counts["kept"] == 153066 and counts["cells"] == 6268106, "wrong E quota census")
    return dict(measurements=counts, compression=compression(values, capped, menu, raw))


def coherence(losses, rng, repeats=16):
    """Each column keeps its full multiset, independently assigning values to rival rows."""
    same = np.ptp(losses, axis=0) == 0
    shared = losses[0, same].sum()
    active = np.ascontiguousarray(losses[:, ~same].T)
    result = np.empty(repeats + 1)
    result[0] = losses.sum(axis=1).max()
    for i in range(1, repeats + 1):
        result[i] = shared + rng.permuted(active, axis=1).sum(axis=0).max()
    return result


def stress(values, menu, tape, raw, d, sp):
    from scipy.stats import rankdata

    gx = gaps(menu, raw)
    ranks = np.empty_like(gx)
    for a, b in zip(menu.start, np.r_[menu.start[1:], len(gx)], strict=True):
        ranks[a:b] = (rankdata(gx[a:b], axis=0) - 0.5) / (b - a)
    base = np.column_stack((gx, ranks))
    expand = np.column_stack(
        [
            np.prod(base[:, ix], axis=1)
            for degree in (1, 2, 3)
            for ix in combinations_with_replacement(range(4), degree)
        ]
    )
    err = projection_error(centered(expand, menu), centered(values, menu), menu)
    out = dict(cubic=dict(zip(ions.NAMES, err, strict=True)))
    rng = np.random.default_rng(37918)
    groups = {"all": [], "same": []}
    for _, bag in ions.bags(menu, tape, raw, d, sp):
        i = bag.energy.argmax()
        live = (bag.mz > 1) & (bag.mz < np.repeat(bag.precursor - 1.5, np.diff(bag.off)))
        w2 = live * bag.obs[:, :, 4].mean(axis=0, dtype=np.float64) ** 2
        if w2.sum() == 0:
            continue
        p = bag.obs[:, :, 1].astype(np.float64)
        losses = (w2 / w2.sum()) * (1.0 - p[i]) * p
        other = np.arange(len(p)) != i
        groups["all"].append(coherence(losses[other], rng))
        same = other & (bag.formula == bag.formula[i]).all(axis=1)
        if bag.formula[i].any() and same.sum() >= 2:
            groups["same"].append(coherence(losses[same], rng))
    for key, rows in groups.items():
        x = np.stack(rows)
        null = x[:, 1:].mean(axis=0)
        delta = x[:, 0] - x[:, 1:].mean(axis=1)
        out[key] = dict(
            n=len(x),
            actual=float(x[:, 0].mean()),
            null=float(null.mean()),
            null_sd=float(null.std()),
            gain_gt_001=int((delta > 0.01).sum()),
            loss_gt_001=int((delta < -0.01).sum()),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        a = perf_counter()
        data = inputs()
        b = perf_counter()
        values, names = ions.transform(*data)
        c = perf_counter()
        result = (stress if args.stress else diagnostics)(values, *data)
    print(
        json.dumps(
            dict(
                load=b - a,
                compute=c - b,
                **result,
                digest=hashlib.sha256(values).hexdigest(),
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )
