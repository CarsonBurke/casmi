"""A post-menu training-supply census. Never issue deeper positions to an inference path."""

from __future__ import annotations

import hashlib
import json
from math import lgamma
from pathlib import Path

import numpy as np

from casmi import chem, usage
from scripts.discovery import (
    deployment_inputs,
    deployment_menu,
    deployment_menu_input,
    deployment_menu_labels,
    deployment_menu_projection,
    deployment_menu_score,
    deployment_targets,
    rel_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_reach_20261212")
LABELS = "7522721a812608a513394f6606baf2b119f746a66817619d2ce428ef3c451ed8"
DEPTHS = (1, 10, 25, 128, 256, 512, 1024)


def rank_native(prices, sid, starts, offsets, target):
    """One-based physical rank by logit then smaller physical ID. Missing answers have rank zero."""
    n = len(target)
    width = np.diff(offsets)
    require(
        prices.ndim == sid.ndim == 1
        and offsets[0] == 0
        and offsets[-1] == len(prices)
        and width.shape == starts.shape == (n,)
        and np.all(width >= 0)
        and np.all((target == -1) | (width > 0))
        and np.all(starts >= 0)
        and np.all(starts + width <= len(sid))
        and np.all(np.diff(sid) > 0),
        "invalid native layout",
    )
    index = np.flatnonzero(target >= 0)
    position = np.searchsorted(sid, target[index])
    require(
        np.all(position >= starts[index])
        and np.all(position < starts[index] + width[index])
        and np.array_equal(sid[position], target[index]),
        "missing representative",
    )
    local = np.full(n, -1, np.int64)
    local[index] = position - starts[index]
    rank = np.zeros(n, np.int64)
    inverse = np.ones(n, np.float64)
    for i in np.flatnonzero(width):
        a, b = offsets[i : i + 2]
        z = prices[a:b]
        shifted = z.astype(np.float64)
        shifted -= shifted.max()
        inverse[i] = np.exp(shifted, out=shifted).sum()
        k = local[i]
        if k >= 0:
            rank[i] = 1 + np.count_nonzero(z > z[k]) + np.count_nonzero(z[:k] == z[k])
    require(
        np.isfinite(inverse).all()
        and np.all((inverse >= 1) & (inverse <= np.maximum(width, 1)))
        and np.all(rank <= width),
        "invalid prices or ranks",
    )
    return rank, inverse


def allocate(width, priority, *, depth=128, floor=32, cap=1024):
    """Scale priorities to the exact baseline spend under lower and upper position bounds."""
    require(
        width.ndim == 1
        and width.dtype.kind in "ui"
        and priority.shape == width.shape
        and np.all(width >= 0)
        and np.all((priority > 0) & np.isfinite(priority))
        and 0 <= floor <= depth <= cap,
        "invalid physical budget",
    )
    lower, upper = np.minimum(width, floor), np.minimum(width, cap)
    target = int(np.minimum(width, depth).sum())
    answer = lower.astype(np.int64)
    if target == answer.sum():
        return answer
    lo, hi = 0.0, cap / float(priority.min())
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if np.clip(priority * mid, lower, upper).sum() <= target:
            lo = mid
        else:
            hi = mid
    continuous = np.clip(priority * lo, lower, upper)
    answer = np.floor(continuous).astype(np.int64)
    remain = target - int(answer.sum())
    require(0 <= remain <= len(width), "unstable allocation")
    if remain:
        # Stable on deterministic owner order, including exact priority ties.
        residue = np.where(answer < upper, continuous - answer, -1)
        answer[np.argsort(-residue, kind="stable")[:remain]] += 1
    require(
        answer.sum() == target and np.all((answer >= lower) & (answer <= upper)),
        "allocation missed target",
    )
    return answer


def strata(cells, free, outcomes, groups):
    """Standardize N-bearing measurements to the N-free distribution on observed common cells."""
    _, code = np.unique(np.column_stack(cells), axis=0, return_inverse=True)
    code = code.ravel()
    require(len(code) == len(free) == len(groups) and free.dtype == bool, "bad support")
    no = np.bincount(code[free], minlength=len(code))
    yes = np.bincount(code[~free], minlength=len(code))
    shared = (no > 0) & (yes > 0)
    keep = shared[code]
    weight = np.divide(no, yes, out=np.zeros(len(no)), where=yes > 0)[code]
    require(keep.any(), "no common support")
    total = int(no[shared].sum())
    rows = {"n_free": free & keep, "n_bearing": ~free & keep}
    result = {"cells": int(shared.sum())}
    for role, mask in rows.items():
        w = np.ones(total) if role == "n_free" else weight[mask]
        require(np.isclose(w.sum(), total), "failed to standardize")
        result[role] = dict(
            owners=int(mask.sum()),
            formulas=int(len(np.unique(groups[mask]))),
            effective_owners=float(total**2 / np.square(w).sum()),
            **{k: float(np.average(metric[mask], weights=w)) for k, metric in outcomes.items()},
        )
    return result


def geometry(truth):
    """Only the signed precursor, adduct and ragged counts are needed to estimate common support."""
    root = deployment_inputs.ROOT
    doc = json.loads(deployment_inputs.read(root / "receipt.json", truth.measurements))
    require(
        doc["policy"] == deployment_inputs.ROLE
        and doc["schema"] == deployment_inputs.SCHEMA
        and doc["elements"] == list(chem.ELEMENTS)
        and hashlib.sha256("\n".join(doc["adducts"]).encode()).hexdigest()
        == deployment_inputs.panel_spectra.ADDUCTS_SHA
        and doc["files"]["formula"] == data.sha(truth.formula),
        "changed observation policy",
    )
    layout = deployment_inputs.geometry(*doc["geometry"])

    def load(key):
        dtype, shape = layout[key]
        size = np.dtype(dtype).itemsize * int(np.prod(shape))
        raw = deployment_inputs.read(root / key, doc["files"][key], size)
        return np.frombuffer(raw, dtype).reshape(shape)

    off = load("owner_offsets")
    mz = load("precursor_mz")
    adduct = load("adduct_id")
    peaks = load("peak_off")
    require(
        np.array_equal(off, truth.owner_offsets)
        and np.all((adduct >= 0) & (adduct < len(doc["adducts"])))
        and np.all(np.diff(peaks) > 0)
        and np.all(np.isfinite(mz) & (mz > 0)),
        "invalid acquisition support",
    )
    charge = np.array([name.endswith("+") for name in doc["adducts"]])[adduct]
    scans = np.diff(off)
    sign = np.add.reduceat(charge, off[:-1], dtype=np.int64)
    return dict(
        precursor=(np.add.reduceat(mz, off[:-1]) / scans // 100).astype(int),
        polarity=(sign > 0).astype(int) + (sign == scans),
        scans=np.searchsorted([1, 3, 7], scans),
        density=np.searchsorted([8, 24, 64], np.diff(peaks[off]) / scans),
    )


def summarize(width, rank, inverse, nitrogen, oxygen, groups, acquisition, rotation):
    indexed = rank > 0
    free = nitrogen == 0
    strata_masks = {
        "all": np.ones_like(free),
        "n_free": free,
        "n_free_o4": free & (oxygen >= 4),
        "n_bearing": ~free,
        "n_bearing_o4": ~free & (oxygen >= 4),
        "n_free_rotation": free & rotation,
        "n_bearing_rotation": ~free & rotation,
        "n_bearing_unseen": ~free & ~rotation,
    }
    log_rank = np.log(np.maximum(rank, 1))
    uniform = np.fromiter((lgamma(int(w) + 1) / max(int(w), 1) for w in width), dtype=float)
    gain = uniform - log_rank
    base = np.minimum(width, 128)
    policies = dict(
        width=allocate(width, np.sqrt(np.maximum(width, 1))),
        confidence=allocate(width, np.sqrt(inverse)),
        chemistry=allocate(width, np.where(free, 4.0, 1.0)),
    )
    totals = {}
    for role, mask in strata_masks.items():
        ok = indexed & mask
        if not ok.any():
            continue
        used = indexed & (rank <= base)
        totals[role] = dict(
            owners=int(mask.sum()),
            absent=int((mask & ~indexed).sum()),
            unserved=int((mask & (width == 0)).sum()),
            indexed=int(ok.sum()),
            distinct=int(len(np.unique(groups[ok]))),
            typical_width=float(np.median(width[ok])),
            typical_rank=float(np.median(rank[ok])),
            gain=float(gain[ok].mean()),
            log_rank=float(log_rank[ok].mean()),
            rotation=int((ok & rotation).sum()),
            confidence=float(np.mean(1 / inverse[ok])),
            reach={str(d): int((ok & (rank <= d)).sum()) for d in DEPTHS},
            depth_cost={str(d): int(np.minimum(width[mask], d).sum()) for d in DEPTHS},
            policy={
                policy: dict(
                    cost=int(paid[mask].sum()),
                    retained=int((ok & (rank <= paid)).sum()),
                    recovered=int((ok & ~used & (rank <= paid)).sum()),
                    lost=int((ok & used & (rank > paid)).sum()),
                )
                for policy, paid in policies.items()
            },
        )
    # Check rank efficiency as well as fixed-depth access. No data-dependent cut points.
    size = np.floor(np.log2(width[indexed])).astype(int)
    b = {k: v[indexed] for k, v in acquisition.items()}
    starts = [size, b["precursor"], b["polarity"], b["scans"]]
    designs = {
        "width": [size],
        "acquisition": starts,
        "density": [*starts, b["density"]],
        "oxygen": [*starts, b["density"], oxygen[indexed] >= 4],
    }
    metrics = dict(
        prune=(rank > 128)[indexed],
        first=(rank == 1)[indexed],
        gain=gain[indexed],
        log_rank=log_rank[indexed],
        confidence=1 / inverse[indexed],
        rotation=rotation[indexed],
    )
    comparison = {
        name: strata(cells, free[indexed], metrics, groups[indexed]) for name, cells in designs.items()
    }
    return dict(totals=totals, comparison=comparison)


def census():
    pin = deployment_targets.MENU
    doc = json.loads(rel_issue._read(deployment_menu.ROOT / "receipt.json", pin, 65536))
    binding = doc["binding"]
    x = deployment_menu_projection.load(binding["observations"])
    menu = deployment_menu.open_ordered(pin, x)
    bank, layout, values = deployment_menu_score.tape(
        x,
        binding["tape"],
    )
    labels = deployment_menu_labels.load(LABELS, pin, proposals=menu)
    truth = deployment_targets.load()
    require(
        truth.menu == pin
        and np.array_equal(truth.owners, labels.owners)
        and truth.sha256
        == json.loads(rel_issue._read(deployment_menu_labels.ROOT / "receipt.json", LABELS, 65536))[
            "binding"
        ]["truth"]
        and np.array_equal(labels.indexed, truth.sid >= 0)
        and np.max(np.diff(truth.alias_offsets)) == 1,
        "changed training support",
    )
    sid = truth.sid.copy()
    for canonical, other in deployment_menu_input.branch.ALIASES:
        sid[sid == other] = canonical
    starts = np.zeros(len(sid), np.int64)
    starts[layout.roster] = layout.starts
    width = np.diff(layout.offsets)
    rank, inverse = rank_native(values, bank.sid, starts, layout.offsets, sid)
    require(
        np.array_equal(np.where(rank > 0, np.minimum(rank - 1, 128), 128), labels.target)
        and np.array_equal(np.minimum(width, 128), menu.valid.sum(1)),
        "disagreement with pre-issued depth 128",
    )
    nitrogen, oxygen = (truth.formula[:, chem.ELEMENTS.index(s)] for s in ("N", "O"))
    results = summarize(width, rank, inverse, nitrogen, oxygen, x.group, geometry(truth), labels.rotation)
    return dict(
        binding=dict(
            **deployment_menu_input.POLICY,
            labels=LABELS,
            menu=pin,
            assignments=truth.sha256,
            prices=binding["tape"],
            observations=binding["observations"],
            code=data.digest(__file__),
        ),
        **results,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = census()
    report.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "reach.json").open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(ROOT / "reach.json"), report["process"], report["scope"])
