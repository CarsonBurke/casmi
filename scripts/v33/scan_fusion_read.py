"""Owner-macro measurements of additional scan evidence on two pinned, unlabeled inputs.

Run via cpujob as python -m scripts.v33.scan_fusion_read. No score files, labels,
ranked candidates, other owner sets or train/validation knobs are consumed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.retrieval.precursor_hypotheses import ISO_C13_SHIFT
from casmi.retrieval.reflib_v2 import FRAG_MARGIN, TOL_DA, TOL_PPM
from casmi.v32.input import bag_to_serve_scans, load_test_bags
from casmi.v33.scan_fusion import ScanEvidence, build_scan_plan, fit_mixture, scan_evidence
from casmi.v33.serve_pipeline import ServeSpectraPacker

INPUTS = {
    "fold1": (
        Path("data/tmp/v33_training_slates_20261211/inputs/test.parquet"),
        "8c0b5b8e0527575cb4ea35291b127e22953c3aaf1b2d45fc45e51fb42598d37f",
        6810,
    ),
    "official": (
        Path("data/raw/competition/test.parquet"),
        "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0",
        400,
    ),
}


def _cos(x: np.ndarray, y: np.ndarray) -> float:
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / denom) if denom > 0 else 0.0


def _reconstruct(sources: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Alternating aligned m/z bins. Selection and projections occur on the fitting fold only."""
    active = (sources > 0).any(axis=0) | (target > 0)
    y, x = target[active], sources[:, active]
    best = max(_cos(row, y) for row in x)
    pred = fit_mixture(x, y) @ x
    profile = pred / pred.sum() if pred.any() else pred
    res = {
        "best": best,
        "mean": _cos(x.mean(0), y),
        "fit": _cos(pred, y),
        "unseen_tic": y[~x.any(axis=0)].sum(),
        "tv": 1 - np.minimum(profile, y).sum(),
    }
    halves = []
    for parity in (0, 1):
        train = np.arange(y.size) % 2 == parity
        test = ~train
        if not (y[train].any() and y[test].any() and x[:, train].any() and x[:, test].any()):
            return res
        train_x, train_y = x[:, train], y[train]
        beta = fit_mixture(train_x, train_y)
        single = np.argmax([_cos(s, train_y) for s in train_x])
        parts = [_cos(p, y[test]) for p in (x[single, test], x[:, test].mean(0), beta @ x[:, test])]
        halves.append(parts)
    single, avg, fitted = np.mean(halves, axis=0)
    res.update(
        cv_best=single, cv_mean=avg, cv_fit=fitted, cv_vs_mean=fitted - avg, cv_vs_best=fitted - single
    )
    return res


def _m1_tic(spectra, sid: int) -> tuple[float, float]:
    """Fraction of full TIC in fragments with a possible M+1 parent and two local sidebands."""
    loc = slice(spectra.off[sid], spectra.off[sid + 1])
    mz, tic = spectra.mz[loc], np.square(spectra.w[loc].astype(np.float64))
    below = mz < spectra.precursor_mz[sid] - FRAG_MARGIN
    m, y = mz[below], tic[below] / tic.sum()
    half_width = np.maximum(TOL_DA, m * TOL_PPM * 1e-6)
    # Use sidebands three half-widths away. None overlap the central interval.
    parent = m - ISO_C13_SHIFT + np.array([[-3], [0], [3]]) * half_width
    hits = np.searchsorted(m, parent - half_width) < np.searchsorted(m, parent + half_width, side="right")
    low, center, high = hits @ y
    return float(center), float((low + high) / 2)


def _m1_specific(spectra, sid: int) -> tuple[float, float]:
    """Apply the archived fragment-isotope-eligibility peak criteria, all adducts."""
    loc = slice(spectra.off[sid], spectra.off[sid + 1])
    mz, tic = spectra.mz[loc], np.square(spectra.w[loc].astype(np.float64))
    anchors = np.flatnonzero((tic >= 0.05 * tic.max()) & (mz < spectra.precursor_mz[sid] - 3.0))
    if not len(anchors):
        return 0.0, 0.0
    positions = mz[anchors] + ISO_C13_SHIFT + np.array([[0.0], [-0.027], [0.027], [-0.039], [0.039]])
    lo = np.searchsorted(mz, positions - 0.003)
    count = (np.searchsorted(mz, positions + 0.003, side="right") - lo).ravel()
    pairs = np.repeat(np.arange(count.size), count)
    satellite = np.arange(pairs.size) + (lo.ravel() - np.cumsum(count) + count)[pairs]
    ratios = tic[satellite] / tic[anchors[pairs % len(anchors)]]
    valid = (ratios >= 0.005) & (ratios <= 0.8)
    keep = np.zeros((5, mz.size), dtype=bool)
    keep[pairs[valid] // len(anchors), satellite[valid]] = True
    fractions = keep @ (tic / tic.sum())
    return float(fractions[0]), float(fractions[1:].mean())


def _tv(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum() / 2)


def _fusion_observations(spectra, ids, ev: ScanEvidence) -> dict[str, list[float]]:
    """Measure duplicate stress, extra step influence and a separate leave-one-out prediction."""
    obs = defaultdict(list)
    if len(ids) < 2:
        return obs
    plan = build_scan_plan(ev)
    mean = ev.full.mean(axis=0)
    fused = np.average(ev.full, axis=0, weights=plan.weight)
    obs["effective"].append(plan.weight.sum())
    obs["removed"].append(len(ids) - plan.weight.sum())
    clone = scan_evidence(spectra, np.append(ids, ids[0]))
    doubled = build_scan_plan(clone)
    obs["clone.raw"].append(_tv(mean, clone.full.mean(0)))
    obs["clone.fused"].append(_tv(fused, np.average(clone.full, axis=0, weights=doubled.weight)))
    obs["clone.sum_error"].append(abs(plan.weight.sum() - doubled.weight.sum()))
    for i, ce in enumerate(ev.ce):
        if len(ce) < 2:
            continue
        parents = ev.parents(i)
        if not ev.covered(i, parents):
            continue
        # Isolate this step with just its parents, no unrelated sensors.
        indices = [*parents, i]
        loc = scan_evidence(spectra, ids[indices])
        weights = build_scan_plan(loc).weight
        inputs = loc.full[:-1]
        output = np.average(loc.full, axis=0, weights=weights)
        obs["step.weight"].append(weights[-1])
        obs["step.raw"].append(_tv(inputs.mean(0), loc.full.mean(0)))
        obs["step.fused"].append(_tv(np.average(inputs, axis=0, weights=weights[:-1]), output))
        # Targets are different CE singles of this source. They cannot occur in the step.
        for j, other in enumerate(ev.ce):
            if ev.same_source[i, j] and len(other) == 1 and other[0] not in ce and ev.fragments[j].any():
                y = ev.fragments[j]
                raw = _cos(loc.fragments.mean(0), y)
                updated = _cos(np.average(loc.fragments, axis=0, weights=weights), y)
                obs["unrelated.mean"].append(raw)
                obs["unrelated.fused"].append(updated)
                obs["unrelated.cv_vs_mean"].append(updated - raw)
    return obs


def _observations(ev: ScanEvidence) -> dict[str, list[float]]:
    obs = defaultdict(list)
    for i, ce in enumerate(ev.ce):
        if len(ce) > 1:
            obs["stepped"].append(1)
            parents = ev.parents(i)
            cover = ev.covered(i, parents)
            if cover:
                obs["covered"].append(1)
            if not parents:
                continue
            kind = "exact" if cover else "partial"
            for key, rows in (("frag", ev.fragments), ("full", ev.full)):
                if not rows[i].any() or not rows[parents].any():
                    continue
                for metric, value in _reconstruct(rows[parents], rows[i]).items():
                    obs[f"{kind}.{key}.{metric}"].append(value)
        if len(ce) != 1 or not ev.fragments[i].any():
            continue
        groups = defaultdict(list)
        for j, other in enumerate(ev.ce):
            if j == i or len(other) != 1 or not ev.fragments[j].any():
                continue
            groups["all"].append(j)
            if ev.same_source[i, j]:
                groups["rep" if ce == other else "other_ce"].append(j)
            elif ev.adduct[i] != ev.adduct[j]:
                groups["other_adduct"].append(j)
        target = ev.fragments[i]
        for label, peers in groups.items():
            x = ev.fragments[peers]
            matched = (x > 0) @ target
            obs[f"{label}.unseen_best"].append(1 - matched.max())
            obs[f"{label}.cos_best"].append(max(_cos(s, target) for s in x))
            if len(x) > 1:
                obs[f"{label}.union_gain"].append(x.any(0) @ target - matched.max())
    return obs


def _summarize(spectra, scans) -> dict:
    bag_means = defaultdict(list)
    counts = Counter()
    for ids in scans:
        ev = scan_evidence(spectra, ids)
        sample = _observations(ev)
        sample.update(_fusion_observations(spectra, ids, ev))
        for sid in ids:
            actual, shifted = _m1_tic(spectra, int(sid))
            sample["m1"].append(actual)
            sample["sideband"].append(shifted)
            actual, shifted = _m1_specific(spectra, int(sid))
            sample["strict_m1"].append(actual)
            sample["strict_sideband"].append(shifted)
        for key, values in sample.items():
            counts[key] += len(values)
            bag_means[key].append(float(np.mean(values)))
    result = {"bags": len(scans), "scans": sum(map(len, scans)), "multi": sum(len(a) > 1 for a in scans)}
    for key, values in sorted(bag_means.items()):
        if key.startswith("clone."):
            result[key] = [len(values), float(np.mean(values)), max(values)]
        elif key.endswith(("cv_vs_mean", "cv_vs_best")):
            half = 1.96 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
            result[key] = [round(np.mean(values), 5), None if half is None else round(half, 5)]
        else:
            result[key] = [len(values), counts[key], round(np.mean(values), 5), round(np.median(values), 5)]
    return result


def _measure(path: Path, digest: str, expected: int) -> dict:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Input differs from issued measurements at {path}")
    bags = [bag_to_serve_scans(b) for b in load_test_bags(path)]
    if len(bags) != expected:
        raise ValueError("Incomplete owner roster")
    result = {}
    for key, peaks, cap in (("uncapped", 512, max(map(len, bags))), ("served", 128, 4)):
        spectra, ids, _, _ = ServeSpectraPacker(max_peaks=peaks).pack_chunk(bags, max_scans_per_bag=cap)
        result[key] = _summarize(spectra, ids)
    return result


if __name__ == "__main__":
    print(
        "[owners, scans, owner mean, owner median], cv_vs_* [paired delta, normal 95% half width], "
        "clone.* [owners, mean, max]"
    )
    with usage.Scope(whole=True) as scope:
        for name, inputs in INPUTS.items():
            measurements = _measure(*inputs)
            for label, stats in measurements.items():
                print(name, label, json.dumps(stats, allow_nan=False), flush=True)
    print(usage.process(), scope.report())
