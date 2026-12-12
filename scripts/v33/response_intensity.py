"""Training targets only. The other acquisition never appears as a feature."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi.cache import random_access, release_random
from casmi.eval.replay import require
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.usage import Scope, process
from scripts.v33 import ion_direction
from scripts.v33.blind_split import _sha
from scripts.v33.ion_teacher import PAIR_SHA
from scripts.v33.ion_teacher_parity import OBSERVED, _digest

OUT = Path("data/tmp/v34_intensity_20261211")
LIMIT = 5.0


@njit(cache=True)
def _single(p, lo, hi, mz, w):
    """Same inclusive interval and detection rule as presence_labels. Require uniqueness."""
    tol = max(MATCH_ABS, p * MATCH_PPM * 1e-6)
    while lo < hi and mz[lo] < p - tol:
        lo += 1
    match = -1
    k = lo
    while k < hi and mz[k] <= p + tol:
        if w[k] > 0:
            if match >= 0:
                return lo, -2
            match = k
        k += 1
    return lo, match


@njit(cache=True)
def _targets(ids, train_pairs, offsets, peaks, presence, off, mz, w, pmz):
    """Return candidate-independent labels in the original query-only observation order."""
    ratio = np.zeros(len(peaks), np.float32)
    valid = np.zeros(len(peaks), np.bool_)
    mirror = np.full(len(peaks), -1, np.int32)
    excluded = np.zeros(3, np.int64)
    tic = np.zeros(len(ids), np.float64)
    for j in range(len(ids)):
        if not train_pairs[j // 2]:
            continue
        s = ids[j]
        for k in range(off[s], off[s + 1]):
            if not np.isfinite(mz[k]) or not np.isfinite(w[k]) or w[k] < 0:
                raise ValueError("Invalid packed acquisition")
            if k > off[s] and mz[k] < mz[k - 1]:
                raise ValueError("Expected sorted packed peaks")
            if 1 < mz[k] < pmz[s] - 1.5:
                # The source packs sqrt(intensity) / sum(sqrt(intensity)).
                tic[j] += np.float64(w[k]) ** 2

    for j in range(len(ids)):
        if not train_pairs[j // 2]:
            continue
        other = j ^ 1
        s, t = ids[j], ids[other]
        lo, back = off[t], off[s]
        partner, end = offsets[other], offsets[other + 1]
        for i in range(offsets[j], offsets[j + 1]):
            p = peaks[i]
            lo, k = _single(p, lo, off[t + 1], mz, w)
            expected = j % 2 if k == -1 else 2
            if presence[i] != expected:
                raise ValueError("Mismatch with frozen presence labels")
            if k == -1:
                continue
            if k == -2:
                excluded[0] += 1
                continue
            # Unique forward matches move monotonically along the sorted scan.
            back, own = _single(mz[k], back, off[s + 1], mz, w)
            if own < 0 or mz[own] != p:
                excluded[1] += 1
                continue
            if not 1 < mz[k] < pmz[t] - 1.5:
                excluded[2] += 1
                continue
            if not (1 < p < pmz[s] - 1.5 and tic[j] > 0 and tic[other] > 0):
                raise ValueError("Missing fragment denominator")
            x = np.log(np.float64(w[own]) ** 2 / tic[j])
            y = np.log(np.float64(w[k]) ** 2 / tic[other])
            ratio[i] = min(LIMIT, max(-LIMIT, x - y))
            valid[i] = True
            while partner < end and peaks[partner] < mz[k]:
                partner += 1
            if partner < end and peaks[partner] == mz[k]:
                mirror[i] = partner
    return ratio, valid, mirror, excluded


def labels(ids, folds, peaks, presence, sp):
    """The frozen local diagnostic component fold has no intensity targets."""
    require(folds.ndim == 1 and np.isin(folds, np.arange(5)).all(), "Wrong fold roles")
    require(len(ids) == 2 * len(folds) == len(peaks.off) - 1, "Misaligned scan pairs")
    require(len(ids) == len(np.unique(ids)), "Reused acquisition")
    require(
        peaks.off[0] == 0
        and peaks.off[-1] == len(peaks.mz) == len(presence)
        and (np.diff(peaks.off) >= 0).all(),
        "Misaligned peak rows",
    )
    train = folds != 0
    ratio, valid, mirror, excluded = _targets(
        ids, train, peaks.off, peaks.mz, presence, sp.off, sp.mz, sp.w, sp.precursor_mz
    )
    pair = np.repeat(np.arange(len(folds), dtype=np.int32), np.diff(peaks.off[::2]))
    shared = train[pair] & (presence == 2)
    require(np.isfinite(ratio).all() and (np.abs(ratio) <= LIMIT).all(), "Invalid ratio")
    require(not valid[~shared].any() and not ratio[~valid].any(), "Targets outside training support")
    require(valid.sum() + excluded.sum() == shared.sum(), "Incomplete co-detection accounting")
    both = np.flatnonzero(mirror >= 0)
    require(
        np.array_equal(mirror[mirror[both]], both) and np.array_equal(ratio[both], -ratio[mirror[both]]),
        "Inconsistent reverse matches",
    )
    return ratio, valid, mirror, excluded, pair, shared


def quality(ratio, valid, mirror, pair, shared, weights, selected):
    mask = valid & selected[pair]
    values = ratio[mask]
    both = mirror[mask] >= 0
    count = np.bincount(pair[mask], minlength=len(selected))
    require(len(values) > 0, "No shared training measurements")
    return {
        "pairs": int(selected.sum()),
        "pairs_with_targets": int((count > 0).sum()),
        "shared_rows": int((shared & selected[pair]).sum()),
        "valid_rows": len(values),
        "reciprocal_rows": int(both.sum()),
        "distinct_matches": len(values) - int(both.sum()) // 2,
        "positive_fraction": float(np.mean(values > 0)),
        "reciprocal_positive_fraction": float(np.mean(values[both] > 0)) if both.any() else None,
        "single_positive_fraction": float(np.mean(values[~both] > 0)) if (~both).any() else None,
        "clipped_or_boundary": int((np.abs(values) >= LIMIT).sum()),
        "abs_log_ratio_p10_p50_p90": np.quantile(np.abs(values), [0.1, 0.5, 0.9]).tolist(),
        "query_log_weight_correlation": float(np.corrcoef(np.log(weights[mask]), values)[0, 1]),
    }


def build():
    pairs, ids, _, sp, peaks, presence, _ = ion_direction.checked_inputs()
    require(_digest(peaks, presence) == OBSERVED, "Unexpected ion ordering")
    folds = pairs["fold"].to_numpy()
    require((folds != 0).sum() == 13646, "Training split changed")
    for a in (sp.mz, sp.w, sp.off, sp.precursor_mz):
        random_access(a)
    try:
        ratio, valid, mirror, excluded, pair, shared = labels(ids, folds, peaks, presence, sp)
    finally:
        release_random()
    require(len(ratio) == 1475125 and shared.sum() == 322244, "Changed peak support")
    train = folds != 0
    report = {
        "shape": list(ratio.shape),
        "dtypes": {"ratio.npy": "float32", "valid.npy": "bool"},
        "train_folds": [1, 2, 3, 4],
        "pairs_sha256": PAIR_SHA,
        "observations_sha256": OBSERVED,
        "builder_sha256": _sha(Path(__file__)),
        "target": "ln(query fragment TIC fraction) - ln(other fragment TIC fraction), from packed w**2",
        "clip": [-LIMIT, LIMIT],
        "match_ppm": MATCH_PPM,
        "match_abs": MATCH_ABS,
        "excluded": dict(
            zip(
                ("multiple", "reverse_not_unique_or_missing", "outside_fragment"),
                excluded.tolist(),
                strict=True,
            )
        ),
    }
    for name, selected in (("all", train), ("near", train & (pairs["similarity"].to_numpy() >= 0.5))):
        report[name] = quality(ratio, valid, mirror, pair, shared, peaks.weight, selected)
    return ratio, valid, report


def issue(out, ratio, valid, report):
    require(not out.exists(), "Target bundle already exists")
    with TemporaryDirectory(dir=out.parent, prefix=out.name + "_") as tmp:
        stage = Path(tmp)
        files = {}
        for name, values in (("ratio.npy", ratio), ("valid.npy", valid)):
            np.save(stage / name, values, allow_pickle=False)
            files[name] = _sha(stage / name)
        report["files"] = files
        encoded = json.dumps(report, indent=2, allow_nan=False)
        (stage / "receipt.json").write_text(encoded + "\n")
        stage.rename(out)
    return encoded


if __name__ == "__main__":
    require(not OUT.exists(), "Target bundle already exists")
    with Scope() as scope:
        arrays, flags, receipt = build()
    receipt.update(scope=scope.report(), process=process())
    print(issue(OUT, arrays, flags, receipt))
