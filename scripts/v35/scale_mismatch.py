"""Independent raw-to-Forward checks on anonymized single-scan competitions.

The source weights and denoising implementations here are reference checks.
The candidate arrays carry scores and physical evidence only.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from scripts.v34.slate_physics import require


def packing(mz, intensity, *, serve_pmz=None):
    """Map back to source centroids, keeping the production argpartition tie rule."""
    valid = np.ones(len(mz), bool)
    if serve_pmz is not None:
        valid = (mz > 0) & (mz <= serve_pmz + 2) & (intensity > 0)
    idx = np.flatnonzero(valid)
    if len(idx) > 128:
        idx = idx[np.argpartition(-intensity[idx], 128)[:128]]
        if serve_pmz is None:
            idx.sort()
    if serve_pmz is not None:
        idx = idx[np.argsort(mz[idx], kind="stable")]
    w = np.sqrt(intensity[idx].astype(np.float64))
    return idx, (w / w.sum()).astype(np.float32)


def denoised(mz, w, pmz, z):
    """FoldA ABC with sparse fallback, then grass_tau=.0005 on relative intensity."""
    d = np.abs(mz - pmz)
    keep = (w > 0) & ((d <= 0.05) | (d >= 0.55)) & (mz <= pmz + 0.45)
    if abs(z) == 1:
        frac = mz - np.floor(mz)
        keep &= (frac <= 0.00112 * mz + 0.04) | (frac >= 1 - (0.00105 * mz + 0.04))
    if keep.sum() < 2:
        keep = w > 0
    x = np.where(keep, w, 0.0)
    rel = (x / x.max()) ** 2
    x *= rel / (rel + 0.0005)
    return x / x.sum()


def select(mz, w, pmz):
    """Apply the 48-row export cap to packed weights before ABC masking."""
    ordinals = np.flatnonzero((mz > 1) & (mz < pmz - 1.5) & (w > 0))
    if len(ordinals) > 48:
        ordinals = np.sort(ordinals[np.argsort(-w[ordinals], kind="stable")[:48]])
    return ordinals


def scan(mz, intensity, pmz, charge, packed_mz, packed_w):
    require(
        np.isfinite(mz).all()
        and np.isfinite(intensity).all()
        and (intensity >= 0).all()
        and intensity.max() > 0,
        "invalid source peaks",
    )
    index, w = packing(mz, intensity)
    require(np.array_equal(mz[index], packed_mz), "packed centroid mismatch")
    safe = denoised(packed_mz, w, pmz, charge)
    selected = select(packed_mz, w, pmz)
    precursor = abs(packed_mz - pmz) <= 0.05
    fragment = (packed_mz > 1) & (packed_mz < pmz - 1.5)
    alt, w_alt = packing(mz, intensity, serve_pmz=pmz)
    changed = not np.array_equal(index, alt)
    tv = 0.0
    if changed:
        delta = np.zeros(len(mz))
        delta[index] = safe
        if len(alt):
            delta[alt] -= denoised(mz[alt], w_alt, pmz, charge)
        tv = 0.5 * np.abs(delta).sum() if len(alt) else 1.0
    stats = dict(
        packed_error=np.max(np.abs(w - packed_w)),
        packed_sum_error=abs(packed_w.sum(dtype=float) - 1),
        safe_sum_error=abs(safe.sum(dtype=float) - 1),
        raw_peaks=len(mz),
        packed=len(w),
        capped=len(mz) > 128,
        outside_pmz2=int((mz > pmz + 2).sum()),
        serve_changed=changed,
        serve_tv=tv,
        selected=len(selected),
        positive=int((safe[selected] > 0).sum()),
        selected_mass=safe[selected].sum(dtype=float),
        precursor=safe[precursor].sum(dtype=float),
        tail_mass=safe[fragment].sum(dtype=float) - safe[selected].sum(dtype=float),
        dropped_mass=w[safe == 0].sum(dtype=float),
        effective=1.0 / np.dot(safe, safe),
        floor=np.clip(safe[safe > 0].min(), 1e-4, 0.25),
    )
    return stats, safe[selected]


def gaps(start, raw):
    """Top spacing and full range, invariant to scan-specific additive shifts."""
    width = np.diff(start)
    require(
        width.size
        and width.min() >= 2
        and start[0] == 0
        and start[-1] == len(raw)
        and raw.ndim == 1
        and np.isfinite(raw).all(),
        "invalid competition",
    )
    ordered = raw[np.lexsort((-raw, np.repeat(np.arange(len(width)), width)))].astype(float)
    best = ordered[start[:-1]]
    span = best - ordered[start[1:] - 1]
    gap = best - ordered[start[:-1] + 1]
    return dict(
        width=width, gap=gap, span=span, relative=np.divide(gap, span, where=span > 0, out=np.zeros_like(gap))
    )


def audit(data, selected, weights):
    """Check all slots in bounded blocks, including scans without selected ions."""
    start, off, obs, g = (data[k] for k in ("start", "ion_off", "obs", "global"))
    owner = np.repeat(np.arange(len(selected)), np.diff(start))
    require(
        off[0] == 0
        and np.array_equal(np.diff(off), selected[owner])
        and off[-1] == len(obs)
        and obs.shape[1] == 16
        and len(weights) == selected.sum()
        and g.shape == (len(owner), 4)
        and np.isfinite(g).all(),
        "inconsistent ion or score grid",
    )
    require(((g[:, 2] >= 0) & (g[:, 2] <= 1)).all(), "invalid unmatched mass")
    lo, hi = np.full(16, np.inf), np.full(16, -np.inf)
    expected = np.r_[0, selected.cumsum()]
    max_error = 0.0
    over = 0
    for a in range(0, len(owner), 4096):
        b = min(len(owner), a + 4096)
        v = obs[off[a] : off[b]]
        if not len(v):
            continue
        slot = np.repeat(np.arange(a, b), np.diff(off[a : b + 1]))
        j = expected[owner[slot]] + np.arange(off[a], off[b]) - off[slot]
        error = np.abs(v[:, 7] - weights[j])
        max_error = max(max_error, float(error.max()))
        over += int((error > 1e-4).sum())
        require(
            np.isfinite(v).all()
            and np.array_equal(v[:, -2:], g[slot, 1::-1])
            and np.array_equal(v[:, 6], v[:, 4] == 0),
            "bad observation channel",
        )
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    bounded = [0, 1, 4, 6, 7, 10, 11, 12]
    require((lo[bounded] >= 0).all() and (hi[bounded] <= 1.00001).all(), "invalid physical fractions")
    smooth = np.log(1.0 - g[:, 2].astype(float) + np.exp(-6)) - np.log1p(np.exp(-6))
    return dict(
        scans=len(selected),
        slots=len(g),
        ions=len(obs),
        max_weight_error=max_error,
        errors_gt_1e_minus_4=over,
        max_global_error=float(np.max(np.abs(g[:, 0].astype(float) - g[:, 1] - 0.2 * g[:, 3]))),
        max_smooth_error=float(np.max(np.abs(smooth - g[:, 3]))),
        at_absence_floor=int((g[:, 3] <= -6).sum()),
        obs_range=np.column_stack((lo, hi)).tolist(),
        global_range=np.column_stack((g.min(0), g.max(0))).tolist(),
    )


def match(reference, target, *, include_weights):
    """Nearest acquisition, without scores, answers, owner identities or width in the distance."""

    def coordinates(d):
        numeric = [np.log(d["pmz"]) / np.log(1.10), d["ce"] / 5]
        if include_weights:
            numeric += [
                d["selected_mass"] / 0.1,
                d["precursor"] / 0.1,
                np.log(d["effective"]) / np.log(1.5),
                d["selected"] / 8,
                np.log(d["floor"]) / np.log(3),
            ]
        return np.column_stack(numeric), np.column_stack([d[k] for k in ("domain", "adduct", "charge")])

    x, gx = coordinates(reference)
    y, gy = coordinates(target)
    dy = np.full(len(gy), np.inf)
    indices = np.full(len(gy), -1, np.int64)
    src, dst = np.isfinite(x).all(1), np.isfinite(y).all(1)
    for key in np.unique(gy[dst], axis=0):
        candidates = np.flatnonzero(src & (gx == key).all(1))
        if not len(candidates):
            continue
        ids = np.flatnonzero(dst & (gy == key).all(1))
        dy[ids], ix = cKDTree(x[candidates]).query(y[ids], p=np.inf, workers=1)
        indices[ids] = candidates[ix]
    keep = dy <= 1 + 1e-10
    return indices[keep], np.flatnonzero(keep)
