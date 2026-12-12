"""Read mass-channel geometry and scan symmetries without any labels or model execution."""

import argparse
import json

import numpy as np
import torch
from numba import njit

from casmi import usage
from scripts.discovery import adaptive_fit, energy_moments_issue, join_issue, mass_grid, panel_spectra
from scripts.discovery import refit_spectra_features as raw
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

WIDTH = 32768
PROBES = ("two_ppm", "eleven_mda", "repeats")


@njit(cache=True)
def _bins(grid, x):
    return raw._fine(x, 500, 1200, WIDTH), np.searchsorted(grid, x, side="right")


@njit(cache=True)
def _add(hist, probe, a, b, weight):
    for k in range(2):
        start = min(a[k], b[k])
        width = abs(a[k] - b[k])
        if width >= hist.shape[-1] or start < 0 or max(a[k], b[k]) >= hist.shape[2]:
            raise ValueError("transition exceeds measured geometry")
        hist[k, probe, start, width] += weight


@njit(cache=True)
def _repeat(hist, grid, mz, power, off, pmz, total, s, t, n):
    """Match a unique point in each local window, with neither precursor included."""
    a, b = off[s], off[t]
    j = b
    matched = 0
    for i in range(a, off[s + 1]):
        x = mz[i]
        if x > pmz[s] - 0.55:
            break
        tol = 5e-6 * x
        while j < off[t + 1] and mz[j] < x - tol:
            j += 1
        if j == off[t + 1] or mz[j] > pmz[t] - 0.55:
            break
        y = mz[j]
        if y > x + tol or (j + 1 < off[t + 1] and mz[j + 1] <= x + tol):
            continue
        tol = 5e-6 * y
        if (
            abs(x - y) > tol
            or (i > a and mz[i - 1] >= y - tol)
            or (i + 1 < off[s + 1] and mz[i + 1] <= y + tol)
        ):
            continue
        w = np.sqrt((power[i] / total[s]) * (power[j] / total[t])) / n
        _add(hist, 2, _bins(grid, x), _bins(grid, y), w)
        matched += 1
    return matched


@njit(cache=True)
def _accumulate(grid, selected, owner, pmz, adduct, charge, ce, off, mz, power, hist):
    total = np.zeros(len(pmz))
    dominant = np.full(len(pmz), -1, np.int64)
    energy = np.zeros(len(pmz), np.int64)
    # owners, fragments, matched scans, matched peaks, owners with a repeat,
    # exchange witnesses, and witnesses with precursor agreement.
    out = np.zeros(7, np.int64)
    for u in np.flatnonzero(selected):
        out[0] += 1
        start, end = owner[u], owner[u + 1]
        n = end - start
        repeated = witness = matched = False
        for s in range(start, end):
            if abs(charge[s]) != 1:
                continue
            e = 0.0
            count = 0
            for v in ce[s]:
                if v > 0:
                    count += 1
                    e += v
            if count:
                energy[s] = 1 + min(19, int(e / count / 5))
            lo, hi = off[s], off[s + 1]
            strongest = 0.0
            for j in range(lo, hi):
                total[s] += power[j]
            if total[s] <= 0:
                raise ValueError("empty physical acquisition")
            for j in range(lo, hi):
                x = mz[j]
                if x > pmz[s] - 0.55:
                    break
                if x < 0.0112334:
                    raise ValueError("unexpected fragment mass")
                if power[j] > strongest:
                    strongest = power[j]
                    dominant[s] = int(x + 0.5)
                out[1] += 1
                a = _bins(grid, x)
                w = power[j] / total[s] / (2 * n)
                for sign in (-1.0, 1.0):
                    _add(hist, 0, a, _bins(grid, x * (1 + sign * 2e-6)), w)
                    _add(hist, 1, a, _bins(grid, x + sign * 0.0112334), w)
            nearest = True
            for t in range(s - 1, start - 1, -1):
                if adduct[t] != adduct[s]:
                    continue
                aligned = abs(pmz[s] - pmz[t]) <= 1e-5 * pmz[s]
                if nearest and aligned:
                    out[2] += 1
                    k = _repeat(hist, grid, mz, power, off, pmz, total, s, t, n)
                    out[3] += k
                    repeated |= k > 0
                nearest = False
                if (
                    energy[s]
                    and energy[t]
                    and energy[s] != energy[t]
                    and dominant[s] >= 0
                    and dominant[t] >= 0
                    and dominant[s] != dominant[t]
                ):
                    witness = True
                    matched |= aligned
                    if matched:
                        break
        out[4] += repeated
        out[5] += witness
        out[6] += matched
    return out


def transitions():
    expected = energy_moments_issue.roles()["receiver"]
    owners = np.unique(expected[:, 1])
    hist = np.zeros((2, len(PROBES), WIDTH, 32), np.float64)
    out = np.zeros(7, np.int64)
    seen = []
    grid = mass_grid.load()
    for b in panel_spectra.TrainingSpectra():
        select = np.isin(b.owners, owners, assume_unique=True)
        keep = np.repeat(select, np.diff(b.owner_offsets))
        seen.append(np.column_stack((b.scan[keep], b.mol_id[keep])))
        charge = raw._adducts(b._vocab)[b.adduct_id, 0]
        out += _accumulate(
            grid,
            select,
            b.owner_offsets,
            b.precursor_mz,
            b.adduct_id,
            charge,
            b.ce,
            b.peak_off,
            b.mz,
            b.intensity,
            hist,
        )
    physical = np.concatenate(seen)
    require(
        np.array_equal(physical[np.argsort(physical[:, 0])], expected) and out[0] == len(owners),
        "unexpected receiver assignment",
    )
    return hist, dict(physical=sha(expected), grid=mass_grid.PIN, counts=out.tolist())


def _cos(rows, a, b):
    return np.einsum("ij,ij->i", rows[a], rows[b], dtype=np.float64)


def stats(hist, rows):
    i, d = np.nonzero(hist)
    w = hist[i, d]
    total = w.sum()
    mask = d > 0
    i, d, w = i[mask], d[mask], w[mask]
    require(len(w) > 0, "no changes")
    cost = np.empty(len(w))
    for start in range(0, len(w), 2048):
        k = slice(start, start + 2048)
        cost[k] = 1 - _cos(rows, i[k], i[k] + d[k])
    return dict(
        weight=float(total),
        moved=float(w.sum() / total),
        cosine_changed=float(1 - w @ cost / w.sum()),
        cost=float(w @ cost / total),
    )


def read(name, root, pin, hist):
    doc = read_receipt(root / "fit.json", pin)
    path = root / "weights.pt"
    require(
        doc["parent"]["artifact"] == str(path)
        and doc["allow_promotion"] is False
        and doc["weights"] == digest(path)
        and name in doc["contract"]["arms"],
        "untrusted stem",
    )
    table = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[name]["mass"]
    require(table.shape == (65536, 1024) and table.dtype == torch.float32, "changed representation")
    rows = table[:WIDTH].numpy().copy()
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    near = np.einsum("ij,ij->i", rows[1:], rows[:-1]).mean()
    far = np.einsum("ij,ij->i", rows[: WIDTH // 2], rows[WIDTH // 2 :]).mean()
    return dict(
        pin=pin,
        adjacent=float(near),
        far=float(far),
        **{p: stats(probe, rows) for p, probe in zip(PROBES, hist, strict=True)},
    )


def main():
    from scripts.discovery import mass_fit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        hist, report = transitions()
        report["original"] = read("structure", adaptive_fit.ROOT / "fit", join_issue.ADAPTIVE_FIT, hist[0])
        report["mass"] = read("mass", mass_fit.ROOT / "fit", args.mass, hist[1])
    report.update(scope=scope.report(), usage=usage.process())
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
