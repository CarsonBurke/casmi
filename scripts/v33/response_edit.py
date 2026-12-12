"""Pair-local chemistry on a single measured spectrum. Candidate order is fixed on every query."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi.cache import random_access
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.forward.data import (
    ELECTRON,
    I_C,
    I_H,
    I_N,
    I_O,
    ITEMS_V8,
    ITEMS_V10,
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_C,
    M_H,
    M_H2O,
    M_N,
    M_O,
    MATCH_ABS,
    MATCH_PPM,
)
from casmi.molstore import MolStore
from scripts.v33.ion_teacher_features import COLUMNS, Observations
from scripts.v33.response_edit_graph import geometry, local_surplus, summarize

SITE = ("bond_surplus", "retained_site", "lost_site", "site_hetero", "h_gain_contact", "h_loss_contact")
GROUPS = ("oh_water", "nh_ammonia", "carbonyl_co", "carboxyl_co2", "heteromethyl_ch3", "methoxy_methanol")
LOSSES = np.array([M_H2O, M_N + 3 * M_H, M_C + M_O, M_C + 2 * M_O, M_C + 3 * M_H, M_C + 4 * M_H + M_O])
NAMES = (
    *(f"{d}_{name}" for d in ("one", "two", "three") for name in SITE),
    "retained_contact_2_3",
    "retained_contact_4_5",
    *(f"{direction}_{name}" for direction in ("incoming", "outgoing") for name in GROUPS),
)
WIDTH = len(NAMES)


@njit(cache=True, nogil=True)
def _series(mz, weight, precursor, available, out):
    """Propagate only through compatible *observed* parent → child differences.

    Last available row is the intact molecule. Parent acquisition metadata can
    explain a direct loss, never an outgoing edge for a fictitious observation.
    """
    n = len(mz)
    for k, loss in enumerate(LOSSES):
        start = 0
        for p in range(n + 1):
            if available[p, k] == 0:
                continue
            parent = precursor if p == n else mz[p]
            center = parent - loss
            tol = max(MATCH_ABS, parent * MATCH_PPM * 1e-6)
            while start < p and mz[start] < center - tol:
                start += 1
            child = start
            while child < p and mz[child] <= center + tol:
                # Difference precision is bounded by the parent measurement.
                strength = available[p, k] * max(0.0, 1 - abs(center - mz[child]) / tol)
                source = 1.0 if p == n else min(2.0, np.sqrt(n * weight[p]))
                out[child, 20 + k] += strength * source
                if p != n:
                    out[p, 26 + k] += strength * min(2.0, np.sqrt(n * weight[child]))
                child += 1


@njit(cache=True, nogil=True)
def _join(mz, weight, charge, carrier, carrier_h, precursor, molecule, out):
    """Match the same 64 ion lanes and inclusive tolerances as ion_direction_paths."""
    if not len(mz):
        return
    mass, fm, order, first, following, cuts, indices, lo, hi, ends, site, changed, motifs, stats = molecule
    sign = 1 if charge > 0 else -1
    available = np.zeros((len(mz) + 1, len(LOSSES)), np.float64)
    for kind, _, _, _, strength in motifs[0]:
        available[-1, kind] = max(available[-1, kind], strength)
    totals = np.zeros((len(mz), WIDTH), np.float64)
    for lane in range(ITEMS_V10):
        primary = lane < ITEMS_V8
        k = LANE64_CARRIER[lane]
        if k and not np.isfinite(carrier):
            continue
        h = carrier_h if k else sign
        delta = (carrier if k else sign * M_H) - charge * ELECTRON
        shift = lane // 6 - 3
        loss = LANE64_DO[lane]
        delta += shift * M_H - loss * M_H2O if primary else LANE64_NL_MASS_DELTA[lane]
        direct = primary and loss == 0
        p = 0
        for u in order:
            m = mass[u] + delta
            while p < len(mz) and mz[p] + max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6) < m:
                p += 1
            if p == len(mz):
                break
            if m < mz[p] - max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6):
                continue
            if (
                m <= 1
                or fm[u, I_C] < LANE64_DC[lane]
                or fm[u, I_N] < LANE64_DN[lane]
                or fm[u, I_O] < loss
                or fm[u, I_H] + h < LANE64_DH_LOSS[lane]
            ):
                continue
            for j in range(p, len(mz)):
                tol = max(MATCH_ABS, mz[j] * MATCH_PPM * 1e-6)
                if mz[j] - tol > m:
                    break
                fit = max(0.0, 1 - abs(mz[j] - m) / tol)
                f = first[u]
                while f >= 0:
                    n = int(cuts[f])
                    row = stats[f]
                    if row[0] < 0:
                        summarize(row, lo[f], hi[f], ends, indices[f, :n], site, changed, motifs)
                    d = max(0, n - 1) * len(SITE)
                    for z in range(4):
                        totals[j, d + z] += fit * row[z]
                    if primary:
                        if shift > 0:
                            totals[j, d + 4] += fit * row[4]
                        elif shift < 0:
                            totals[j, d + 5] += fit * row[5]
                    totals[j, 18] += fit * row[6]
                    totals[j, 19] += fit * row[7]
                    if direct:
                        # No second use of a group that may already have left.
                        # Multiple explanations of one parent are alternatives.
                        quality = fit / (1 + 0.5 * abs(shift) + 0.5 * n)
                        for g in range(len(LOSSES)):
                            available[j, g] = max(available[j, g], quality * row[8 + g])
                    f = following[f]
    if abs(charge) == 1:
        _series(mz, weight, precursor, available, totals)
    for i in range(len(mz)):
        for z in range(WIDTH):
            out[i, z] = np.log1p(totals[i, z])


@njit(cache=True, nogil=True)
def _block(block, rows, first_scan, data, obs, out):
    a, b, u, f, atoms, bonds, types, cuts, indices, frag_formula, mass, formulas, lo, hi = data
    off, mz, weight, charge, carrier, carrier_h, precursor = obs
    for i in block:
        graphs = []
        for m in rows[i]:
            ea, eb = slice(a[m], a[m + 1]), slice(b[m], b[m + 1])
            graphs.append((atoms[ea], bonds[eb], types[eb]))
        sites, changed = local_surplus(graphs[0], graphs[1])
        atom_start, edge_start = 0, 0
        for side, m in enumerate(rows[i]):
            graph = graphs[side]
            ends = graph[1]
            site = sites[atom_start : atom_start + len(graph[0])]
            edge = changed[edge_start : edge_start + len(ends)]
            atom_start += len(graph[0])
            edge_start += len(ends)
            motifs = geometry(graph, site)
            slf = slice(f[m], f[m + 1])
            slu = slice(u[m], u[m + 1])
            first = np.full(len(mass[slu]), -1, np.int32)
            following = np.empty(len(cuts[slf]), np.int32)
            for t, formula in enumerate(frag_formula[slf]):
                following[t], first[formula] = first[formula], t
            stats = np.empty((len(following), 8 + len(LOSSES)), np.float64)
            stats[:, 0] = -1
            molecule = (
                mass[slu],
                formulas[slu],
                np.argsort(mass[slu]),
                first,
                following,
                cuts[slf],
                indices[slf],
                lo[slf],
                hi[slf],
                ends,
                site,
                edge,
                motifs,
                stats,
            )
            for j in range(first_scan[i], first_scan[i + 1]):
                sl = slice(off[j], off[j + 1])
                _join(
                    mz[sl],
                    weight[sl],
                    charge[j],
                    carrier[j],
                    carrier_h[j],
                    precursor[j],
                    molecule,
                    out[sl, side],
                )


def descriptors(
    store: MolStore,
    rows: np.ndarray,
    spectra: PackedSpectra,
    scan_ids: np.ndarray,
    peaks: Observations,
    *,
    scans_per_pair: int = 1,
) -> np.ndarray:
    """Evaluate ordered pairs on one scan at a time, reusing molecular geometry across repeats."""
    rows, scan_ids = np.asarray(rows), np.asarray(scan_ids)
    require(
        scans_per_pair in (1, 2)
        and rows.shape == (len(rows), 2)
        and rows.dtype.kind in "iu"
        and scan_ids.shape == (len(rows) * scans_per_pair,)
        and scan_ids.dtype.kind in "iu"
        and ((scan_ids >= 0) & (scan_ids < len(spectra.off) - 1)).all(),
        "expected valid measured scan IDs and two graph rows per pair",
    )
    require(
        not store.computed
        and not store.has_overlay
        and ((rows >= 0) & (rows < len(store))).all()
        and (store.status[rows] < 2).all(),
        "expected stored molecular fragments",
    )
    require(
        peaks.off.shape == (len(scan_ids) + 1,)
        and peaks.off[0] == 0
        and peaks.off[-1] == len(peaks.mz) == len(peaks.weight)
        and (np.diff(peaks.off) >= 0).all(),
        "misaligned observations",
    )
    cols = (*COLUMNS, "frag_lo", "frag_hi")
    for key in cols:
        random_access(store._mapped[key])
    data = tuple(getattr(store, key) for key in cols)
    obs = (
        peaks.off,
        peaks.mz,
        peaks.weight,
        *(
            x[scan_ids]
            for x in (spectra.charge, spectra.carrier_mass, spectra.carrier_h, spectra.precursor_mz)
        ),
    )
    out = np.empty((len(peaks.mz), 2, WIDTH), dtype=np.float32)
    first = np.arange(len(rows) + 1, dtype=np.int64) * scans_per_pair
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    order = np.argsort(rows[:, 0])
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        batches = [
            pool.submit(_block, order[i : i + 128], rows, first, data, obs, out)
            for i in range(0, len(order), 128)
        ]
        for job in batches:
            job.result()
    return out
