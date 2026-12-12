"""Pair physical references with raw scans, then quarantine copies at bag scope."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.data import corpus
from casmi.data.mirrors import PREC, PROCESSED_MIN_PEAKS, subset_copy
from casmi.inverse import analog_memory_exact as exact
from casmi.isoformer.library_copy import SUBSET_PREC_TOL, _equal_peaks
from casmi.retrieval import reflib_v2 as ref
from scripts.discovery import observed_search, prospective
from scripts.discovery import raw_references_library as source
from scripts.discovery.refit_model_data import digest, require, sha


def modes(mode):
    values = mode.str.to_lowercase().replace_strict({"positive": 1, "negative": -1}, default=0)
    require((values != 0).all() and values.null_count() == 0, "unsupported acquisition mode")
    return values.to_numpy().astype(np.int8)


def acquisitions(role, projection):
    path = prospective.load(source.PROSPECTIVE) if role == "prospective" else observed_search.DATA[role][0]
    require(projection.binding["raw"] == digest(path), "changed raw observations")
    cols = [
        "molecule_id",
        "precursor_mz",
        "adduct",
        "ionization_mode",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    raw = pl.read_parquet(path, columns=cols).with_row_index("scan")
    roster = raw.group_by("molecule_id", maintain_order=True).len()
    require(
        np.array_equal(projection.ids, roster["molecule_id"].to_numpy())
        and np.array_equal(projection.observed + projection.unsupported, roster["len"].to_numpy()),
        "changed measured roster",
    )
    groups = (
        raw["molecule_id"]
        .replace_strict(dict(zip(projection.ids.tolist(), range(len(projection.ids)), strict=True)))
        .to_numpy()
    )
    order = np.argsort(groups, kind="stable")
    raw = raw[order]
    owners = groups[order].astype(np.int64)
    mz, power = raw["ms2_mzs"], raw["ms2_normalized_intensities"]
    require(mz.list.len().equals(power.list.len()), "different peak widths")
    off = np.r_[np.int64(0), mz.list.len().to_numpy().cumsum(dtype=np.int64)]
    m, y = [x.explode(empty_as_null=False).to_numpy().astype(np.float64) for x in (mz, power)]
    pmz = raw["precursor_mz"].to_numpy().astype(np.float64)
    mode = modes(raw["ionization_mode"])
    require(
        np.isfinite(pmz).all()
        and (pmz > 0).all()
        and np.isfinite(m).all()
        and np.isfinite(y).all()
        and len(m) == len(y) == off[-1]
        and (y >= 0).all(),
        "unsupported acquisition values",
    )
    # Sorting across scans would change support. Preserve all observed m/z for containment.
    for a, b in zip(off[:-1], off[1:], strict=True):
        if np.any(np.diff(m[a:b]) < 0):
            ix = np.argsort(m[a:b], kind="stable")
            m[a:b], y[a:b] = m[a:b][ix], y[a:b][ix]
    clean = corpus.clean_peaks(off, m, y, pmz)
    return SimpleNamespace(
        owner=owners,
        scan=raw["scan"].to_numpy(),
        mode=mode,
        starts=np.r_[np.int64(0), roster["len"].to_numpy().cumsum(dtype=np.int64)],
        pmz=pmz,
        adduct=raw["adduct"].to_numpy(),
        native=(off, m, y),
        clean=clean,
    )


def windows(x, q, allowed, profile):
    """Only measured same-polarity 10 ppm windows propose a token."""
    chosen = np.ones(len(q.starts) - 1, bool)
    if profile:
        chosen[:] = False
        chosen[np.linspace(0, len(chosen) - 1, 48, dtype=int)] = True
    a, b = [], []
    for sign in (1, -1):
        rows = np.flatnonzero(allowed & (x.is_neg == (sign < 0)))
        masses = x.precursor_mz[rows]
        require((np.diff(masses) >= 0).all(), "unsorted precursor index")
        observed = np.flatnonzero(chosen[q.owner] & (q.mode == sign))
        p = q.pmz[observed]
        d = p * ref.TOL_PPM * 1e-6
        lo, hi = np.searchsorted(masses, p - d), np.searchsorted(masses, p + d, side="right")
        a.append(np.repeat(observed, hi - lo))
        start = np.repeat(lo - (hi - lo).cumsum() + hi - lo, hi - lo)
        b.append(rows[start + np.arange(len(start))])
    return np.concatenate(a), np.concatenate(b)


@njit(cache=True)
def processed(a, b, wa, wb, delta):
    # Deliberately reject even shorter exact mirrors. They carry little independent evidence.
    equal = len(a) == len(b) and len(a) > 0 and delta <= PREC and _equal_peaks(a, b, wa, wb)
    part = (
        delta <= SUBSET_PREC_TOL
        and min(len(a), len(b)) >= PROCESSED_MIN_PEAKS
        and (subset_copy(a, b) or (len(a) == len(b) and subset_copy(b, a)))
    )
    return (1 if equal else 0) | (2 if part else 0)


@njit(cache=True)
def _possible(mz, power, donor):
    """Missing query mass above 2*(1-threshold) excludes an entropy mirror."""
    if not len(donor) or not len(mz):
        return False
    j, missing = 0, 0.0
    for i, mass in enumerate(mz):
        d = max(ref.TOL_DA, ref.TOL_PPM * mass * 1e-6)
        while j < len(donor) and donor[j] < mass - d:
            j += 1
        if j == len(donor) or donor[j] > mass + d:
            missing += power[i]
            if missing > 2 * (1.0 - ref.MIRROR_SIM) + 1e-9:
                return False
    return True


@njit(cache=True)
def _mirror(q, j, r, d):
    a, b = q[0][j], r[0][d]
    x, y = q[1][j], r[1][d]
    if _possible(q[3][a:x], q[4][a:x], r[3][b:y]) and (
        ref._match(q[3][a:x], q[4][a:x], r[3][b:y], r[4][b:y])[0] >= ref.MIRROR_SIM
    ):
        return True
    x, y = q[2][j], r[2][d]
    return (
        _possible(q[5][a:x], q[6][a:x], r[5][b:y])
        and ref._match(q[5][a:x], q[6][a:x], r[5][b:y], r[6][b:y])[0] >= ref.MIRROR_SIM
    )


@njit(cache=True, parallel=True)
def _screen(owners, donor, starts, qpmz, rpmz, raw, clean, peaks, full, trimmed, r):
    """All ions in the bag can veto a candidate, including unsupported carriers."""
    flags = np.zeros(len(donor), np.uint8)
    for i in prange(len(donor)):
        d = donor[i]
        a, b = peaks[0][d], peaks[0][d + 1]
        mz, power = peaks[1][a:b], peaks[2][a:b]
        mask = 0
        for j in range(starts[owners[i]], starts[owners[i] + 1]):
            delta = abs(qpmz[j] - rpmz[d])
            u, v = raw[0][j], raw[0][j + 1]
            w, z = clean[0][j], clean[0][j + 1]
            mask |= processed(raw[1][u:v], mz, raw[2][u:v], power, delta)
            mask |= processed(clean[1][w:z], mz, clean[2][w:z], power, delta)
            if _mirror(full, j, r, d):
                mask |= 4
            if v - u != z - w and _mirror(trimmed, j, r, d):
                mask |= 8
        flags[i] = mask
    return flags


@njit(cache=True, parallel=True)
def _pairs(scans, donor, full, r):
    out = np.zeros((len(donor), 4), np.float64)
    for i in prange(len(donor)):
        j, d = scans[i], donor[i]
        q0, q1 = full[0][j], full[1][j]
        r0, r1 = r[0][d], r[1][d]
        f, m = ref._match(full[3][q0:q1], full[4][q0:q1], r[3][r0:r1], r[4][r0:r1])
        q1, r1 = full[2][j], r[2][d]
        g, n = ref._match(full[5][q0:q1], full[6][q0:q1], r[5][r0:r1], r[6][r0:r1])
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = f, g, m, n
    return out


def _prepare(scans, peaks, pmz):
    off, mz, power = peaks
    return exact.prepare(
        SimpleNamespace(scans=scans, offsets=off, mz=mz, power=power, pmz=pmz),
        np.ones(len(scans), bool),
    )


def siblings(owner, key, src, flags):
    """Never release another same-source scan of a key that copied the observation."""
    group = np.rec.fromarrays([owner, key, src], names="owner,key,source")
    return np.isin(group, group[flags != 0])


def measure(lib, role, projection, *, profile=False):
    q = acquisitions(role, projection)
    s = lib.stage
    allowed = source.allow_for_role(role, projection.ids, lib.allowed, lib.fit)
    qi, rows = windows(s, q, allowed, profile)
    unique, ri = np.unique(rows, return_inverse=True)
    physical = s.spec_orig_row[unique]
    off = lib.peaks.peak_off
    lengths = off[physical + 1] - off[physical]
    require(np.array_equal(lengths, s.peak_off[unique + 1] - s.peak_off[unique]), "changed native peak width")
    k = np.repeat(off[physical] - lengths.cumsum() + lengths, lengths)
    k += np.arange(len(k))
    peaks = (np.r_[np.int64(0), lengths.cumsum()], lib.peaks.mz[k], lib.peaks.intensity[k])
    full = _prepare(np.arange(len(q.pmz)), q.native, q.pmz)
    trimmed = _prepare(np.arange(len(q.pmz)), q.clean, q.pmz)
    donors = _prepare(np.arange(len(unique)), peaks, s.precursor_mz[unique])
    cells, rev = np.unique(q.owner[qi] * len(unique) + ri, return_inverse=True)
    owners, compact = np.divmod(cells, len(unique))
    flags = _screen(
        owners,
        compact,
        q.starts,
        q.pmz,
        s.precursor_mz[unique],
        q.native,
        q.clean,
        peaks,
        full,
        trimmed,
        donors,
    )
    selected = unique[compact]
    veto = siblings(owners, s.mol_metric_key[s.spec_mol[selected]], lib.source[selected], flags)
    keep = flags[rev] == 0
    metrics = _pairs(qi[keep], ri[keep], full, donors)
    require(np.isfinite(metrics).all() and (metrics[:, :2] < ref.MIRROR_SIM).all(), "copy survived")
    row_strength = (metrics[:, 1] >= 0.70) & (metrics[:, 2] >= 4)
    report = dict(
        windows=len(rows),
        donor_scans=len(unique),
        exact_scans=len(cells),
        raw_owners=len(projection.ids),
        candidate_owners=len(np.unique(q.owner[qi])),
        windows_after_row=int(keep.sum()),
        window_owners_after_row=len(np.unique(q.owner[qi[keep]])),
        strong_owners_after_row=len(np.unique(q.owner[qi[keep][row_strength]])),
        any_copy=len(np.unique(owners[flags != 0])),
        mirrors=len(np.unique(owners[(flags & 1) != 0])),
        containment=len(np.unique(owners[(flags & 2) != 0])),
        containment_only=len(np.unique(owners[(flags & 15) == 2])),
        entropy=len(np.unique(owners[(flags & 12) != 0])),
        sibling_only=int((veto & (flags == 0)).sum()),
        eligible=int(allowed.sum()),
        eligible_sha=sha(allowed),
    )
    safe = ~veto[rev[keep]]
    rows, qi, metrics = rows[keep][safe], qi[keep][safe], metrics[safe]
    require(allowed[rows].all(), "withheld token")
    owner = q.owner[qi]
    independent = np.asarray(["enveda" not in x.lower() for x in lib.names])[lib.source[rows]]
    return dict(
        owner=owner.astype(np.int32),
        qscan=q.scan[qi],
        reference=rows.astype(np.int32),
        key=s.mol_metric_key[s.spec_mol[rows]],
        source=lib.source[rows],
        external=independent,
        ppm=((s.precursor_mz[rows] / q.pmz[qi] - 1) * 1e6).astype(np.float32),
        same_carrier=(s.adduct_names[s.spec_adduct[rows]] == q.adduct[qi]),
        carrier=s.spec_adduct[rows],
        energy=s.spec_ce[rows],
        full=metrics[:, 0],
        fragment=metrics[:, 1],
        matched=metrics[:, 2].astype(np.int32),
        matched_fragment=metrics[:, 3].astype(np.int32),
    ), report
