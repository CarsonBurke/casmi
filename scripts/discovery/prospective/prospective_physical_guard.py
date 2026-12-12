"""Recording comparison against independent public stores. No chemical annotation reads."""

from __future__ import annotations

from time import process_time
from typing import NamedTuple

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.data import corpus
from scripts.discovery import external_prior_copy as ext
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_frame as raw
from scripts.discovery.prospective_frame import require, sha

ref = ext.ref
RAW_N = 2539608


class Peaks(NamedTuple):
    pmz: np.ndarray
    mode: np.ndarray
    off: np.ndarray
    mz: np.ndarray
    power: np.ndarray


def provenance():
    return dict(
        frame=custody.FRAME_SHA,
        metadata=ext.base.PINS[ext.base.LIB / "meta.parquet"],
        arrays=ext.physical.PHYSICAL,
        helper={
            m.__name__: sha(m.__file__) for m in (ext, ext.match, ext.physical, corpus, raw, custody, ref)
        },
        comparison=sha(__file__),
    )


def verify(q):
    require(
        q.pmz.ndim == q.mode.ndim == q.off.ndim == q.mz.ndim == q.power.ndim == 1
        and len(q.mode) == len(q.pmz) == len(q.off) - 1
        and q.off[0] == 0
        and np.all(q.off[1:] >= q.off[:-1])
        and q.off[-1] == len(q.mz) == len(q.power)
        and np.isfinite(q.pmz).all()
        and (q.pmz > 0).all()
        and np.isin(q.mode, [-1, 0, 1]).all()
        and ext._checked(q.off, q.mz, q.power),
        "invalid measurement axis",
    )
    return q


def physical():
    source = ext.base.LIB / "meta.parquet"
    require(sha(source) == ext.base.PINS[source], "changed public source")
    x = ext.physical._arrays(ext.base.LIB, ext.physical.PHYSICAL)
    meta = pl.read_parquet(source, columns=["mode", "mol_id", "precursor_mz", "n_peaks"])
    owner = meta["mol_id"].to_numpy()
    require(
        len(owner) == ext.base.N
        and owner.max() < ext.base.SIZE
        and np.array_equal(np.diff(x.peak_off), meta["n_peaks"].to_numpy()),
        "wrong donor layout",
    )
    return verify(
        Peaks(
            meta["precursor_mz"].to_numpy().astype(np.float64),
            ext.match.modes(meta["mode"]),
            x.peak_off,
            x.mz,
            x.intensity,
        )
    ), owner


def raw_axis():
    # Integrity only. Neither the raw key nor any molecular labels are selected.
    custody.frame()
    pf = pq.ParquetFile(raw.RAW)
    require(pf.metadata.num_rows == RAW_N, "wrong observation count")
    t = pl.read_parquet(raw.RAW, columns=["precursor_mz", "ionization_mode"])
    pmz = t["precursor_mz"].to_numpy().astype(np.float64)
    mode = (
        t["ionization_mode"]
        .str.to_lowercase()
        .replace_strict({"positive": 1, "negative": -1}, default=0)
        .to_numpy()
        .astype(np.int8)
    )
    return pmz, mode


def views(mask, pmz, mode, *, cleaned):
    """Read peak lists only, after fixing the physical row selection on metadata."""
    pf = pq.ParquetFile(raw.RAW)
    require(len(mask) == RAW_N and mask.dtype == bool and len(pmz) == len(mode) == RAW_N, "bad row selection")
    n = 0
    for batch in pf.iter_batches(
        columns=["ms2_mzs", "ms2_normalized_intensities"],
        batch_size=8192,
        use_threads=False,
    ):
        where = np.flatnonzero(mask[n : n + len(batch)])
        ids = where + n
        n += len(batch)
        if not len(where):
            continue
        pruned = batch.take(where)
        x, y = pruned.columns
        require(
            not x.null_count and not y.null_count and x.offsets.equals(y.offsets),
            "bad peak lists",
        )
        off = x.offsets.to_numpy().astype(np.int64)
        mz, power = x.values.to_numpy(zero_copy_only=False), y.values.to_numpy(zero_copy_only=False)
        p = pmz[ids]
        require(np.isfinite(p).all() and (p > 0).all(), "unresolvable precursor")
        if cleaned:
            arr = corpus.clean_peaks(off, mz, power, p)
        else:
            # Preserve every positive native peak and sort it within its scan.
            arr = corpus._clean_peaks(off, mz, power, p, max(int(np.diff(off).max()), 1), np.inf)
        yield ids, verify(Peaks(p, mode[ids], *arr))
    require(n == len(mask), "short raw stream")


def shifts(sign):
    extra = ref.COPY_ADDUCT_DELTAS_POS if sign > 0 else ref.COPY_ADDUCT_DELTAS_NEG
    return np.r_[0.0, extra, -extra]


def support(q, pmz, mode):
    """Union of all admissible precursor windows, including unknown source modes."""
    maybe = np.zeros(len(pmz), bool)
    for sign in (-1, 1):
        masses = np.sort(q.pmz[q.mode * sign >= 0])
        pos = np.flatnonzero(mode * sign >= 0)
        if not len(masses):
            continue
        for delta in shifts(sign):
            tol = (ref.COPY_PREC if delta == 0 else ref.COPY_ADDUCT_TOL) + 1e-8
            center = pmz[pos] - delta
            ix = np.searchsorted(masses, center - tol)
            maybe[pos] |= (ix < len(masses)) & (masses[ix.clip(max=len(masses) - 1)] <= center + tol)
    return maybe


@nb.njit(cache=True)
def _screen(rows, q, r, ids, sorted_mass, deltas):
    flags = np.zeros(len(rows), np.uint8)
    tested = 0
    for i in range(len(rows)):
        k = rows[i]
        a, b = q.off[k], q.off[k + 1]
        x, y = q.mz[a:b], q.power[a:b]
        full = ref._prep(x, y, np.inf)
        frag = ref._prep(x, y, q.pmz[k] - ref.FRAG_MARGIN)
        for d in deltas:
            tol = (ref.COPY_PREC if d == 0 else ref.COPY_ADDUCT_TOL) + 1.0e-9
            center = q.pmz[k] + d
            lo = np.searchsorted(sorted_mass, center - tol)
            hi = np.searchsorted(sorted_mass, center + tol, side="right")
            for j in range(lo, hi):
                h = ids[j]
                c, e = r.off[h], r.off[h + 1]
                u, v = r.mz[c:e], r.power[c:e]
                tested += 1
                flag = ext.match.processed(x, u, y, v, abs(q.pmz[k] - r.pmz[h]))
                if flag:
                    flags[i] = flag
                elif ext._entropy(full, u, v, np.inf):
                    flags[i] = 4
                elif ext._entropy(frag, u, v, r.pmz[h] - ref.FRAG_MARGIN):
                    flags[i] = 8
                if flags[i]:
                    break
            if flags[i]:
                break
    return flags, tested


def index(r, valid=None):
    out = {}
    for sign in (-1, 1):
        selection = r.mode * sign >= 0
        if valid is not None:
            selection &= valid
        ids = np.flatnonzero(selection)
        ids = ids[np.argsort(r.pmz[ids])]
        out[sign] = (ids, r.pmz[ids], shifts(sign))
    return out


def compare(q, r, postings, *, profile=False):
    veto = np.zeros(len(q.pmz), np.uint8)
    pairs = 0
    for sign in (-1, 1):
        rows = np.flatnonzero(q.mode * sign >= 0)
        if not len(rows):
            continue
        if profile:
            _screen(rows[:0], q, r, *postings[sign])
            start = process_time()
            sample = np.arange(len(rows)) % 32 == 0
            hits, count = _screen(rows[sample], q, r, *postings[sign])
            veto[rows[sample]] |= hits
            pairs += count
            print("Initial band", sign, len(hits), count, process_time() - start, flush=True)
            rows = rows[~sample]
        hits, count = _screen(rows, q, r, *postings[sign])
        veto[rows] |= hits
        pairs += count
    return veto, pairs


def peaks_of(mz, power):
    require(
        not mz.null_count() and not power.null_count() and mz.list.len().equals(power.list.len()),
        "different peak axes",
    )
    off = np.r_[0, mz.list.len().to_numpy().cumsum(dtype=np.int64)]
    x = mz.list.explode(empty_as_null=False).to_numpy().astype(np.float64)
    y = power.list.explode(empty_as_null=False).to_numpy().astype(np.float64)
    require(
        len(x) == len(y) == off[-1] and np.isfinite(x).all() and np.isfinite(y).all() and (y > 0).all(),
        "invalid peak arrays",
    )
    return off, x, y
