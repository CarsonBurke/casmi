"""A complete owner graph for exact and processed native recordings.

Every compared pair has the same polarity. For each query mass band, an
equal-list or containing donor must have a native peak in at least one
hashed bucket occupied by that band. Both orientations are evaluated when
lengths agree, even on floating-point boundaries. Hash collisions only add
work. No assignment, eligible roster or control data participates.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.data.mirrors import PREC, PROCESSED_MIN_PEAKS, TOL, subset_copy
from casmi.isoformer.library_copy import SUBSET_PREC_TOL, _equal_peaks, _root
from scripts.discovery import deployment_capacity as cap
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_copy as guard
from scripts.discovery import multiplex_screen as bitmap
from scripts.discovery.lineage_core import _popcount
from scripts.discovery.prospective_frame import require, sha

ROOT = cap.ROOT / "recordings"
RULES = dict(prec=PREC, peaks=PROCESSED_MIN_PEAKS, tolerance=TOL, subset_prec=SUBSET_PREC_TOL)


@nb.njit(cache=True)
def _validated(off, mz, intensity):
    if not guard._checked(off, mz, intensity):
        return False
    for i in range(len(off) - 1):
        valid = False
        for j in range(off[i], off[i + 1]):
            if mz[j] <= 0:
                return False
            valid |= intensity[j] > 0
        if not valid:
            return False
    return True


def verify(data, owners, size, spans, pmz, mode):
    off, mz, intensity = data
    n = len(pmz)
    require(
        owners.dtype.kind in "iu"
        and pmz.dtype == np.dtype("<f8")
        and n > 0
        and len(owners) == len(spans) == len(mode) == n
        and len(off) == n + 1
        and owners.max() < size
        and owners.min() >= 0
        and np.all((mode == 1) | (mode == -1))
        and np.isfinite(pmz).all()
        and (pmz > 0).all()
        and off[0] == 0
        and off[-1] == len(mz) == len(intensity)
        and spans.min() > 0
        and np.array_equal(np.diff(off), spans)
        and _validated(off, mz, intensity),
        "invalid physical owner or acquisition",
    )


def source():
    path = base.LIB / "meta.parquet"
    require(sha(path) == base.PINS[path] and path.resolve() == path.absolute(), "wrong source")
    table = pl.read_parquet(path, columns=["mol_id", "n_peaks", "precursor_mz", "mode"])
    pmz = table["precursor_mz"].to_numpy()
    owners = table["mol_id"].to_numpy()
    mode = guard.match.modes(table["mode"])
    mapped = guard.physical._arrays(base.LIB, guard.physical.PHYSICAL)
    data = mapped.peak_off, mapped.mz, mapped.intensity
    require(len(table) == base.N, "wrong measurement inventory")
    verify(data, owners, base.SIZE, table["n_peaks"].to_numpy(), pmz, mode)
    return owners, pmz, mode, data


@nb.njit(cache=True)
def _anchors(mz):
    m = min(len(mz), 8)
    lo = np.empty(m, np.int32)
    hi = np.empty(m, np.int32)
    for i in range(m):
        x = mz[(len(mz) - 1) * i // max(1, m - 1)]
        lo[i] = int(np.floor((x - TOL - 1e-9) * bitmap.SCALE)) & (bitmap.BINS - 1)
        hi[i] = int(np.floor((x + TOL + 1e-9) * bitmap.SCALE)) & (bitmap.BINS - 1)
    return lo, hi


@nb.njit(cache=True)
def _mask(index, first, last, lo, hi, out):
    out[first:last] = bitmap.ALL
    for j in range(len(lo)):
        base = index[lo[j]]
        if hi[j] == lo[j]:
            for k in range(first, last):
                out[k] &= base[k]
        else:
            other = index[hi[j]]
            for k in range(first, last):
                out[k] &= base[k] | other[k]


@nb.njit(cache=True)
def directed(a, b, left, right, delta):
    if len(b) < len(a):
        return False
    if len(a) == len(b) and delta <= PREC and _equal_peaks(a, b, left, right):
        return True
    return delta <= SUBSET_PREC_TOL and len(a) >= PROCESSED_MIN_PEAKS and subset_copy(a, b)


@nb.njit(cache=True)
def _one(q, order, sorted_mass, bits, parent, owners, pmz, off, mz, power):
    a, b = off[q], off[q + 1]
    x, y = mz[a:b], power[a:b]
    lo, hi = _anchors(x)
    start = np.searchsorted(sorted_mass, pmz[q] - PREC - 1e-9)
    stop = np.searchsorted(sorted_mass, pmz[q] + PREC + 1e-9, side="right")
    mask = np.empty(bitmap.TILE, np.uint64)
    checked = 0
    connected = 0
    here = _root(parent, owners[q])
    for t in range(start // bitmap.WIDTH, (stop + bitmap.WIDTH - 1) // bitmap.WIDTH):
        low = max(0, (start - t * bitmap.WIDTH) // 64)
        high = min(bitmap.TILE, (stop - t * bitmap.WIDTH + 63) // 64)
        _mask(bits[t], low, high, lo, hi, mask)
        for word in range(low, high):
            first = t * bitmap.WIDTH + word * 64
            candidates = mask[word]
            while candidates:
                bit = candidates & (~candidates + bitmap.ONE)
                j = first + np.int64(_popcount(bit - bitmap.ONE))
                candidates ^= bit
                if j < start or j >= stop:
                    continue
                r = order[j]
                other = _root(parent, owners[r])
                if here == other:
                    continue
                c, d = off[r], off[r + 1]
                delta = abs(pmz[q] - pmz[r])
                if d - c < b - a or (d - c != b - a and delta > SUBSET_PREC_TOL):
                    continue
                checked += 1
                if directed(x, mz[c:d], y, power[c:d], delta):
                    parent[max(here, other)] = min(here, other)
                    here = min(here, other)
                    connected += 1
    return stop - start, checked, connected


@nb.njit(cache=True, parallel=True)
def _pass(rows, order, sorted_mass, bits, roots, owners, pmz, off, mz, power):
    pairs = 0
    charged = 0
    connected = 0
    for i in nb.prange(len(rows)):
        parent = roots[nb.get_thread_id()]
        a, b, c = _one(rows[i], order, sorted_mass, bits, parent, owners, pmz, off, mz, power)
        pairs += a
        charged += b
        connected += c
    return pairs, charged, connected


@nb.njit(cache=True)
def exhaustive(rows, order, sorted_mass, roots, owners, pmz, off, mz, power):
    checked = 0
    for q in rows:
        a, b = off[q], off[q + 1]
        start = np.searchsorted(sorted_mass, pmz[q] - PREC - 1e-9)
        stop = np.searchsorted(sorted_mass, pmz[q] + PREC + 1e-9, side="right")
        for j in range(start, stop):
            r = order[j]
            left, right = _root(roots, owners[q]), _root(roots, owners[r])
            if left == right:
                continue
            c, d = off[r], off[r + 1]
            delta = abs(pmz[q] - pmz[r])
            checked += 1
            if directed(mz[a:b], mz[c:d], power[a:b], power[c:d], delta):
                roots[max(left, right)] = min(left, right)
    return checked


@nb.njit(cache=True)
def combine(groups):
    result = groups[0].copy()
    for group in groups[1:]:
        for i in range(len(group)):
            if group[i] != i:
                x, y = _root(result, i), _root(result, group[i])
                result[max(x, y)] = min(x, y)
    for i in range(len(result)):
        result[i] = _root(result, i)
    return result


def close(owners, pmz, mode, data, size):
    require(2.1 * TOL * bitmap.SCALE < 1, "incomplete occupancy rule")
    roots = np.tile(np.arange(size, dtype=np.int32), (nb.get_num_threads(), 1))
    log = []
    for sign in (1, -1):
        ids = np.flatnonzero(mode == sign)
        if not len(ids):
            continue
        order = ids[np.argsort(pmz[ids])]
        mass = pmz[order]
        t = process_time()
        index = bitmap.index(order, *data[:2])
        info = dict(mode=sign, rows=len(ids), index_cpu=process_time() - t, bytes=index.nbytes)
        args = (order, mass, index, roots, owners, pmz, *data)
        _pass(order[:0], *args)
        sample = order[::4096]
        t = process_time()
        brute = roots[0].copy()
        _pass(sample, *args)
        # Independent sample reference begins from the previously completed sign.
        count = exhaustive(sample, order, mass, brute, owners, pmz, *data)
        require(np.array_equal(combine(roots), combine(brute[None])), "physical copy parity")
        info.update(parity=len(sample), exhaustive=count, parity_cpu=process_time() - t)
        print("Profile", info, flush=True)
        # The first 1/128th of each polarity is an actual cost measurement.
        mask = np.arange(len(order)) % 128 == 0
        mask[::4096] = False
        done = mask.copy()
        done[::4096] = True
        for label, subset in (("early", mask), ("rest", ~done)):
            t = process_time()
            work = _pass(order[subset], *args)
            info[label] = dict(
                rows=int(subset.sum()), pairs=work[0], exact=work[1], unions=work[2], cpu_s=process_time() - t
            )
            print(label, info[label], flush=True)
        del args, index
        before = combine(roots)
        roots[:] = before
        log.append(info)
    return combine(roots), log


def issue(scope):
    require(not ROOT.exists(), "recording graph exists")
    owners, pmz, mode, data = source()
    for p, pin in cap.LEDGER.items():
        cap.multiplex.file(p, pin)
    initial, work = close(owners, pmz, mode, data, base.SIZE)
    edges = cap.ledger(owners)
    result = cap.merge(initial, edges).astype(np.int32)
    sizes = np.bincount(result)
    require(
        np.array_equal(result[result], result)
        and (result <= np.arange(len(result))).all()
        and (result[initial] == result).all()
        and all(np.array_equal(result[a], result[b]) for a, b in edges),
        "lost contact",
    )
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as d:
        p = Path(d) / "output"
        p.mkdir()
        np.save(p / "components.npy", result, allow_pickle=False)
        doc = dict(
            schema="casmi.public.recordings.v1",
            role="custody",
            allow_training=False,
            allow_evaluation=False,
            allow_promotion=False,
            rules=RULES,
            scans=len(owners),
            owners=len(result),
            components=int((sizes > 0).sum()),
            multiple=int(sizes[sizes > 1].sum()),
            largest=int(sizes.max()),
            native=len(np.unique(initial)),
            metadata=base.PINS[base.LIB / "meta.parquet"],
            physical=guard.physical.PHYSICAL,
            ledger={str(k): v for k, v in cap.LEDGER.items()},
            work=work,
            output=sha(p / "components.npy"),
            producer=sha(__file__),
            code={m.__name__: sha(m.__file__) for m in (cap, bitmap, guard.mirrors, guard.library_copy)},
            process=usage.process(),
            cost=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(ROOT)
    print(
        sha(ROOT / "receipt.json"),
        doc["output"],
        doc["components"],
        doc["multiple"],
        doc["largest"],
        usage.process(),
        flush=True,
    )


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as budget:
        issue(budget)
    print(budget.report())
