"""Veto acquisition contacts for independent suffix families. Custodian only."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numba as nb
import numpy as np
import polars as pl

from casmi import spectral, usage
from casmi.compile_cache import grant
from casmi.data import mirrors
from casmi.isoformer import library_copy
from casmi.retrieval import reflib_v2 as ref
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_family as family
from scripts.discovery import raw_references_library as physical
from scripts.discovery import raw_references_match as match
from scripts.discovery.prospective_frame import require, sha

ROOT = base.ROOT / "copy"
FAMILY = "7d2db5826bbf03f06e2164459323a7075bdc274d5b57eb0f3270d063e4b8760b"


def manifest():
    return dict(
        producer=sha(__file__),
        code={m.__name__: sha(m.__file__) for m in (physical, match, spectral, mirrors, library_copy, ref)},
        family=FAMILY,
        physical=physical.PHYSICAL,
        role="independent_measurements",
        allow_promotion=False,
        allow_evaluation=False,
    )


def load_family():
    family.verify()
    receipt = family.ROOT / "receipt.json"
    path = family.ROOT / "components.npz"
    require(receipt.resolve() == receipt.absolute() and sha(receipt) == FAMILY, "wrong chemistry receipt")
    doc = json.loads(receipt.read_text())
    require(
        path.resolve() == path.absolute()
        and sha(path) == doc["components"]
        and doc["inputs"] == family.sources(),
        "changed family graph",
    )
    with np.load(path, allow_pickle=False) as f:
        groups, fit = f["family"], f["fit"]
    require(
        groups.dtype == np.int32
        and fit.dtype == bool
        and groups.shape == fit.shape == (base.SIZE - base.PREFIX,),
        "wrong component axis",
    )
    return groups, fit, doc["counts"]


@nb.njit(cache=True)
def _possible(mz, power, raw):
    # Upper bound from match contributions ≤ half of the combined matched mass.
    # Widen ppm for the reversed orientation. The centroid always keeps a native m/z.
    if not len(mz) or not len(raw):
        return False
    rel = ref.TOL_PPM * 1e-6
    missing, j = 0.0, 0
    for i, u in enumerate(mz):
        tol = max(ref.TOL_DA, rel * u / (1.0 - rel)) + 1e-9
        while j < len(raw) and raw[j] < u - tol:
            j += 1
        if j == len(raw) or raw[j] > u + tol:
            missing += power[i]
            if missing > 2.0 * (1.0 - ref.MIRROR_SIM) + 1e-9:
                return False
    return True


@nb.njit(cache=True)
def _entropy(query, mz, weight, cut):
    a, x = query
    if not _possible(a, x, mz):
        return False
    b, y = ref._prep(mz, weight, cut)
    return ref._match(a, x, b, y)[0] >= ref.MIRROR_SIM or ref._match(b, y, a, x)[0] >= ref.MIRROR_SIM


@nb.njit(cache=True)
def _checked(off, mz, power):
    for i in range(len(off) - 1):
        for j in range(off[i], off[i + 1]):
            if (
                not np.isfinite(mz[j])
                or not np.isfinite(power[j])
                or power[j] < 0
                or (j > off[i] and mz[j] < mz[j - 1])
            ):
                return False
    return True


@nb.njit(cache=True)
def _one(q, ids, sorted_mass, shifts, pmz, owner, off, mz, power):
    a, b = off[q], off[q + 1]
    x, y = mz[a:b], power[a:b]
    full = ref._prep(x, y, np.inf)
    frag = ref._prep(x, y, pmz[q] - ref.FRAG_MARGIN)
    seen = 0
    for d in shifts:
        # Conservative rounding at exact tolerance. No second gate can miss a copy.
        tol = (ref.COPY_PREC if d == 0 else ref.COPY_ADDUCT_TOL) + 1e-9
        center = pmz[q] + d
        lo = np.searchsorted(sorted_mass, center - tol)
        hi = np.searchsorted(sorted_mass, center + tol, side="right")
        for k in range(lo, hi):
            r = ids[k]
            if owner[r] == owner[q]:
                continue
            seen += 1
            c, e = off[r], off[r + 1]
            u, v = mz[c:e], power[c:e]
            delta = abs(pmz[q] - pmz[r])
            flag = match.processed(x, u, y, v, delta)
            if flag:
                return flag, seen
            if _entropy(full, u, v, np.inf):
                return 4, seen
            if _entropy(frag, u, v, pmz[r] - ref.FRAG_MARGIN):
                return 8, seen
    return 0, seen


@nb.njit(cache=True, parallel=True)
def _screen(rows, ids, sorted_mass, shifts, pmz, owner, off, mz, power):
    flags = np.empty(len(rows), np.uint8)
    tested = np.empty(len(rows), np.int64)
    for i in nb.prange(len(rows)):
        flags[i], tested[i] = _one(rows[i], ids, sorted_mass, shifts, pmz, owner, off, mz, power)
    return flags, tested


def screen(chosen, pmz, mode, owner, peaks):
    flags = np.zeros(len(chosen), np.uint8)
    audit = []
    for sign, deltas in ((1, ref.COPY_ADDUCT_DELTAS_POS), (-1, ref.COPY_ADDUCT_DELTAS_NEG)):
        ids = np.flatnonzero(mode == sign)
        ids = ids[np.argsort(pmz[ids])]
        rows = ids[chosen[ids]]
        if not len(rows):
            continue
        mass = pmz[ids]
        shifts = np.r_[0.0, deltas, -deltas]
        sample = np.arange(len(rows)) % 32 == 0
        args = (ids, mass, shifts, pmz, owner, *peaks)
        _screen(rows[:0], *args)
        t = process_time()
        for part in (sample, ~sample):
            target = rows[part]
            flags[target], count = _screen(target, *args)
            consumed = process_time() - t
            audit.append(dict(mode=sign, scans=len(target), pairs=int(count.sum()), cpu_s=consumed))
            print("Band", audit[-1], flush=True)
            t = process_time()
    return flags, audit


def veto(group, flag, owner, pool):
    implicated = group[owner[flag != 0]]
    require((implicated >= 0).all(), "external contact outside selected families")
    return pool & ~np.isin(group, implicated)


def publish(scope):
    require(not ROOT.exists(), "copy controls already issued")
    t = perf_counter()
    proof = manifest()
    groups, fit, counts = load_family()
    metadata = pl.read_parquet(
        base.LIB / "meta.parquet", columns=["mol_id", "n_peaks", "mode", "precursor_mz"]
    )
    owner = metadata["mol_id"].to_numpy()
    pmz = metadata["precursor_mz"].to_numpy()
    mode = match.modes(metadata["mode"])
    x = physical._arrays(base.LIB, physical.PHYSICAL)
    peaks = x.peak_off, x.mz, x.intensity
    require(
        len(owner) == base.N
        and len(x.peak_off) == base.N + 1
        and owner.max() < base.SIZE
        and np.array_equal(np.diff(x.peak_off), metadata["n_peaks"].to_numpy())
        and x.peak_off[0] == 0
        and x.peak_off[-1] == len(x.mz) == len(x.intensity)
        and np.isfinite(pmz).all()
        and (pmz > 0).all()
        and _checked(*peaks),
        "invalid physical mass axis",
    )
    # Check all scans of all suffix members in any eligible family, even if a
    # sibling was ineligible because of source, resolution or ambiguous labels.
    total = np.r_[np.full(base.PREFIX, -1, np.int32), groups]
    clean = family.clean(base.roster())
    rows = clean["scan_id"].to_numpy()
    require(np.array_equal(owner[rows], clean["mol_id"].to_numpy()), "B4 mapping")
    active = total[owner[rows]]
    pool = np.isin(total, np.unique(active[active >= 0]))
    strict = np.r_[np.zeros(base.PREFIX, bool), ~fit]
    require(
        pool[owner[rows]].sum() == counts["with_fit"]["scans"]
        and (pool & strict)[owner[rows]].sum() == counts["strict"]["scans"],
        "changed cohorts",
    )
    hits, work = screen(pool[owner], pmz, mode, owner, peaks)
    keep = veto(total, hits, owner, pool)
    require(not (keep[owner] & (hits != 0)).any() and not keep[: base.PREFIX].any(), "incomplete veto")
    counts = {
        k: dict(
            owners=len(np.unique(owner[rows][mask[owner[rows]]])),
            scans=int(mask[owner[rows]].sum()),
            families=len(np.unique(total[mask])),
        )
        for k, mask in (("with_fit", keep), ("strict", keep & strict))
    }
    work = dict(
        total_rows=int(pool[owner].sum()),
        owner_hits=len(np.unique(owner[hits != 0])),
        first_hit=np.bincount(hits[hits != 0], minlength=9).tolist(),
        bands=work,
    )
    require(manifest() == proof, "changed copy producer")
    with TemporaryDirectory(dir=ROOT.parent) as d:
        p = Path(d) / "out"
        p.mkdir()
        np.save(p / "veto.npy", ~keep[base.PREFIX :], allow_pickle=False)
        doc = dict(
            schema="casmi.external.copy.v1",
            inputs=proof,
            work=work,
            counts=counts,
            veto=sha(p / "veto.npy"),
            elapsed=perf_counter() - t,
            process=usage.process(),
            scope=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(ROOT)
    print(counts, work, sha(ROOT / "receipt.json"), usage.process(), flush=True)


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
