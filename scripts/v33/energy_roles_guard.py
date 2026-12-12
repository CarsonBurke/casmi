"""Guard alternate matched acquisitions before projecting separate fit and held rosters."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import config, njit, set_num_threads

from casmi import receipt, usage
from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval import reflib_v2 as lib
from scripts.v33 import energy_roles as source

ROOT = source.ROOT
NOMINATIONS = "62869731bfc8195994a4c29728a169f70ad4673aa56399c2ae4009f2b48897b2"
PRIORITY = np.array([0, 2, 3, 4, 1])
REJECT = ("cross_role_copy", "partner_copy", "repeat_copy", "exact_repeat", "empty")


@njit(cache=True)
def empty(ids, pmz, off, mz, w):
    result = np.ones(len(ids), np.bool_)
    for i, sid in enumerate(ids):
        for j in range(off[sid], off[sid + 1]):
            if 1 < mz[j] < pmz[sid] - 1.5 and w[j] > 0:
                result[i] = False
                break
    return result


def inventory(frame, sp):
    """One projection from the same signed acquisition rows. No other physical peaks enter the audit."""
    ids = np.ascontiguousarray(frame.select("s", "t").to_numpy()).ravel()
    require(len(np.unique(ids)) == len(ids) and sp.kept[ids].all(), "reused scan")
    ce = sp.ce[ids]
    normalized = np.where(np.isfinite(ce) & (ce > 0), ce, 0.0)
    expected = np.repeat(np.asarray(frame["ce"].to_list(), np.float32), 2, 0)
    require(np.array_equal(normalized, expected), "dose changed")
    for k in ("charge", "adduct_id", "domain_id", "lib_id"):
        require(np.array_equal(getattr(sp, k)[ids], np.repeat(frame[k].to_numpy(), 2)), f"{k} changed")
    root = source.audit.LIBRARY / "spectra_store"
    off = np.load(root / "peak_off.npy", mmap_mode="r")
    start, end = off[ids], off[ids + 1]
    offsets = np.r_[0, np.cumsum(end - start, dtype=np.int64)]

    def gather(name):
        raw = np.load(root / f"{name}.npy", mmap_mode="r")
        random_access(raw)
        values = np.asarray(raw)
        return np.concatenate([values[a:b] for a, b in zip(start, end, strict=True)])

    mz, intensity = gather("mz"), gather("intensity")
    for col in (sp.precursor_mz, sp.mz, sp.w):
        random_access(col)
    zero = empty(ids, sp.precursor_mz, sp.off, sp.mz, sp.w)
    release_random()
    pmz = sp.precursor_mz[ids]
    neg = sp.charge[ids] < 0
    require(np.all((pmz > 0) & np.isfinite(pmz)), "invalid precursor")
    h = hashlib.sha256()
    for array in (ids, pmz, neg, normalized, offsets, mz, intensity, zero):
        h.update(memoryview(array).cast("B"))
    bank = SimpleNamespace(precursor_mz=pmz, is_neg=neg, peak_off=offsets, peak_mz=mz, peak_in=intensity)
    bank._sims = lib.Reflib._sims.__get__(bank)
    return bank, zero, h.hexdigest()


def exact_repeats(bank, priority, selected):
    marks = np.zeros(len(priority), bool)
    first = {}
    for i in np.lexsort((np.arange(len(priority)), ~selected, priority)):
        a, b = bank.peak_off[i : i + 2]
        h = hashlib.blake2b(bank.peak_mz[a:b], digest_size=16)
        h.update(bank.peak_in[a:b])
        key = h.digest()
        if key in first:
            marks[i] = True
        else:
            first[key] = i
    return marks


@njit(cache=True)
def occupancy(off, mz):
    """One bit per 50 mDa bin modulo 4096. Collisions only add candidates."""
    bits = np.zeros((len(off) - 1, 64), np.uint64)
    for i in range(len(bits)):
        for k in range(off[i], off[i + 1]):
            code = int(np.floor(20.0 * mz[k])) & 4095
            bits[i, code // 64] |= np.uint64(1) << np.uint64(code % 64)
    return bits


@njit(cache=True)
def viable(row, mass, weight, order):
    if not len(order):
        return False
    missing = 0.0
    for i in order:
        m = mass[i]
        tol = max(lib.TOL_DA, lib.TOL_PPM * m * 1e-6)
        low = int(np.floor((m - tol - 1e-8) * 20))
        high = int(np.floor((m + tol + 1e-8) * 20))
        for key in range(low, high + 1):
            if row[(key & 4095) // 64] & (np.uint64(1) << np.uint64(key & 63)):
                break
        else:
            missing += weight[i]
            if missing > 2 * (1 - lib.COPY_SIM) + 1e-9:
                return False
    return True


@njit(cache=True)
def possible_bins(bits, refs, f_mz, f_p, g_mz, g_p):
    """Conservative prefix of the same entropy upper bound as lib._possible_copies."""
    keep = np.zeros(len(refs), np.bool_)
    a, b = np.argsort(-f_p), np.argsort(-g_p)
    for i, r in enumerate(refs):
        keep[i] = viable(bits[r], f_mz, f_p, a) or viable(bits[r], g_mz, g_p, b)
    return keep


def possible(bits, prepared, index, refs):
    """Use the shared upper bound to avoid allocating an adduct tensor on impossible edges."""
    a, b = prepared.f_off[index : index + 2]
    c, d = prepared.g_off[index : index + 2]
    return possible_bins(
        bits,
        refs,
        prepared.f_mz[a:b],
        prepared.f_p[a:b],
        prepared.g_mz[c:d],
        prepared.g_p[c:d],
    )


def copy_edges(bank, groups, priority, batch=1024):
    """Use only earlier measurements of this pair or independent lower-priority folds."""
    n = len(groups)
    bits = occupancy(bank.peak_off, bank.peak_mz)
    start = groups.searchsorted(groups)
    require(np.all(groups[1:] >= groups[:-1]) and np.array_equal(priority[::2], priority[1::2]), "bad groups")
    require(np.array_equal(groups[::2], groups[1::2]), "unpaired acquisition")
    flags = {k: np.zeros(n, bool) for k in ("cross_role_copy", "guard_target", "repeat_copy", "partner_copy")}
    count = 0
    survivors = 0
    for rank in np.unique(priority):
        for neg, shifts in ((False, lib.COPY_ADDUCT_DELTAS_POS), (True, lib.COPY_ADDUCT_DELTAS_NEG)):
            measure = np.flatnonzero((priority == rank) & (bank.is_neg == neg))
            lower = np.flatnonzero((priority > rank) & (bank.is_neg == neg))
            order = lower[bank.precursor_mz[lower].argsort()]
            pmz = bank.precursor_mz[order]
            delta = np.r_[0.0, -shifts, shifts]
            tol = np.full(len(delta), lib.COPY_ADDUCT_TOL + 1e-9)
            tol[0] = lib.COPY_PREC + 1e-9
            for j in range(0, len(measure), batch):
                block = measure[j : j + batch]
                scans = []
                for i in block:
                    sl = slice(bank.peak_off[i], bank.peak_off[i + 1])
                    scans.append(lib.Scan(bank.peak_mz[sl], bank.peak_in[sl], bank.precursor_mz[i], neg))
                query = lib.prepare(scans)
                centers = bank.precursor_mz[block, None] + delta
                lo, hi = pmz.searchsorted(centers - tol), pmz.searchsorted(centers + tol, "right")
                for z, i in enumerate(block):
                    prior = np.arange(start[i], i - (i % 2), dtype=np.int64)
                    parts = [order[a:b] for a, b in zip(lo[z], hi[z], strict=True) if b > a]
                    refs = np.concatenate(([i ^ 1], prior, *parts))
                    count += len(refs)
                    refs = refs[possible(bits, query, z, refs)]
                    if not len(refs):
                        continue
                    survivors += len(refs)
                    found = refs[lib.is_query_copy_mask(bank, query, refs, scan_idx=z)]
                    if not len(found):
                        continue
                    cross = found[priority[found] > rank]
                    if len(cross):
                        flags["cross_role_copy"][cross] = True
                        flags["guard_target"][i] = True
                    same = found[groups[found] == groups[i]]
                    flags["partner_copy"][i] = (same == (i ^ 1)).any()
                    flags["repeat_copy"][i] = (same // 2 < i // 2).any()
        if n > 10000:
            print("guarded", rank, count, survivors, usage.process(), flush=True)
    return flags, {"indexed": int(count), "bound_pass": int(survivors)}


def guard(frame, bank, zero):
    priority = np.repeat(PRIORITY[frame["fold"].to_numpy()], 2)
    groups = np.repeat(frame["pair"].to_numpy(), 2)
    flags, stats = copy_edges(bank, groups, priority)
    flags["empty"] = zero
    flags["exact_repeat"] = exact_repeats(bank, priority, np.repeat(frame["selected"].to_numpy(), 2))
    out = frame.with_columns(*(pl.Series(k, x.reshape(-1, 2).any(1)) for k, x in flags.items()))
    out = out.with_columns((~pl.any_horizontal(*REJECT)).alias("eligible"))
    return out, stats


def project(rows, name):
    require(name in ("fit", "held"), "unknown role")
    table = rows.filter((pl.col("fold") == 0) if name == "held" else (pl.col("fold") != 0))
    require(table.filter("selected")["pair"].is_unique().all(), "anchor loss")
    require(table.filter("selected").height == table["pair"].n_unique(), "missing anchor")
    return table


def main():
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    require(not (ROOT / "guard.json").exists(), "guard already issued")
    doc = json.loads(checked(ROOT / "nominations.json", NOMINATIONS).read_bytes())
    require(receipt.file_digest(Path(source.__file__)) == doc["source"], "changed nomination protocol")
    frame = pl.read_parquet(checked(ROOT / "nominations.parquet", doc["rows"]["sha256"]))
    bank, zero, physical = inventory(frame, PackedSpectra.load(source.audit.SPECTRA))
    require(physical == "f52c54c835d9a16bcff235d16acb10703237afd8ab7814387f14350a55e33e9e", "physical drift")
    print("raw projection", physical, usage.process(), flush=True)
    rows, stats = guard(frame, bank, zero)
    print("guards", stats, usage.process(), flush=True)
    groups = source.census(rows.filter("eligible"))
    rejected = {}
    roles = {}
    bindings = {
        "nominations": NOMINATIONS,
        "physical": physical,
        "cohort": source.audit.PAIR,
        "guard": receipt.file_digest(Path(__file__)),
        "copy": receipt.file_digest(Path(lib.__file__)),
    }
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for name in ("fit", "held"):
            table = project(rows, name)
            path = stage / f"{name}.parquet"
            table.write_parquet(path)
            counts = {k: int(table[k].sum()) for k in (*REJECT, "guard_target")}
            counts["ineligible_selected"] = int(table.filter(pl.col("selected") & ~pl.col("eligible")).height)
            counts["excluded"] = int((~table["eligible"]).sum())
            rejected[name] = counts
            proof = path.with_suffix(".json")
            receipt.write(
                proof,
                {
                    **bindings,
                    "role": name,
                    "artifact": receipt.file_digest(path),
                    "eligible": groups[name],
                    "guards": counts,
                },
            )
            roles[name] = receipt.file_digest(proof)
        report = {
            **bindings,
            "groups": groups,
            "roles": roles,
            "rejected": rejected,
            "comparisons": stats,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(stage / "guard.json", report)
        for filename in ("fit.parquet", "held.parquet", "fit.json", "held.json", "guard.json"):
            target = ROOT / filename
            require(not target.exists(), "role already exists")
            (stage / filename).rename(target)
    print(receipt.file_digest(ROOT / "guard.json"), report)


if __name__ == "__main__":
    main()
