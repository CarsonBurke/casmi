"""Bound owner-level B4 capacity after assignment-independent acquisition exclusion.

Never a training release. Exact and processed matches are mandatory. The
extra full/fragment similarity is a separate capacity sensitivity only.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numba as nb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import deployment_recordings as native
from scripts.discovery import multiplex_screen as bitmap
from scripts.discovery import prospective_b4_chemistry as controls
from scripts.discovery import prospective_families as groups
from scripts.discovery import prospective_physical_guard as obs
from scripts.discovery.prospective_frame import require, sha

ROOT = controls.OUTPUT / "release"
SOURCE = native.cap.ROOT / "recordings"
CAPACITY = "cee165ef0cbbb9fcfa30061c7b0b2c297e446a66e8205f29bc55892d3b5a8bff"
UPSTREAM = "9f75b4b90b1af7f335684bb2f2a1a2df8e47ffb5737b4e78f844c2cadcd9d6f6"
GRAPH = "a275d9139428ef9e8a5765d569f274576d65d5516b0f2a74a11e11ac8877312b"
N = controls.N
guard = obs.ext
ref = obs.ref
custody = controls.custody


def binding():
    return dict(
        **controls.controls.DENY,
        capacity=CAPACITY,
        upstream=UPSTREAM,
        graph=GRAPH,
        metadata=custody.PINS[custody.META],
        physical=obs.provenance(),
        operator=sha(__file__),
        bitmap=sha(bitmap.__file__),
        native=sha(native.__file__),
        role="B4 aggregate diagnostic capacity only",
        all_raw_untagged=True,
    )


def combined(chem, acquisitions):
    """Equivalence closure on the union, including bridges across the two graphs."""
    n = len(chem)
    require(acquisitions.shape == chem.shape == (n,), "misaligned components")
    ids = np.arange(n)
    return groups.closure(n, [groups.links(ids, c) for c in (chem, acquisitions)])


def inputs():
    measured = json.loads(custody.bound(controls.OUTPUT / "chemistry.json", CAPACITY))
    graph = json.loads(custody.bound(SOURCE / "receipt.json", UPSTREAM))
    require(
        measured["binding"] == controls.provenance()
        and graph["producer"] == sha(native.__file__)
        and graph["output"] == GRAPH
        and graph["physical"] == guard.physical.PHYSICAL
        and graph["rules"]
        == dict(
            prec=native.PREC,
            peaks=native.PROCESSED_MIN_PEAKS,
            tolerance=native.TOL,
            subset_prec=native.SUBSET_PREC_TOL,
        )
        and all(not graph[k] for k in controls.controls.DENY),
        "changed upstream",
    )
    rec = np.load(BytesIO(custody.bound(SOURCE / "components.npy", GRAPH)), allow_pickle=False)
    require(
        rec.shape == (N,)
        and rec.dtype == np.int32
        and rec.min() >= 0
        and (rec <= np.arange(N)).all()
        and np.array_equal(rec[rec], rec)
        and len(np.unique(rec)) == graph["components"] == 290004,
        "invalid recording closure",
    )
    chem, deny, counts = controls.stages()
    require(counts == measured["counts"], "different upstream counts")
    roots = combined(chem, rec)
    return roots, groups.touches(roots, deny)


def missing():
    require(sha(custody.META) == custody.PINS[custody.META], "changed physical prefix")
    raw_id = pl.read_parquet(custody.META, columns=["spec_id"])["spec_id"].to_numpy()
    require(
        len(raw_id) == controls.BASE.ROW and raw_id.min() >= 0 and raw_id.max() < obs.RAW_N, "wrong prefix"
    )
    active = np.ones(obs.RAW_N, bool)
    active[raw_id] = False
    require(active.sum() == obs.RAW_N - len(raw_id) == 354832, "duplicated physical axis")
    return active


@nb.njit(cache=True)
def _audit(rows, q, r, order, sorted_mass, shifts, bits, out, brute):
    """Take all hard and entropy contacts, including multiple hits for one row."""
    full_bits = np.empty(bitmap.TILE, np.uint64)
    frag_bits = np.empty_like(full_bits)
    hard_bits = np.empty_like(full_bits)
    tmp = np.empty_like(full_bits)
    visited = 0
    charged = 0
    for i in rows:
        a, b = q.off[i], q.off[i + 1]
        if a == b:
            continue
        x = q.mz[a:b]
        y = q.power[a:b]
        anchor_l, anchor_h = native._anchors(x)
        full = ref._prep(x, y, np.inf)
        frag = ref._prep(x, y, q.pmz[i] - ref.FRAG_MARGIN)
        vf = bitmap.gates(*full)
        vg = bitmap.gates(*frag)
        left = np.searchsorted(sorted_mass, q.pmz[i] - native.SUBSET_PREC_TOL - 1e-9)
        right = np.searchsorted(sorted_mass, q.pmz[i] + native.SUBSET_PREC_TOL + 1e-9, side="right")
        for d in shifts:
            tol = (ref.COPY_PREC if d == 0 else ref.COPY_ADDUCT_TOL) + 1e-9
            centre = q.pmz[i] + d
            start = np.searchsorted(sorted_mass, centre - tol)
            stop = np.searchsorted(sorted_mass, centre + tol, side="right")
            visited += stop - start
            for t in range(start // bitmap.WIDTH, (stop + bitmap.WIDTH - 1) // bitmap.WIDTH):
                low = max(0, (start - t * bitmap.WIDTH) // 64)
                high = min(bitmap.TILE, (stop - t * bitmap.WIDTH + 63) // 64)
                if not brute:
                    bitmap._gate(bits[t], vf, low, high, full_bits, tmp)
                    bitmap._gate(bits[t], vg, low, high, frag_bits, tmp)
                    if d == 0:
                        native._mask(bits[t], low, high, anchor_l, anchor_h, hard_bits)
                for w in range(low, high):
                    begin = t * bitmap.WIDTH + w * 64
                    # Short physical spectra need not contain all anchors of
                    # a longer source. Always check the entire subset range.
                    if brute or (d == 0 and begin < right and begin + 64 > left):
                        candidates = bitmap.ALL
                    else:
                        candidates = full_bits[w] | frag_bits[w]
                        if d == 0:
                            candidates |= hard_bits[w]
                    while candidates:
                        bit = candidates & (~candidates + bitmap.ONE)
                        pos = begin + np.int64(native._popcount(bit - bitmap.ONE))
                        candidates ^= bit
                        if pos < start or pos >= stop:
                            continue
                        j = order[pos]
                        c, e = r.off[j], r.off[j + 1]
                        u = r.mz[c:e]
                        v = r.power[c:e]
                        delta = abs(q.pmz[i] - r.pmz[j])
                        charged += 1
                        if d == 0 and (
                            native.directed(x, u, y, v, delta) or native.directed(u, x, v, y, delta)
                        ):
                            out[j] |= 1
                        if guard._entropy(full, u, v, np.inf) or guard._entropy(
                            frag, u, v, r.pmz[j] - ref.FRAG_MARGIN
                        ):
                            out[j] |= 2
    return visited, charged


def scan(rows, q, r, index, out, brute=False):
    total = 0
    cost = 0
    modes = q.mode[rows]
    for sign, parts in index.items():
        select = rows[modes * sign >= 0]
        if not len(select):
            continue
        n, k = _audit(select, q, r, *parts, out, brute)
        total += n
        cost += k
    return total, cost


def probe(q, r, index, out):
    rows = np.arange(min(16, len(q.pmz)))
    fast = np.zeros_like(out)
    slow = np.zeros_like(out)
    visited, charged = scan(rows, q, r, index, fast)
    n, k = scan(rows, q, r, index, slow, True)
    require(n == k == visited and np.array_equal(fast, slow), "omitted raw index missed contacts")
    out |= fast
    return dict(scans=len(rows), naive=n, checked=charged, hits=int((fast != 0).sum()))


def make_index(r, valid):
    return {
        sign: (*parts, bitmap.index(parts[0], r.off, r.mz)) for sign, parts in obs.index(r, valid).items()
    }


def raw_views(recordings, pmz, mode):
    x, y = recordings.columns
    require(not x.null_count and not y.null_count and x.offsets.equals(y.offsets), "bad source peak axes")
    off = x.offsets.to_numpy().astype(np.int64)
    mz = x.values.to_numpy(zero_copy_only=False)
    power = y.values.to_numpy(zero_copy_only=False)
    require(off[0] == 0 and off[-1] == len(mz) == len(power), "bad flat peak alignment")
    clean = obs.corpus.clean_peaks(off, mz, power, pmz)
    smaller = np.diff(clean[0]) < np.diff(off)
    yield False, obs.verify(obs.Peaks(pmz, mode, *clean))
    if not smaller.any():
        return
    # The corpus clip can erase all low-abundance or above-precursor evidence.
    # Retain the original positive list as well wherever the cardinality differs.
    adjusted = recordings.take(np.flatnonzero(smaller))
    x, y = adjusted.columns
    pick = x.offsets.to_numpy().astype(np.int64)
    native = obs.corpus._clean_peaks(
        pick,
        x.values.to_numpy(zero_copy_only=False),
        y.values.to_numpy(zero_copy_only=False),
        pmz[smaller],
        int(np.diff(pick).max()),
        np.inf,
    )
    yield True, obs.verify(obs.Peaks(pmz[smaller], mode[smaller], *native))


def stream(keep, pmz, mode):
    pf = pq.ParquetFile(obs.raw.RAW)
    pos = 0
    for batch in pf.iter_batches(
        columns=["ms2_mzs", "ms2_normalized_intensities"], batch_size=2048, use_threads=False
    ):
        take = np.flatnonzero(keep[pos : pos + len(batch)])
        ids = pos + take
        pos += len(batch)
        if len(ids):
            yield from raw_views(batch.take(take), pmz[ids], mode[ids])
    require(pos == len(keep) == obs.RAW_N, "short acquisition stream")


def contacts(denied):
    # Bound Arrow's native allocator during the single row-group scan.
    pa.set_memory_pool(pa.system_memory_pool())
    pmz, mode = obs.raw_axis()
    take = missing()
    donor, owner = obs.physical()
    active = ~denied[owner]
    index = make_index(donor, active)
    require(
        np.count_nonzero(active) == sum(len(part[0]) for part in index.values()), "missing physical postings"
    )
    clean = np.zeros(len(owner), np.uint8)
    original = np.zeros_like(clean)
    added = 0
    original_empty = 0
    total = 0
    checked = 0
    used = 0
    empty = 0
    first = {}
    for extra, block in stream(take, pmz, mode):
        out = original if extra else clean
        begin = 0
        if not first:
            first = probe(block, donor, index, out)
            begin = first["scans"]
            total += first["naive"]
            checked += first["checked"]
        start = process_time()
        n, c = scan(np.arange(begin, len(block.pmz)), block, donor, index, out)
        if used == 0:
            print(
                "Profile",
                first,
                len(block.pmz) - begin,
                n,
                c,
                process_time() - start,
                usage.process(),
                flush=True,
            )
        total += n
        checked += c
        if extra:
            added += len(block.pmz)
            original_empty += int(np.count_nonzero(np.diff(block.off) == 0))
        else:
            used += len(block.pmz)
            empty += int(np.count_nonzero(np.diff(block.off) == 0))
    out = original | clean
    require(used == int(take.sum()) and not out[~active].any(), "recording screen incomplete")
    audit = dict(
        physical=len(owner),
        active=int(active.sum()),
        omitted=used,
        extra_native=added,
        original_empty=original_empty,
        added_hard=int(((original & 1 != 0) & (clean & 1 == 0)).sum()),
        empty=empty,
        tested=total,
        after_bitmap=checked,
        profile=first,
        strict=int(((out & 1) != 0).sum()),
        entropy=int(((out & 2) != 0).sum()),
    )
    return owner[out & 1 != 0], owner[out & 2 != 0], audit


def run(scope):
    nb.set_num_threads(grant())
    require(not ROOT.exists(), "already issued")
    proof = binding()
    labels, blocked = inputs()
    audit = controls.aggregate()
    post_native = audit(blocked)
    print("Native capacity", post_native, usage.process(), flush=True)
    hard, soft, work = contacts(blocked)
    blocked[hard] = True
    denied = groups.touches(labels, blocked)
    both = denied.copy()
    both[soft] = True
    both = groups.touches(labels, both)
    require(denied[blocked].all() and denied[hard].all() and both[denied].all(), "incomplete transitive veto")
    counts = dict(native=post_native, mandatory=audit(denied), with_entropy=audit(both))
    require(binding() == proof, "changed operator")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "release"
        out.mkdir()
        np.save(out / "veto.npy", denied, allow_pickle=False)
        doc = dict(
            binding=proof,
            veto=sha(out / "veto.npy"),
            counts=counts,
            contacts=work,
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), doc["veto"], counts, work, doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
