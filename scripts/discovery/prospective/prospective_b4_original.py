"""Complete mandatory B4 screening with the untruncated original acquisition lists.

Every cross-owner hard contact involving a changed original is vetoed on
both sides, irrespective of the owners' prior eligibility. Only the union
projected to the public owner namespace leaves custody.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from typing import NamedTuple

import numba as nb
import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import prospective_b4_guard as prior
from scripts.discovery import prospective_streaming as stream
from scripts.discovery.prospective_frame import require, sha

native = prior.native
bitmap = prior.bitmap
obs = prior.obs
N = prior.N
PREVIOUS = "697eb791f518c695c9c74f45829adccccd25c85b27f56ba09d16a6ee6e7e897b"
BOUNDED = "c41a95b4a9aabf34ae6c007ed8c999703d8a71fb2ea1448292317192ae7652dd"
ROOT = prior.ROOT.with_name("extended")


class Source(NamedTuple):
    pmz: np.ndarray
    mode: np.ndarray
    off: np.ndarray
    mz: np.ndarray
    power: np.ndarray
    owner: np.ndarray


def source(peaks, owners):
    require(len(peaks.pmz) == len(owners) and owners.min() >= 0 and owners.max() <= N, "bad owner axis")
    arrays = (*peaks, np.ascontiguousarray(owners, dtype=np.int64))
    for x in arrays:
        x.setflags(write=False)
    return Source(*arrays)


def binding():
    return dict(
        **prior.controls.controls.DENY,
        previous=PREVIOUS,
        operator=sha(__file__),
        stream=BOUNDED,
        reader=sha(stream.__file__),
        controls=prior.binding(),
        role="B4 exclusion only, no permission to fit or evaluate",
        both_modes=True,
        all_cross_owner_original_contacts=True,
    )


def previous():
    receipt = json.loads(prior.custody.bound(prior.ROOT / "receipt.json", PREVIOUS))
    require(receipt["binding"] == prior.binding(), "previous copy rules changed")
    veto = np.load(BytesIO(prior.custody.bound(prior.ROOT / "veto.npy", receipt["veto"])), allow_pickle=False)
    require(veto.dtype == bool and veto.shape == (N,), "wrong owner veto")
    roots, initial = prior.inputs()
    require(veto[initial].all() and np.array_equal(veto, prior.groups.touches(roots, veto)), "bad closure")
    return roots, veto


def projections(batch, index, known, mass, mode):
    """Emit changed lists and every missing acquisition, with a common blocked sentinel."""
    raw = stream.read(batch)
    counts = stream.positives(*raw)
    available = index >= 0
    width = np.where(available, known[index.clip(min=0)], 0)
    require((counts >= width).all(), "corpus gained peaks")
    changed = available & (counts > width)
    if changed.any():
        positions = np.flatnonzero(changed)
        peaks = stream.read(batch.take(positions))
        native_view = obs.corpus._clean_peaks(*peaks, mass[positions], int(counts[positions].max()), np.inf)
        require(np.array_equal(np.diff(native_view[0]), counts[positions]), "incomplete native projection")
        yield True, index[positions], obs.Peaks(mass[positions], mode[positions], *native_view)
    absent = np.flatnonzero(~available)
    if len(absent):
        for _, piece in prior.raw_views(batch.take(absent), mass[absent], mode[absent]):
            yield False, None, piece


def extra(path, library):
    """Append public observation vectors to disk once. No full anonymous copy."""
    receipt = json.loads(prior.custody.bound(stream.ROOT / "bounded.json", BOUNDED))
    require(receipt["producer"] == sha(stream.__file__), "changed stream")
    index, known = stream.locations()
    mass, mode = obs.raw_axis()
    seen = index >= 0
    require(
        (np.abs(mass[seen] - library.pmz[index[seen]]) < 1e-4).all()
        and np.array_equal(mode[seen], library.mode[index[seen]])
        and np.isfinite(mass).all()
        and (mass > 0).all(),
        "wrong raw record addresses",
    )
    require(
        np.array_equal(np.diff(library.off)[: stream.PREFIX], known),
        "stored measurements diverge from prefix",
    )
    digest = hashlib.sha256()
    audit = receipt["counts"]
    size = audit["changed"] + stream.TOTAL - stream.PREFIX + 37856
    owner = np.full(size, N, np.int64)
    pmz = np.empty(size, np.float64)
    polarity = np.empty(size, np.int8)
    lengths = np.empty(size, np.int64)
    cursor = 0
    with (path / "mass").open("xb") as mz, (path / "power").open("xb") as power:
        for first, batch in stream.batches():
            for array in stream.read(batch):
                digest.update(array)
            rows = slice(first, first + len(batch))
            for changed, src, piece in projections(batch, index[rows], known, mass[rows], mode[rows]):
                stop = cursor + len(piece.pmz)
                require(stop <= size, "unexpected native view")
                target = slice(cursor, stop)
                pmz[target], polarity[target] = piece.pmz, piece.mode
                lengths[target] = np.diff(piece.off)
                if changed:
                    owner[target] = library.owner[src]
                piece.mz.tofile(mz)
                piece.power.tofile(power)
                cursor = stop
    require(
        cursor == size
        and digest.hexdigest() == receipt["digest"]
        and (owner < N).sum() == audit["changed"]
        and lengths[owner < N].sum() == audit["changed_peaks"],
        "incomplete positive acquisition inventory",
    )
    block = obs.verify(
        obs.Peaks(
            pmz,
            polarity,
            np.r_[0, lengths.cumsum()],
            np.memmap(path / "mass", mode="r", dtype=np.float64),
            np.memmap(path / "power", mode="r", dtype=np.float32),
        )
    )
    print("Measured original lists", size, len(block.mz), usage.process(), flush=True)
    return source(block, owner)


@nb.njit(cache=True)
def _query(i, q, r, ids, precursor, bits, blocked, hits, brute):
    a, b = q.off[i], q.off[i + 1]
    if a == b:
        return 0, 0
    x = q.mz[a:b]
    y = q.power[a:b]
    left, right = native._anchors(x)
    start = np.searchsorted(precursor, q.pmz[i] - native.PREC - 1e-9)
    stop = np.searchsorted(precursor, q.pmz[i] + native.PREC + 1e-9, side="right")
    selection = np.empty(bitmap.TILE, np.uint64)
    owner = q.owner[i]
    tested = 0
    for t in range(start // bitmap.WIDTH, (stop + bitmap.WIDTH - 1) // bitmap.WIDTH):
        lo = max(0, (start - t * bitmap.WIDTH) // 64)
        hi = min(bitmap.TILE, (stop - t * bitmap.WIDTH + 63) // 64)
        if not brute:
            native._mask(bits[t], lo, hi, left, right, selection)
        for word in range(lo, hi):
            begin = t * bitmap.WIDTH + word * 64
            candidates = bitmap.ALL if brute else selection[word]
            while candidates:
                bit = candidates & (~candidates + bitmap.ONE)
                j = begin + np.int64(native._popcount(bit - bitmap.ONE))
                candidates ^= bit
                if j < start or j >= stop:
                    continue
                s = ids[j]
                other = r.owner[s]
                if owner == other or ((blocked[owner] or hits[owner]) and (blocked[other] or hits[other])):
                    continue
                c, e = r.off[s], r.off[s + 1]
                if e - c < b - a:
                    continue
                delta = abs(q.pmz[i] - r.pmz[s])
                if e - c != b - a and delta > native.SUBSET_PREC_TOL:
                    continue
                tested += 1
                if native.directed(x, r.mz[c:e], y, r.power[c:e], delta):
                    hits[owner] = True
                    hits[other] = True
    return stop - start, tested


@nb.njit(cache=True, parallel=True)
def _many(rows, q, r, ids, precursor, bits, blocked, hits):
    visited = 0
    tested = 0
    for j in nb.prange(len(rows)):
        v, t = _query(rows[j], q, r, ids, precursor, bits, blocked, hits[nb.get_thread_id()], False)
        visited += v
        tested += t
    return visited, tested


def directions(stored, additional, active):
    """For each ordered pair type, try the shorter-list predicate in both directions."""
    return (
        ("changed", additional, active, [("official", stored, None), ("mixed", additional, None)]),
        ("official", stored, None, [("changed", additional, active)]),
        ("omitted", additional, ~active, [("changed", additional, active)]),
    )


def target(r, valid, sign):
    selected = r.mode * sign >= 0
    if valid is not None:
        selected &= valid
    ids = np.flatnonzero(selected)
    return ids[np.argsort(r.pmz[ids])]


def verify_pairs(rows, q, r, args, blocked):
    slow = np.zeros_like(blocked)
    fast = np.zeros_like(blocked)
    total = 0
    for i in rows:
        _query(i, q, r, *args, blocked, slow, True)
        n, _ = _query(i, q, r, *args, blocked, fast, False)
        total += n
    require(np.array_equal(slow | blocked, fast | blocked), "lossy raw bitmap")
    return total


def screen(stored, additional, denied, *, validate_all=False):
    blocked = np.r_[denied, True]
    origin = additional.owner < len(denied)
    hits = np.zeros((nb.get_num_threads(), len(blocked)), bool)
    audit = []
    for sign in (1, -1):
        for name, r, valid, checks in directions(stored, additional, origin):
            ids = target(r, valid, sign)
            if not len(ids):
                continue
            bits = bitmap.index(ids, r.off, r.mz)
            args = ids, r.pmz[ids], bits
            for qname, q, filter_q in checks:
                rows = target(q, filter_q, sign)
                if not len(rows):
                    continue
                test = verify_pairs(
                    rows if validate_all else rows[:: max(len(rows) // 13, 1)][:13], q, r, args, blocked
                )
                _many(rows[:0], q, r, *args, blocked, hits)
                sample = np.arange(len(rows)) % 128 == 0
                before = process_time()
                sv, st = _many(rows[sample], q, r, *args, blocked, hits)
                measured = process_time() - before
                v, t = _many(rows[~sample], q, r, *args, blocked, hits)
                audit.append(
                    dict(
                        mode=sign,
                        query=qname,
                        reference=name,
                        rows=len(rows),
                        donors=len(ids),
                        brute_pairs=test,
                        first_cpu=measured,
                        visited=v + sv,
                        exact=t + st,
                        cpu_s=process_time() - before,
                    )
                )
                print("Projection", audit[-1], flush=True)
            del args, bits
    return hits.any(0)[:-1], audit


def run(scope):
    nb.set_num_threads(grant())
    before = binding()
    require(not ROOT.exists(), "already issued")
    roots, denied = previous()
    counts = prior.controls.aggregate()
    old = counts(denied)
    peaks, owner = obs.physical()
    official = source(peaks, owner)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        path = Path(tmp)
        added = extra(path, official)
        hits, audit = screen(official, added, denied)
        extended = prior.groups.touches(roots, hits | denied)
        require(
            extended[denied].all()
            and extended[hits].all()
            and np.array_equal(extended, prior.groups.touches(roots, extended)),
            "incomplete veto",
        )
        stats = dict(before=old, after=counts(extended), newly_denied=int((extended & ~denied).sum()))
        require(binding() == before and not ROOT.exists() and not ROOT.is_symlink(), "changed authority")
        out = path / "veto"
        out.mkdir()
        np.save(out / "veto.npy", extended, allow_pickle=False)
        receipt = dict(
            binding=before,
            veto=sha(out / "veto.npy"),
            counts=stats,
            work=audit,
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), receipt["veto"], stats, receipt["process"], receipt["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
