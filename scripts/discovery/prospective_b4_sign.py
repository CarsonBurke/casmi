"""Two-polarity quarantine for contradictory public mode/adduct declarations."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import prospective_b4_original as old
from scripts.discovery.prospective_frame import require, sha

prior = old.prior
obs = old.obs
native = old.native
stream = old.stream
PREVIOUS = "4abaf3ef306d7e54aafd0848f586e68976307c6ef84b86cee2b435c0fbb018b4"
ROOT = old.ROOT.with_name("sign")
N = old.N


def binding():
    return dict(
        **prior.controls.controls.DENY,
        previous=PREVIOUS,
        operator=sha(__file__),
        controls=old.binding(),
        role="B4 exclusion only, separate authorization required for fitting",
        both_signs=True,
    )


def contradictory(mode, adduct):
    """Unknown sign is conservative. A missing adduct by itself does not reverse a known mode."""
    pos = adduct.str.ends_with("+").fill_null(False).to_numpy()
    neg = adduct.str.ends_with("-").fill_null(False).to_numpy()
    require(len(mode) == len(pos), "misaligned assignments")
    return (mode == 0) | ((mode < 0) & pos) | ((mode > 0) & neg)


def prior_axis():
    receipt = json.loads(prior.custody.bound(old.ROOT / "receipt.json", PREVIOUS))
    require(receipt["binding"] == old.binding(), "previous guard changed")
    veto = np.load(BytesIO(prior.custody.bound(old.ROOT / "veto.npy", receipt["veto"])), allow_pickle=False)
    roots, mandatory = old.previous()
    require(
        veto.dtype == bool
        and veto.shape == (N,)
        and veto[mandatory].all()
        and np.array_equal(veto, prior.groups.touches(roots, veto)),
        "invalid original closure",
    )
    return roots, veto


def active(peaks, indices):
    n = (peaks.off[indices + 1] - peaks.off[indices]).astype(np.int64)
    off = np.r_[0, n.cumsum()]
    ids = np.arange(off[-1]) + np.repeat(peaks.off[indices] - off[:-1], n)
    return obs.Peaks(peaks.pmz[indices], peaks.mode[indices], off, peaks.mz[ids], peaks.power[ids])


def merge(parts):
    return obs.verify(
        obs.Peaks(
            np.concatenate([p.pmz for p in parts]),
            np.concatenate([p.mode for p in parts]),
            np.r_[0, np.concatenate([np.diff(p.off) for p in parts]).cumsum()],
            np.concatenate([p.mz for p in parts]),
            np.concatenate([p.power for p in parts]),
        )
    )


def donors(stored, owner, index, pmz, mode):
    declared = pl.read_parquet(prior.controls.BASE.LIB / "meta.parquet", columns=["adduct"])["adduct"]
    raw = pl.read_parquet(obs.raw.RAW, columns=["adduct"])["adduct"]
    native_bad = contradictory(stored.mode, declared)
    raw_bad = contradictory(mode, raw)
    indexed = index >= 0
    require(
        native_bad.sum() == 6086
        and len(np.unique(owner[native_bad])) == 1886
        and np.array_equal(mode[indexed], stored.mode[index[indexed]]),
        "unrecognized mode inventory",
    )
    audit = dict(
        native=int(native_bad.sum()),
        owners=1886,
        raw=int(raw_bad.sum()),
        omitted=int(raw_bad[~indexed].sum()),
    )
    raw_bad[indexed] |= native_bad[index[indexed]]
    native_bad[index[indexed]] |= raw_bad[indexed]
    flagged = np.zeros(N, bool)
    flagged[owner[native_bad]] = True
    parts = [active(stored, np.flatnonzero(native_bad))]
    for first, batch in stream.batches():
        take = np.flatnonzero(raw_bad[first : first + len(batch)])
        if len(take):
            ids = take + first
            parts.extend(block for _, block in prior.raw_views(batch.take(take), pmz[ids], mode[ids]))
    records = merge(parts)
    audit.update(union_owners=int(flagged.sum()), reference_views=len(records.pmz))
    return records, flagged, audit


@nb.njit(cache=True)
def contacts(rows, q, r, index, mass):
    """The donor index is deliberately unsplit. Every sign contradictor blocks either polarity."""
    result = np.zeros(len(rows), np.uint8)
    total = 0
    for i, k in enumerate(rows):
        a, b = q.off[k], q.off[k + 1]
        if a == b:
            continue
        x = q.mz[a:b]
        y = q.power[a:b]
        start = np.searchsorted(mass, q.pmz[k] - native.PREC - 1.0e-9)
        stop = np.searchsorted(mass, q.pmz[k] + native.PREC + 1.0e-9, side="right")
        for t in range(start, stop):
            j = index[t]
            c, e = r.off[j], r.off[j + 1]
            if e == c:
                continue
            delta = abs(q.pmz[k] - r.pmz[j])
            if b - a != e - c and (
                min(b - a, e - c) < native.PROCESSED_MIN_PEAKS or delta > native.SUBSET_PREC_TOL
            ):
                continue
            u = r.mz[c:e]
            v = r.power[c:e]
            total += 1
            if native.directed(x, u, y, v, delta) or native.directed(u, x, v, y, delta):
                result[i] |= 1 if q.mode[k] == r.mode[j] else 2
                if result[i] == 3:
                    break
    return result, total


def check(allowed, owner, peaks, index, known, pmz, mode, bad):
    ids = np.argsort(bad.pmz)
    args = bad, ids, bad.pmz[ids]
    use = np.flatnonzero(allowed[owner])
    result = np.zeros(N, np.uint8)
    contacts(use[:0], peaks, *args)
    first = use[::64]
    tic = process_time()
    h, count = contacts(first, peaks, *args)
    np.bitwise_or.at(result, owner[first], h)
    print("Native sign profile", len(first), count, process_time() - tic, usage.process(), flush=True)
    more = use[np.arange(len(use)) % 64 != 0]
    h, n = contacts(more, peaks, *args)
    np.bitwise_or.at(result, owner[more], h)
    native_count = int((result > 0).sum())
    tested = count + n
    target = (index >= 0) & allowed[owner[index.clip(min=0)]]
    original = 0
    for first, batch in stream.batches():
        where = np.flatnonzero(target[first : first + len(batch)])
        if not len(where):
            continue
        raw = first + where
        for is_changed, src, piece in old.projections(
            batch.take(where), index[raw], known, pmz[raw], mode[raw]
        ):
            require(is_changed, "unmapped candidate source")
            hits, v = contacts(np.arange(len(src)), piece, *args)
            np.bitwise_or.at(result, owner[src], hits)
            original += len(src)
            tested += v
    return result != 0, dict(
        active_physical=len(use),
        active_original=original,
        exact=tested,
        native_contacts=native_count,
        all_contacts=int((result > 0).sum()),
        opposite_contacts=int(((result & 2) != 0).sum()),
    )


def run(scope):
    proof = binding()
    require(not ROOT.exists(), "already issued")
    roots, prev = prior_axis()
    counts = prior.controls.aggregate()
    known = counts(prev)
    index, width = stream.locations()
    pmz, mode = obs.raw_axis()
    stored, owner = obs.physical()
    require(np.array_equal(np.diff(stored.off)[: stream.PREFIX], width), "changed scan addresses")
    bad, flagged, measure = donors(stored, owner, index, pmz, mode)
    direct = prior.groups.touches(roots, flagged | prev)
    hit, audit = check(~direct, owner, stored, index, width, pmz, mode, bad)
    denied = prior.groups.touches(roots, direct | hit)
    require(
        denied[flagged | prev | hit].all() and np.array_equal(denied, prior.groups.touches(roots, denied)),
        "incomplete veto",
    )
    summary = dict(
        previous=known,
        declared=counts(direct),
        after=counts(denied),
        newly_denied=int((denied & ~prev).sum()),
    )
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "veto"
        out.mkdir()
        np.save(out / "veto.npy", denied, allow_pickle=False)
        doc = dict(
            binding=proof,
            counts=summary,
            sources=measure,
            coverage=audit,
            veto=sha(out / "veto.npy"),
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(binding() == proof and not ROOT.exists() and not ROOT.is_symlink(), "changed issuance")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), doc["veto"], summary, measure, audit, doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
