"""Compare physical and spectral neighborhoods of exposed answered inventories."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix, vstack

from casmi import usage
from casmi.compile_cache import grant
from casmi.fingerprint_bits import _popcount
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as release
from scripts.discovery import panel_nested, refit_spectra, refit_structure
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PINS = {
    "history": "0166de47f7293ad1a39045df1f0bf334c7f70026c7ce954d230c9b2d8a3d0f8f",
    "prospective": "4fdaf903d6ef87bb1a9bdbfb0dfb7da3a4fd0eae5f7fb24bbfc8a80b316ebeb9",
}


def owners(role):
    root = study.ROOT / role
    require(data.digest(root / "summary.json") == PINS[role], "wrong diagnostics")
    doc = json.loads((root / "summary.json").read_bytes())
    path = root / "owners.parquet"
    require(
        doc["owners"] == data.digest(path) and doc["role"] == role and not doc["allow_promotion"],
        "wrong receipt",
    )
    return pl.read_parquet(path).filter(pl.col("offered"))


@njit(cache=True, parallel=True)
def closest_morgan(query, reference):
    freq = np.zeros(len(reference), np.int32)
    for i in range(len(reference)):
        for k in range(reference.shape[1]):
            freq[i] += _popcount(reference[i, k])
    best = np.empty(query.shape[0], np.float64)
    ids = np.empty(query.shape[0], np.int32)
    for i in prange(query.shape[0]):
        count = 0
        for k in range(query.shape[1]):
            count += np.int64(_popcount(query[i, k]))
        top = -1.0
        idx = -1
        for j in range(len(reference)):
            common = 0
            for k in range(query.shape[1]):
                common += np.int64(_popcount(query[i, k] & reference[j, k]))
            similarity = common / max(1, count + freq[j] - common)
            if similarity > top:
                idx = j
                top = similarity
        ids[i] = idx
        best[i] = top
    return ids, best


def fine(indptr, ids, val):
    x = csr_matrix((val, ids, indptr), shape=(len(indptr) - 1, 65536))[:, :49152].copy()
    h = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel()).clip(min=1e-10)
    x.data /= np.repeat(h, np.diff(x.indptr))
    x.sort_indices()
    return x


@njit(cache=True, parallel=True)
def closest_signal(xptr, xid, xval, yptr, yid, yval, n):
    best = np.empty(len(xptr) - 1, np.float32)
    ids = np.empty(len(best), np.int32)
    for i in prange(len(best)):
        score = np.zeros(n, np.float32)
        for t in range(xptr[i], xptr[i + 1]):
            k = xid[t]
            value = xval[t]
            for j in range(yptr[k], yptr[k + 1]):
                score[yid[j]] += value * yval[j]
        idx = score.argmax()
        ids[i] = idx
        best[i] = score[idx]
    return ids, best


def row_similarity(x, y):
    require(x.shape == y.shape, "unaligned vectors")
    shared = np.bitwise_count(x & y).sum(1)
    union = np.bitwise_count(x | y).sum(1)
    require((union > 0).all(), "empty structure")
    return shared / union


def compare(fp, slots, prices, target):
    bits = fp[slots]
    y = bits[target]
    same = np.bitwise_count(bits & y).sum(1)
    sim = same / np.bitwise_count(bits | y).sum(1)
    rival = np.arange(len(prices)) != target
    higher = prices > prices[target]
    equal = (prices == prices[target]) & rival
    win = int(np.argmax(prices))
    # Lower physical row first among tied Tanimoto values.
    closest = np.argsort(-sim, kind="stable")
    closest = closest[closest != target][:128]
    beaten = higher[closest].sum() + equal[closest].sum() * 0.5
    return dict(
        neighbor=float(sim[rival].max(initial=0)),
        winner_sim=float(sim[win]),
        bits=int(np.bitwise_count(y).sum()),
        winner_bits=int(np.bitwise_count(bits[win]).sum()),
        near50=int(((sim >= 0.5) & rival).sum()),
        near65=int(((sim >= 0.65) & rival).sum()),
        near85=int(((sim >= 0.85) & rival).sum()),
        near_higher=int(((sim >= 0.5) & higher).sum()),
        far_higher=int(((sim < 0.25) & higher).sum()),
        near128=int(len(closest)),
        near128_errors=float(beaten),
        near128_rr=float(
            study.metric.expected_rr(np.array([higher[closest].sum()]), np.array([equal[closest].sum()]))[0]
        ),
    ), bits


def cohort(role, profile):
    before = perf_counter()
    t = owners(role)
    if profile:
        parts = []
        for k in study.SOURCES[role][:4]:
            part = t.filter(pl.col(k))
            parts.append(part[np.linspace(0, len(part) - 1, 12, dtype=int)])
        t = pl.concat(parts).unique("owner", maintain_order=True)
    bank, layout, z, _ = rank.open_all(role, *release.PINS[role])
    x = fine(*bank.search.sparse)[t["owner"].to_numpy().astype(int)]
    path = rank.catalogue.ISO / "fp.npy"
    fp = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        fp.shape == (90821723, 32) and fp.dtype == np.uint64 and not path.is_symlink(), "bad Morgan index"
    )
    sample = np.linspace(0, len(t) - 1, 12, dtype=int)
    slots = (t["native_slot"] + t["target_slot"]).to_numpy()[sample]
    rows = t["sid"].to_numpy()[sample]
    require(
        np.array_equal(bank.sid[slots], rows)
        and np.array_equal(fp[rows].view(np.uint8), bank.bits[slots][:, :256]),
        "different physical fingerprints",
    )
    # Reuse identical inventories to avoid repeating page reads when only the owner changes.
    output = [None] * len(t)
    old = None
    h = hashlib.sha256()
    payload = 0
    cost = perf_counter()
    for entry in t.with_row_index().sort("native_slot").iter_rows(named=True):
        a, b = entry["native_slot"], entry["end_slot"]
        lo, hi = entry["start"], entry["finish"]
        j = entry["target_slot"]
        s = bank.sid[a:b]
        require(s[j] == entry["sid"] and s[z[0, lo:hi].argmax()] == entry["winner"], "wrong physical order")
        values, observed = compare(fp, s, z[0, lo:hi], j)
        if a != old:
            h.update(s)
            h.update(observed)
            payload += observed.nbytes
            old = a
        output[entry["index"]] = values
        if fp.nbytes > 1 << 30 and payload >= (1 << 28):
            fp._mmap.madvise(mmap.MADV_DONTNEED)
            payload = 0
    table = t.hstack(pl.DataFrame(output))
    print(
        "Physical",
        role,
        len(t),
        h.hexdigest(),
        perf_counter() - cost,
        "all",
        perf_counter() - before,
        flush=True,
    )
    return (
        table,
        x,
        fp[np.concatenate([t[k].to_numpy() for k in ("sid", "winner")])].reshape(2, len(t), 32),
        h.hexdigest(),
    )


def fit(parts):
    rows = panel_nested.Plan().fit_rows(data.TEACHER)
    f = refit_structure.load().for_fit(rows, teacher=data.TEACHER)
    y = refit_spectra.load().for_fit(rows)
    require(np.array_equal(f.owners, y.owners) and len(y) == 70902, "wrong fitting population")
    fit = np.ascontiguousarray(f.morgan).view(np.uint64)
    ref = fine(y.indptr, y.indices, y.values)
    transposed = ref.T.tocsr()
    query = vstack([v[1] for v in parts], format="csr")
    packed = np.concatenate([v[2] for v in parts], axis=1)
    unique, ix = np.unique(packed.reshape(-1, 32), axis=0, return_inverse=True)
    before = perf_counter()
    nearest, maxima = closest_morgan(unique, fit)
    j = ix.reshape(2, query.shape[0])
    chem = nearest[j[0]]
    print("Morgan", len(unique), len(fit), perf_counter() - before, flush=True)
    before = perf_counter()
    spec, signal = closest_signal(
        query.indptr,
        query.indices,
        query.data,
        transposed.indptr,
        transposed.indices,
        transposed.data,
        len(fit),
    )
    print("Spectrum", query.shape[0], perf_counter() - before, flush=True)
    true, winner = packed
    result = pl.DataFrame(
        dict(
            fit_cos=signal,
            fit_tan=maxima[j[0]],
            winner_fit_tan=maxima[j[1]],
            chemical_at_cos=row_similarity(true, fit[spec]),
            winner_at_cos=row_similarity(winner, fit[spec]),
            cosine_at_tan=np.asarray(query.multiply(ref[chem]).sum(axis=1)).ravel(),
            fit_spec=spec,
            fit_chem=chem,
            fit_tan_advantage=maxima[j[1]] - maxima[j[0]],
        )
    )
    offset = 0
    tables = []
    for t, *_ in parts:
        tables.append(t.hstack(result.slice(offset, len(t))))
        offset += len(t)
    return tables


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("profile", "measure"))
    args = p.parse_args()
    profile = args.command == "profile"
    set_num_threads(grant())
    root = study.ROOT / "fit"
    require(not root.exists() and not root.is_symlink(), "existing analysis")
    with usage.Scope() as scope:
        parts = [cohort(k, profile) for k in PINS]
        tables = fit(parts)
        if not profile:
            with TemporaryDirectory(dir=study.ROOT) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                outputs = {}
                for role, t in zip(PINS, tables, strict=True):
                    path = stage / f"{role}.parquet"
                    t.write_parquet(path)
                    outputs[role] = data.digest(path)
                doc = dict(
                    inputs=PINS,
                    outputs=outputs,
                    slices=[x[3] for x in parts],
                    issuer=data.digest(__file__),
                    scope=scope.report(),
                    usage=usage.process(),
                    allow_promotion=False,
                )
                (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
                stage.rename(root)
            print("Fitting references", data.digest(root / "receipt.json"))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
