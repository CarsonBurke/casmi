"""Pool full stored peak contacts for the fixed-slot residual Judge."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.cache import random_access, read_ahead
from casmi.chem import adduct_carrier
from casmi.e2s.fragment_overflow import ExactFragmentStore
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, N_CARRIER, N_LOSS, item_table
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from scripts.physics.fragment_bank import RECORD_COLUMNS
from scripts.physics.slot_scope import KEYS

STORE = Path("data/corpus/spectra_store")
QUERY = Path("data/eval_lists/v1/queries.parquet")
TYPES = ("any", "intact", "transfer", "loss")
NAMES = [f"coverage_{kind}_{stat}" for stat in ("mean", "rank") for kind in TYPES]
METHOD = "full-stored-rank-coverage-v1"


def rank_weights(intensity):
    """Average tie ranks. Every positive peak receives weight."""
    if len(intensity) == 0:
        return np.empty(0, np.float32)
    _, group, counts = np.unique(intensity, return_inverse=True, return_counts=True)
    midrank = np.cumsum(counts) - .5 * (counts - 1)
    return (midrank[group] / (.5 * len(intensity) * (len(intensity) + 1))).astype(np.float32)


def read_scans(ids):
    vocab_hash = hashlib.sha256((STORE / "adducts.txt").read_bytes()).hexdigest()
    spectra = SpectrumSubset(STORE, ids, expected_vocabulary_sha256=vocab_hash)
    charge, carrier = spectra.adducts.charge, spectra.adducts.carrier_mass
    carrier_h = [(adduct_carrier(name)[1] or {}).get("H", 0) for name in spectra.adducts.names]
    scans = {}
    for s, row in enumerate(ids):
        adduct = int(spectra.adduct_id[s])
        mz, intensity = spectra.peaks(s)
        pmz = float(spectra.precursor_mz[s])
        if adduct >= 0 and abs(charge[adduct]) == 1 and len(mz) and np.isfinite(pmz):
            scans[row] = (mz, pmz, int(charge[adduct]), float(carrier[adduct]), carrier_h[adduct], adduct,
                          rank_weights(intensity))
    return scans, spectra.source_stamps


@njit(cache=True, nogil=True)
def ion_family_coverage(mass, item_mz, item_ok, peaks, precursor, weight):
    """Reduce compatible ion edges directly to observed peak coverage."""
    n = len(peaks)
    accum = np.zeros((2, 4), np.float32)
    offset = np.full(item_mz.shape[1], np.nan)
    for j in range(item_mz.shape[1]):
        for u in range(len(mass)):
            if item_ok[u, j]:
                offset[j] = item_mz[u, j] - mass[u]
                break
    cap = precursor + max(MATCH_ABS, MATCH_PPM * 1e-6 * precursor)
    for i, mz in enumerate(peaks):
        tol = max(MATCH_ABS, MATCH_PPM * 1e-6 * mz)
        lo, hi = mz - tol, mz + tol
        flags = 0
        for j, delta in enumerate(offset):
            if np.isnan(delta):
                continue
            h, water = divmod(j // N_CARRIER, N_LOSS)
            family = 3 if water else (1 if h == 3 else 2)
            if flags & (1 << family):
                continue
            at = np.searchsorted(mass, lo - delta - 1e-6)
            while at < len(mass) and mass[at] <= hi - delta + 1e-6:
                v = item_mz[at, j]
                if item_ok[at, j] and lo <= v <= hi and v <= cap:
                    flags |= 1 | (1 << family)
                    break
                at += 1
            if flags == 15:
                break
        for j in range(4):
            if flags & (1 << j):
                accum[0, j] += 1
                accum[1, j] += weight[i]
    accum[0] /= n
    return accum


class DrawingCoverage:
    def __init__(self, store, row):
        formulas, mass = store.formula_table(row)
        a, b = store.frag_off[row:row + 2]
        if b > a and store.frag_cuts[a] == 0 and (b == a + 1 or store.frag_cuts[a + 1] > 0):
            # Enumeration emits all zero-cut components first. A single component's
            # full formula cannot occur again at a proper nonzero-cut atom subset.
            active = np.ones(len(mass), bool)
            active[store.frag_formula[a]] = False
        else:
            _, _, cuts, _, frag_formula = store.fragments(row)
            active = np.zeros(len(mass), bool)
            active[frag_formula[(cuts > 0) & (cuts <= 3)]] = True
        order = np.flatnonzero(active)
        order = order[np.argsort(mass[order])]
        self.mass, self.h, self.o = mass[order], formulas[order, I_H], formulas[order, I_O]
        self.tables = {}

def pooled_coverage(explanation, views):
    value = np.zeros((2, len(TYPES)), np.float32)
    for mz, pmz, charge, carrier_mass, carrier_h, adduct, weight in views:
        if adduct not in explanation.tables:
            explanation.tables[adduct] = item_table(
                explanation.mass, explanation.h, explanation.o, charge, carrier_mass, carrier_h, N_LOSS - 1)
        items, valid = explanation.tables[adduct]
        value += ion_family_coverage(explanation.mass, items, valid, mz, pmz, weight)
    return (value / len(views)).ravel()


def run(source, out, profile, workers=1, reuse_profile=None):
    origin = source / "roster.parquet"
    seal = json.loads((source / "usage.json").read_text())
    if seal["roster"] != file_digest(origin):
        raise ValueError("The exact slot roster changed")
    roster = pl.scan_parquet(origin)
    if profile:
        q = pl.read_parquet(QUERY, columns=["qid", "pool"]).join(
            roster.select("qid").unique().collect(), on="qid", how="semi"
        ).sort(pl.col("qid").hash(11), "qid").group_by("pool").head(profile)
        roster = roster.join(q.select("qid").lazy(), on="qid", how="semi")
    rows = roster.select(*KEYS, "row", "fragment_status", "spectrum_rows").collect()
    ids = rows["spectrum_rows"].explode(empty_as_null=False).unique().sort().to_numpy()
    scans, stamps = read_scans(ids)
    cache = mol_cache()
    store = ExactFragmentStore(cache)
    basis = {"fragment_cache": cache.root.name, "cache_generation": cache.generation(),
             "overflow_generation": store.overflow.generation(), "overflow_rows": len(store.extra)}
    if basis != seal["fragment_source"]:
        raise ValueError("Fragment generation changed")
    for name, _ in RECORD_COLUMNS:
        random_access(store._mapped[name])
        if store.columns is not None and name in store.columns:
            random_access(store.columns[name])

    by_q = {q: [scans[s] for s in ordered] if all(s in scans for s in ordered) else []
            for q, ordered in rows.select("qid", "spectrum_rows").unique().iter_rows()}
    if len(by_q) != rows["qid"].n_unique():
        raise ValueError("A candidate list has ambiguous physical acquisitions")
    rows = rows.drop("spectrum_rows")
    value = np.full((len(rows), len(NAMES)), np.nan, np.float32)
    nviews = np.zeros(len(rows), dtype=np.uint16)
    reusable = np.zeros(len(rows), dtype=bool)
    if reuse_profile is not None:
        path = reuse_profile / "features.parquet"
        prior = json.loads((reuse_profile / "usage.json").read_text())
        expected_stamps = {name: list(stamp) for name, stamp in stamps.items()}
        if (prior["roster"] != seal["roster"] or prior["fragment_source"] != basis
                or prior["spectra_source"] != expected_stamps or prior["method"] != METHOD
                or prior["features"] != file_digest(path)):
            raise ValueError("Cannot reuse coverage from another roster, source or method")
        cached = pl.read_parquet(path)
        bound = cached.join(rows.select(KEYS).with_row_index("pair"), on=KEYS, validate="1:1")
        if bound.height != cached.height:
            raise ValueError("A reused feature does not belong to the target roster")
        index = bound["pair"].to_numpy()
        value[index] = bound.select(NAMES).to_numpy()
        nviews[index] = [len(by_q[q]) if valid else 0 for q, valid in
                         zip(bound["qid"], np.isfinite(value[index]).all(axis=1), strict=True)]
        reusable[index] = True
    frame = (rows.select("qid", "row", "fragment_status").with_row_index("pair")
             .filter(~pl.Series(reusable)).sort("row"))
    pair, qid, draw, status = (frame[k].to_numpy() for k in ("pair", "qid", "row", "fragment_status"))
    change = np.r_[np.flatnonzero(draw[1:] != draw[:-1]) + 1, len(draw)]
    targets = np.arange(2048, len(draw), 2048)
    ends = np.unique(np.r_[0, change[np.searchsorted(change, targets)], len(draw)])

    def score(bounds):
        a, b = bounds
        present = np.unique(draw[a:b][np.isin(status[a:b], [0, 1])])
        first, last = store.frag_off[present], store.frag_off[present + 1]
        start, stop = store.formula_off[present], store.formula_off[present + 1]
        for name in ("formulas", "formula_mass"):
            read_ahead(store._mapped[name], start, stop)
        for name, limit in (("frag_cuts", 2), ("frag_formula", 1)):
            read_ahead(store._mapped[name], first, np.minimum(first + limit, last))
        current = explanation = None
        for i in range(a, b):
            views = by_q[qid[i]]
            if not views or status[i] not in (0, 1):
                continue
            if draw[i] != current:
                explanation = DrawingCoverage(store, draw[i])
                current = draw[i]
            value[pair[i]] = pooled_coverage(explanation, views)
            nviews[pair[i]] = len(views)

    jobs = list(zip(ends[:-1], ends[1:], strict=True))
    if workers > 1 and jobs:
        score(jobs.pop(0))  # Warm the compiled signatures once before sharing them.
        with ThreadPoolExecutor(workers) as pool:
            for completed, _ in enumerate(pool.map(score, jobs), start=1):
                if completed % 32 == 0:
                    print(f"Matched {completed}/{len(jobs)} ranked-coverage chunks", flush=True)
    else:
        for job in jobs:
            score(job)
    features = rows.select(KEYS).with_columns(
        *(pl.Series(name, field).fill_nan(None) for name, field in zip(NAMES, value.T, strict=True))
    )
    features.write_parquet(out / "features.parquet")
    return {"roster": seal["roster"], "spectra_source": stamps, "fragment_source": basis, "method": METHOD,
            "profile_per_pool": profile, "rows": len(rows), "qids": rows["qid"].n_unique(),
            "views": int(nviews.sum()), "scored_rows": int(np.count_nonzero(nviews)),
            "workers": workers, "reused_rows": int(reusable.sum()),
            "features": file_digest(out / "features.parquet")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile-per-pool", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reuse-profile", type=Path, help="Verified prior feature shard on the same signed roster")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = run(args.source, args.out, args.profile_per_pool, args.workers, args.reuse_profile)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
