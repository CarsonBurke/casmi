"""Does the network of query spectra give seeds for unknown structures? (docs/ideas/query-networks.md)

Two spectra of a compound and its analogue share fragments, directly or shifted by the precursor difference.
Modified cosine (Watrous et al., PNAS 2012) scores both: peaks are sqrt-intensity weighted and unit-normalised,
a peak of one spectrum matches a peak of the other at the same m/z or at the m/z moved by the precursor m/z
difference (within `TOL_DA`), each peak is used once (pairs taken greedily by product, as matchms does), and the
score is the sum of the products of the matched pairs. A link is a pair of spectra of one polarity with a score
of at least a threshold and at least `MIN_MATCHED` matched pairs (the GNPS networking rule).

Spectra are read as the library search reads them (`casmi.analogs._clean`: peaks below precursor - 1.6, 1 % noise
cut, centroided at 0.05 Da), high resolution only, of the query's polarity, every collision energy and adduct;
a query with several spectra links through its best spectrum pair. The precursor difference that shifts peaks
is the measured m/z difference; the difference that names an edit is the adduct-corrected neutral mass
difference.

Search is exact without scoring every pair. All library peaks are sorted once by m/z and once by neutral loss;
a query spectrum accumulates, per library spectrum, the sum over its peaks of the largest product any match of
that peak offers (`_bound`). No assignment can score above that sum, so only library spectra whose bound reaches
the floor are scored, and the best link below the floor is found by walking the bound downwards until it falls
under the best score seen.

    python -m casmi.studies.netseed test --out OUT     # visible test queries against each other and the library
    python -m casmi.studies.netseed eval --out OUT     # evaluation queries likewise, own structures excluded
    python -m casmi.studies.netseed seeds --out OUT    # how close linked neighbours are to the truth
    python -m casmi.studies.netseed report --out OUT

Every stage writes its tables under OUT and is skipped when they exist.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.analogs import _cleaned
from casmi.chem import (
    formula_mass,
    formula_vector,
    metric_key,
    morgan_fingerprints,
    parse_adduct,
    parse_formula,
)
from casmi.data.library import reference_store, reference_structures
from casmi.eval.library import eval_library
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
TOL_DA = 0.02  # fragment match tolerance, the analog search's
MIN_MATCHED = 6
FLOOR = 0.5  # links are kept from this score; below it only a spectrum's best is known
THRESHOLDS = (0.6, 0.7, 0.8)
SAME_MASS_DA = 0.01  # two precursors' neutral masses closer than this are one mass (and one tailoring difference)
MAX_WALK = 20_000  # library spectra scored below the floor in search of a spectrum's best link
K_NEIGHBOURS = 20  # linked structures kept per query for the seed study: the shortlist seeds are the best of 20
NEAR_TANIMOTO = 0.7
NEAR_EDITS = 6  # `casmi.e2s.coupling`'s n_diff; a moved substituent is 4, an added methyl or hydroxyl 4
MODES = ("positive", "negative")
# Formula differences that tailoring makes between members of a natural-product family.
TAILORING = {
    "H2": "H2", "CH2": "CH2", "O": "O", "H2O": "H2O", "CO": "CO", "C2H4": "C2H4", "CH2O": "CH2O", "O2": "O2",
    "C2H2O": "C2H2O (acetyl)", "CO2": "CO2", "C3H6": "C3H6", "C5H8": "C5H8 (prenyl)", "SO3": "SO3",
    "C3H2O3": "C3H2O3 (malonyl)", "C5H8O4": "C5H8O4 (pentose)", "C10H16": "C10H16 (geranyl)",
    "C6H10O4": "C6H10O4 (deoxyhexose)", "C7H4O4": "C7H4O4 (galloyl)", "C6H10O5": "C6H10O5 (hexose)",
    "C9H6O3": "C9H6O3 (caffeoyl)", "C6H8O6": "C6H8O6 (glucuronide)", "C10H8O3": "C10H8O3 (feruloyl)",
}
TAILORING_MASS = {name: formula_mass(parse_formula(f)) for f, name in TAILORING.items()}
_SLACK = 1e-3  # the bound's extra tolerance (float32 neutral losses) and score margin


# ------------------------------------------------------------------------------------------------ spectra
@dataclass(frozen=True)
class Peaks:
    """Cleaned spectra, packed: spectrum i's peaks are `mz[off[i]:off[i + 1]]`, ascending, with unit-norm sqrt
    intensities `w`. `row` is the spectrum's row in its store, `owner` what it is a spectrum of (a query or a
    library structure) and `mass` its adduct-corrected neutral mass (NaN for an adduct that does not parse)."""

    mz: np.ndarray
    w: np.ndarray
    off: np.ndarray
    precursor: np.ndarray
    mass: np.ndarray
    positive: np.ndarray
    row: np.ndarray
    owner: np.ndarray

    def __len__(self) -> int:
        return len(self.row)

    def take(self, keep: np.ndarray) -> Peaks:
        idx = np.flatnonzero(keep)
        lens = np.diff(self.off)[idx]
        pos = np.repeat(self.off[idx] - (np.cumsum(lens) - lens), lens) + np.arange(int(lens.sum()))
        return Peaks(self.mz[pos], self.w[pos], np.concatenate([[0], np.cumsum(lens)]), self.precursor[idx],
                     self.mass[idx], self.positive[idx], self.row[idx], self.owner[idx])


def weights(intensity: np.ndarray) -> np.ndarray:
    """Unit-norm sqrt intensities of one spectrum."""
    w = np.sqrt(intensity.astype(np.float64))
    norm = np.sqrt((w * w).sum())
    return (w / norm if norm > 0 else w).astype(np.float32)


def pack(spectra: list[np.ndarray], precursor: np.ndarray, mass: np.ndarray, positive: np.ndarray, row: np.ndarray,
         owner: np.ndarray) -> Peaks:
    """`Peaks` of (n, 2) m/z-intensity arrays sorted by m/z."""
    lens = np.array([len(s) for s in spectra], np.int64)
    mz = np.concatenate([s[:, 0] for s in spectra]).astype(np.float32) if len(spectra) else np.zeros(0, np.float32)
    w = np.concatenate([weights(s[:, 1]) for s in spectra]) if len(spectra) else np.zeros(0, np.float32)
    return Peaks(mz, w, np.concatenate([[0], np.cumsum(lens)]), np.asarray(precursor, np.float64),
                 np.asarray(mass, np.float64), np.asarray(positive, bool), np.asarray(row, np.int64),
                 np.asarray(owner, np.int64))


def neutral_masses(store: SpectrumStore, rows: np.ndarray) -> np.ndarray:
    """Adduct-corrected neutral mass of each store row's precursor; NaN where the adduct does not parse."""
    names = store.meta["adduct"].to_numpy()[rows]
    adducts = {a: parse_adduct(a) for a in set(names.tolist())}
    return np.array([adducts[a].neutral_mass(mz) if adducts[a] is not None else np.nan
                     for a, mz in zip(names.tolist(), store.precursor_mz[rows].tolist(), strict=True)])


def load_peaks(store: SpectrumStore, rows: np.ndarray, owner: np.ndarray, workers: int, cache_dir: Path | None = None
               ) -> Peaks:
    """`Peaks` of store rows, cleaned as the library search cleans them. With `cache_dir` the cleaned peaks are
    kept there (for the rows they were made of) and read back."""
    rows = np.asarray(rows, np.int64)
    meta = (store.precursor_mz[rows], neutral_masses(store, rows), store.meta["mode"].to_numpy()[rows] == "positive",
            rows, owner)
    if cache_dir is not None and (cache_dir / "rows.npy").exists() and np.array_equal(np.load(cache_dir / "rows.npy"), rows):
        return Peaks(np.load(cache_dir / "mz.npy"), np.load(cache_dir / "w.npy"), np.load(cache_dir / "off.npy"),
                     *(np.asarray(m) for m in meta))
    peaks = pack(_cleaned(store, rows, workers), *meta)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for name in ("mz", "w", "off"):
            np.save(cache_dir / f"{name}.npy", getattr(peaks, name))
        np.save(cache_dir / "rows.npy", rows)  # last: the cache is complete once its rows are named
    return peaks


# ------------------------------------------------------------------------------------------------ similarity
@njit(cache=True, nogil=True)
def _matches(mz_a, mz_b, shift, tol, out_a, out_b, n):
    """Appends to `out_*` from position `n` the pairs (i, j) with |mz_a[i] - shift - mz_b[j]| <= tol and returns
    the count; pairs beyond the arrays' length are counted, not written."""
    lo = 0
    for i in range(len(mz_a)):
        t = np.float64(mz_a[i]) - shift
        while lo < len(mz_b) and mz_b[lo] < t - tol:
            lo += 1
        j = lo
        while j < len(mz_b) and mz_b[j] <= t + tol:
            if n < len(out_a):
                out_a[n] = i
                out_b[n] = j
            n += 1
            j += 1
    return n


@njit(cache=True, nogil=True)
def modified_cosine(mz_a, w_a, mz_b, w_b, shift, tol):
    """(score, matched pairs) of two spectra with ascending m/z and unit-norm weights, `shift` the precursor m/z
    of a minus that of b. A peak of a matches a peak of b at its own m/z or at its m/z less `shift`; pairs are
    taken greedily by descending product, each peak once. With |shift| <= tol this is the cosine."""
    size = 2 * (len(mz_a) + len(mz_b)) + 1
    while True:
        ia = np.empty(size, np.int64)
        ib = np.empty(size, np.int64)
        n = _matches(mz_a, mz_b, 0.0, tol, ia, ib, 0)
        if abs(shift) > tol:
            n = _matches(mz_a, mz_b, shift, tol, ia, ib, n)
        if n <= size:
            break
        size = n
    prod = np.empty(n, np.float64)
    for k in range(n):
        prod[k] = np.float64(w_a[ia[k]]) * np.float64(w_b[ib[k]])
    used_a = np.zeros(len(mz_a), np.bool_)
    used_b = np.zeros(len(mz_b), np.bool_)
    score, matched = 0.0, 0
    for k in np.argsort(-prod, kind="mergesort"):
        if not used_a[ia[k]] and not used_b[ib[k]]:
            used_a[ia[k]] = True
            used_b[ib[k]] = True
            score += prod[k]
            matched += 1
    return score, matched


@dataclass(frozen=True)
class Index:
    """A library's peaks sorted by m/z (`frag_*`) and by neutral loss, precursor m/z less m/z (`loss_*`), each
    with its spectrum and weight."""

    frag_mz: np.ndarray
    frag_spec: np.ndarray
    frag_w: np.ndarray
    loss_mz: np.ndarray
    loss_spec: np.ndarray
    loss_w: np.ndarray


def build_index(lib: Peaks) -> Index:
    spec = np.repeat(np.arange(len(lib), dtype=np.int32), np.diff(lib.off))
    loss = (lib.precursor[spec] - lib.mz).astype(np.float32)
    by_mz, by_loss = np.argsort(lib.mz, kind="stable"), np.argsort(loss, kind="stable")
    return Index(lib.mz[by_mz], spec[by_mz], lib.w[by_mz], loss[by_loss], spec[by_loss], lib.w[by_loss])


@njit(cache=True, nogil=True)
def _accumulate(values, w, sorted_mz, sorted_spec, sorted_w, tol, acc, stamp, best):
    """Adds to `acc[s]`, per query peak i, what its best match so far in library spectrum s gains: `best[s]` is
    the largest product of peak `stamp[s]` with a peak of s."""
    for i in range(len(values)):
        lo = np.searchsorted(sorted_mz, np.float32(values[i] - tol))
        for k in range(lo, len(sorted_mz)):
            if sorted_mz[k] > values[i] + tol:
                break
            s = sorted_spec[k]
            p = w[i] * sorted_w[k]
            if stamp[s] != i:
                stamp[s] = i
                best[s] = p
                acc[s] += p
            elif p > best[s]:
                acc[s] += p - best[s]
                best[s] = p


@njit(cache=True, nogil=True)
def _bound(mz, w, precursor, frag_mz, frag_spec, frag_w, loss_mz, loss_spec, loss_w, n_lib, tol):
    """Per library spectrum, an upper bound of its modified cosine with the query spectrum: the sum over the
    query's peaks of the largest product among the peak's direct and shifted matches."""
    acc = np.zeros(n_lib, np.float32)
    stamp = np.full(n_lib, -1, np.int32)
    best = np.zeros(n_lib, np.float32)
    _accumulate(mz.astype(np.float64), w, frag_mz, frag_spec, frag_w, tol + _SLACK, acc, stamp, best)
    _accumulate(precursor - mz.astype(np.float64), w, loss_mz, loss_spec, loss_w, tol + _SLACK, acc, stamp, best)
    return acc


@njit(cache=True, nogil=True)
def _search(q, q_mz, q_w, q_off, q_prec, l_mz, l_w, l_off, l_prec, l_owner, excluded,
            frag_mz, frag_spec, frag_w, loss_mz, loss_spec, loss_w, tol, floor, min_matched, max_walk):
    """Links of query spectrum `q`: (library spectra, scores, matched pairs) of every library spectrum scoring at
    least `floor` with at least `min_matched` pairs, then (best score with enough pairs, its library spectrum,
    its pairs, best score with any number of pairs, library spectra scored, whether the walk below the floor was
    cut short). Library spectra owned by one of `excluded` are never linked."""
    a_mz, a_w = q_mz[q_off[q]:q_off[q + 1]], q_w[q_off[q]:q_off[q + 1]]
    n_lib = len(l_prec)
    acc = _bound(a_mz, a_w, q_prec[q], frag_mz, frag_spec, frag_w, loss_mz, loss_spec, loss_w, n_lib, tol)
    if len(excluded):
        for s in range(n_lib):
            for e in excluded:
                if l_owner[s] == e:
                    acc[s] = 0.0
    cand = np.flatnonzero(acc >= floor - _SLACK)
    out_l = np.empty(len(cand), np.int64)
    out_s = np.empty(len(cand), np.float32)
    out_n = np.empty(len(cand), np.int32)
    kept, best, best_l, best_n, best_any, scored = 0, 0.0, -1, 0, 0.0, len(cand)
    for s in cand:
        score, n = modified_cosine(a_mz, a_w, l_mz[l_off[s]:l_off[s + 1]], l_w[l_off[s]:l_off[s + 1]],
                                   q_prec[q] - l_prec[s], tol)
        best_any = max(best_any, score)
        if n >= min_matched:
            if score > best:
                best, best_l, best_n = score, s, n
            if score >= floor:
                out_l[kept], out_s[kept], out_n[kept] = s, score, n
                kept += 1
    cut = False
    if best < floor:
        rest = np.flatnonzero((acc < floor - _SLACK) & (acc > 0))
        rest = rest[np.argsort(-acc[rest], kind="mergesort")]
        for k in range(len(rest)):
            s = rest[k]
            if acc[s] + _SLACK <= best:
                break
            if k >= max_walk:
                cut = True
                break
            score, n = modified_cosine(a_mz, a_w, l_mz[l_off[s]:l_off[s + 1]], l_w[l_off[s]:l_off[s + 1]],
                                       q_prec[q] - l_prec[s], tol)
            scored += 1
            best_any = max(best_any, score)
            if n >= min_matched and score > best:
                best, best_l, best_n = score, s, n
    return out_l[:kept], out_s[:kept], out_n[:kept], best, best_l, best_n, best_any, scored, cut


LINKS = {"q": pl.Int64, "l": pl.Int64, "score": pl.Float32, "matched": pl.Int32}
BEST = {"q": pl.Int64, "best": pl.Float64, "best_l": pl.Int64, "best_matched": pl.Int64, "best_any": pl.Float64,
        "scored": pl.Int64, "cut": pl.Boolean}


def search(query: Peaks, lib: Peaks, excluded: list[np.ndarray] | None = None, threads: int = 8, tol: float = TOL_DA,
           floor: float = FLOOR, min_matched: int = MIN_MATCHED, max_walk: int = MAX_WALK
           ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(LINKS, BEST) of every query spectrum against the library spectra of its polarity; `q` and `l` are
    positions in `query` and `lib`. `excluded[q]` are the library owners query spectrum q is never linked to."""
    links, best = [pl.DataFrame(schema=LINKS)], [pl.DataFrame(schema=BEST)]
    no_one = np.zeros(0, np.int64)
    for positive in (True, False):
        qs, ls = np.flatnonzero(query.positive == positive), np.flatnonzero(lib.positive == positive)
        if not len(qs) or not len(ls):
            continue
        part = lib.take(lib.positive == positive)
        index = build_index(part)

        def one(q: int, part: Peaks = part, index: Index = index):
            return _search(q, query.mz, query.w, query.off, query.precursor, part.mz, part.w, part.off, part.precursor,
                           part.owner, no_one if excluded is None else excluded[q], index.frag_mz, index.frag_spec,
                           index.frag_w, index.loss_mz, index.loss_spec, index.loss_w, tol, floor, min_matched, max_walk)

        with ThreadPoolExecutor(threads) as pool:
            results = list(pool.map(one, qs.tolist()))
        counts = [len(r[0]) for r in results]
        links.append(pl.DataFrame({"q": np.repeat(qs, counts), "l": ls[np.concatenate([r[0] for r in results])],
                                   "score": np.concatenate([r[1] for r in results]),
                                   "matched": np.concatenate([r[2] for r in results])}, schema=LINKS))
        best.append(pl.DataFrame({"q": qs, "best": [r[3] for r in results],
                                  "best_l": [int(ls[r[4]]) if r[4] >= 0 else -1 for r in results],
                                  "best_matched": [r[5] for r in results], "best_any": [r[6] for r in results],
                                  "scored": [r[7] for r in results], "cut": [r[8] for r in results]}, schema=BEST))
    return pl.concat(links), pl.concat(best).sort("q")


# ------------------------------------------------------------------------------------------------ link tables
def tailoring(delta: pl.Expr) -> pl.Expr:
    """The tailoring difference whose mass |delta| is, within `SAME_MASS_DA`; null for any other difference."""
    out = pl.lit(None, pl.String)
    for name, mass in TAILORING_MASS.items():
        out = pl.when((delta.abs() - mass).abs() <= SAME_MASS_DA).then(pl.lit(name)).otherwise(out)
    return out


def annotated(links: pl.DataFrame, best: pl.DataFrame, query: Peaks, lib: Peaks) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The tables of `search` with what the two spectra are: `query` and `neighbour` (owners), their store rows,
    the neutral mass difference `delta` (query less neighbour) and whether it is no difference."""
    def named(frame: pl.DataFrame, q: str, at: str) -> pl.DataFrame:
        pos = np.maximum(frame[at].to_numpy(), 0)
        linked = pl.Series(frame[at].to_numpy() >= 0)
        delta = pl.Series(query.mass[frame[q].to_numpy()] - lib.mass[pos])
        return frame.with_columns(
            query=pl.Series(query.owner[frame[q].to_numpy()]), q_row=pl.Series(query.row[frame[q].to_numpy()]),
            neighbour=pl.when(linked).then(pl.Series(lib.owner[pos])), l_row=pl.when(linked).then(pl.Series(lib.row[pos])),
            delta=pl.when(linked).then(delta).fill_nan(None),
        ).with_columns(same_mass=pl.col("delta").abs() <= SAME_MASS_DA)
    return named(links, "q", "l"), named(best, "q", "best_l")


def stage(out: Path, name: str, query: Peaks, lib: Peaks, excluded: list[np.ndarray] | None, threads: int) -> None:
    """`search` written as OUT/links_NAME.parquet and OUT/best_NAME.parquet, with the throughput printed."""
    t0 = time.perf_counter()
    links, best = annotated(*search(query, lib, excluded, threads), query, lib)
    seconds = time.perf_counter() - t0
    pairs = sum(int((query.positive == p).sum()) * int((lib.positive == p).sum()) for p in (True, False))
    print(f"{name}: {len(query)} x {len(lib)} spectra, {pairs:.3g} same-polarity pairs in {seconds:.1f} s "
          f"({pairs / seconds:.3g} pairs/s, {threads} threads); {int(best['scored'].sum())} scored exactly; "
          f"{links.height} links >= {FLOOR}; walks cut short: {int(best['cut'].sum())}", flush=True)
    links.write_parquet(out / f"links_{name}.parquet")
    best.write_parquet(out / f"best_{name}.parquet")


def query_peaks(queries: pl.DataFrame, store: SpectrumStore, workers: int) -> Peaks:
    """The spectra of `queries` (qid, spectra), owned by their qid."""
    qs = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls("spectra")
    rows = qs["spectra"].to_numpy().astype(np.int64)
    return load_peaks(store, rows, qs["qid"].to_numpy().astype(np.int64), workers)


def library_peaks(store: SpectrumStore, usable: np.ndarray, workers: int, cache_dir: Path) -> Peaks:
    """The usable high-resolution library spectra, owned by their structure's mol id."""
    rows = np.flatnonzero(usable & store.high_res)
    return load_peaks(store, rows, store.mol_id[rows].astype(np.int64), workers, cache_dir)


def own_spectra(peaks: Peaks) -> list[np.ndarray]:
    """Per spectrum, its own owner: what a query is never linked to among queries."""
    return [np.array([o], np.int64) for o in peaks.owner.tolist()]


def test(args: argparse.Namespace) -> None:
    """The visible test queries against each other and against the reference library. The visible test is a
    placeholder of enveda-180 training spectra (docs/DESIGN.md): the library holds every query's spectra under its
    structure (`--visible-truth`). As for a hidden query, no test structure stays on the library side, by key or
    tautomer (`own_structures`)."""
    store = SpectrumStore(ROOT / "data/test/spectra_store")
    queries = read_queries(ROOT / "data/test/queries.parquet")
    query = query_peaks(queries, store, args.workers)
    if not (args.out / "best_test_test.parquet").exists():
        stage(args.out, "test_test", query, query, own_spectra(query), args.threads)
    if (args.out / "best_test_lib.parquet").exists():
        return
    reference = reference_store()
    structures = reference_structures(["mol_id", "key", "formula", "smiles"])
    truth = pl.read_parquet(args.visible_truth).select("molecule_id", smiles="normalized_smiles")
    known = queries.select("qid", "molecule_id").join(truth, on="molecule_id").join(
        structures.select("smiles", "key", "formula"), on="smiles")
    own = _staged(args.out / "test_structures.parquet", lambda: own_structures(known, structures, args.workers))
    print(f"test library: {known.height} of {queries.height} queries have their structure in the library; "
          f"{own['mol_id'].n_unique()} structures removed")
    lib = library_peaks(reference, np.ones(len(reference), bool), args.workers, args.out / "cache/library")
    stage(args.out, "test_lib", query, lib.take(~np.isin(reference.mol_id[lib.row], own["mol_id"].to_numpy())), None,
          args.threads)


def _keys(smiles: list[str]) -> list[str | None]:
    return [metric_key(s) for s in smiles]


def own_structures(queries: pl.DataFrame, structures: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, mol_id): the library structures that are a query's own, by its `key` or, among the structures of
    its formula, by the tautomer-canonical `metric_key` (the guard of `casmi.studies.mmp_reach`)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    by_key = queries.select("qid", "key").join(structures.select("mol_id", "key"), on="key").select("qid", "mol_id")
    same = structures.join(queries.select("formula").unique(), on="formula", how="semi").select("mol_id", "formula", "smiles")
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
        chunks = [same["smiles"].to_list()[i:i + 512] for i in range(0, same.height, 512)]
        lib_keys = [k for part in pool.map(_keys, chunks) for k in part]
        chunks = [queries["smiles"].to_list()[i:i + 512] for i in range(0, queries.height, 512)]
        query_keys = [k for part in pool.map(_keys, chunks) for k in part]
    by_metric = (queries.select("qid", "formula", metric=pl.Series(query_keys, dtype=pl.String)).drop_nulls("metric")
                 .join(same.select("mol_id", "formula", metric=pl.Series(lib_keys, dtype=pl.String)), on=["formula", "metric"])
                 .select("qid", "mol_id"))
    return pl.concat([by_key, by_metric.cast(by_key.schema)]).unique().sort("qid", "mol_id")


def evaluation(args: argparse.Namespace) -> None:
    """Evaluation queries against each other and against the library the models trained on: the reference
    library without the held-out structures and spectra and without mirrors of C1 query spectra
    (`casmi.eval.library.eval_library`), and per query without its own structure (`own_structures`)."""
    reference = reference_store()  # query spectra index its first rows, the corpus
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    query = query_peaks(queries, reference, args.workers)
    if not (args.out / "best_eval_eval.parquet").exists():
        stage(args.out, "eval_eval", query, query, own_spectra(query), args.threads)
    if (args.out / "best_eval_lib.parquet").exists():
        return
    own = _staged(args.out / "own_structures.parquet",
                  lambda: own_structures(queries, reference_structures(["mol_id", "key", "formula", "smiles"]), args.workers))
    usable = eval_library(reference, queries, np.load(ROOT / "data/splits/train_excluded_spectra.npy"),
                          np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    usable[queries["spectra"].explode(empty_as_null=True).drop_nulls().to_numpy().astype(np.int64)] = False
    lib = library_peaks(reference, usable, args.workers, args.out / "cache/eval_library")
    mine = dict(own.group_by("qid").agg("mol_id").iter_rows())
    excluded = [np.array(mine.get(q, []), np.int64) for q in query.owner.tolist()]
    stage(args.out, "eval_lib", query, lib, excluded, args.threads)


def _staged(path: Path, build) -> pl.DataFrame:
    if not path.exists():
        frame = build()
        tmp = path.with_suffix(".tmp")
        frame.write_parquet(tmp)
        tmp.replace(path)
    return pl.read_parquet(path)


# ------------------------------------------------------------------------------------------------ seeds
def neighbours(links: pl.DataFrame, k: int = K_NEIGHBOURS) -> pl.DataFrame:
    """Per query its `k` best linked neighbours (query, neighbour, score, matched, delta, rows of the best
    spectrum pair, rank from 1), a neighbour scored by its best spectrum pair."""
    return (links.sort(["query", "score", "neighbour", "q_row", "l_row"], descending=[False, True, False, False, False])
            .unique(["query", "neighbour"], keep="first", maintain_order=True)
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("query")).filter(pl.col("rank") <= k)
            .select("query", "neighbour", "rank", "score", "matched", "delta", "same_mass", "q_row", "l_row"))


@cache
def _cuts(smiles: str) -> tuple[tuple, ...]:
    """`casmi.studies.mmp_reach`'s single cuts of a structure: (core, substituent, core atoms, substituent
    atoms, core without its mark) each."""
    from casmi.studies.mmp_reach import _single

    return tuple((r[1], r[2], r[3], r[4], r[7]) for r in _single((0, smiles))[1])


_VOCABULARY: frozenset[str] = frozenset()


def _set_vocabulary(subs: frozenset[str]) -> None:
    global _VOCABULARY
    _VOCABULARY = subs


def exchange(truth: str, seed: str) -> tuple[bool, bool]:
    """(one exchange, one move) from `seed` to `truth` as `mmp_reach.one_exchange` reads them between a molecule
    and a world molecule, cores compared as strings: a cut of the truth whose core is at least half of it and
    whose substituent is in the vocabulary, and the seed carries that core with another substituent on the same
    mark (exchange; either may be a hydrogen), or carries the unmarked core with a group on another atom (move)."""
    from casmi.studies.mmp_reach import HYDROGEN

    theirs = _cuts(seed)
    marked = {}
    for core, sub, *_ in theirs:
        marked.setdefault(core, set()).add(sub)
    free = {}
    for core, _, _, _, unmarked in theirs:
        if unmarked is not None:
            free.setdefault(unmarked, set()).add(core)
    one = moved = False
    for core, sub, n_core, n_sub, unmarked in _cuts(truth):
        if n_core < n_sub or sub not in _VOCABULARY:
            continue
        one |= bool(marked.get(core, set()) - {sub})
        moved |= sub != HYDROGEN and bool(free.get(unmarked, set()) - {core})
    return one, moved


def _exchanges(pairs: list[tuple[str, str]]) -> list[tuple[bool, bool]]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [exchange(a, b) for a, b in pairs]


def exchanges(pairs: pl.DataFrame, vocabulary: frozenset[str], workers: int) -> pl.DataFrame:
    """`pairs` (truth SMILES `a`, seed SMILES `b`), sorted so that a molecule's pairs are adjacent (workers keep
    what they parsed), with `one` and `moved` (`exchange`)."""
    import multiprocessing as mp

    pairs = pairs.sort("a", "b")
    ab = list(zip(pairs["a"].to_list(), pairs["b"].to_list(), strict=True))
    with mp.get_context("forkserver").Pool(workers, initializer=_set_vocabulary, initargs=(vocabulary,)) as pool:
        flags = [f for part in pool.imap(_exchanges, [ab[i:i + 16] for i in range(0, len(ab), 16)]) for f in part]
    return pairs.with_columns(one=pl.Series([f[0] for f in flags], dtype=pl.Boolean),
                              moved=pl.Series([f[1] for f in flags], dtype=pl.Boolean))


def relations(pairs: pl.DataFrame, vocabulary: frozenset[str], workers: int) -> pl.DataFrame:
    """`pairs` (truth SMILES `a`, seed SMILES `b`) with `tanimoto` (Morgan), `n_diff` (`casmi.e2s.coupling`,
    across formulas: unmatched atoms counted; an upper bound found within a time budget, so looser on a loaded
    machine), and `one`, `moved` (`exchange`)."""
    from casmi.e2s.coupling import couple_pairs

    pairs = exchanges(pairs, vocabulary, workers)
    a, b = pairs["a"].to_list(), pairs["b"].to_list()
    fa, fb = morgan_fingerprints(a, workers), morgan_fingerprints(b, workers)
    inter = np.bitwise_count(fa & fb).sum(1)
    union = np.bitwise_count(fa | fb).sum(1)
    coupled = couple_pairs(list(zip(a, b, strict=True)), workers=workers, across=True)
    return pairs.with_columns(tanimoto=pl.Series(inter / np.maximum(union, 1), dtype=pl.Float32), n_diff=coupled["n_diff"])


def formula_difference(a: pl.Series, b: pl.Series) -> pl.Series:
    """The tailoring difference between two formula columns, "same" for one formula, null for any other."""
    names = {tuple(formula_vector(parse_formula(f)).tolist()): name for f, name in TAILORING.items()}
    out = []
    for fa, fb in zip(a.to_list(), b.to_list(), strict=True):
        try:
            d = formula_vector(parse_formula(fa)) - formula_vector(parse_formula(fb))
        except (ValueError, KeyError):
            out.append(None)
            continue
        out.append("same" if not d.any() else names.get(tuple(d.tolist())) or names.get(tuple((-d).tolist())))
    return pl.Series(out, dtype=pl.String)


def seeds(args: argparse.Namespace) -> None:
    """Each evaluation query's linked neighbours (library structures, and other evaluation queries by their true
    structure) and the top 20 same-formula rows of its served shortlist, related to its true structure."""
    queries = read_queries(ROOT / "data/splits/queries.parquet").select(
        pl.col("qid").cast(pl.Int64), "pool", "cls", a="smiles", formula="formula", mass="mass")
    structures = reference_structures(["mol_id", "smiles", "formula", "mass"]).cast({"mol_id": pl.Int64})
    vocab = pl.read_parquet(args.vocabulary).filter(pl.col("cores") >= args.min_cores)
    vocabulary = frozenset(vocab["sub"].to_list())
    served = (pl.scan_parquet(args.ranked).sort("rank_score", descending=True).group_by("qid").first()
              .select(pl.col("qid").cast(pl.Int64), top1_true="is_true").collect())
    sources = {
        "lib": structures.rename({"mol_id": "neighbour", "smiles": "b", "formula": "n_formula", "mass": "n_mass"}),
        "eval": queries.select(neighbour="qid", b="a", n_formula="formula", n_mass="mass").join(
            served.rename({"qid": "neighbour"}), on="neighbour", how="left"),
    }
    for name, source in sources.items():
        def build(name: str = name, source: pl.DataFrame = source) -> pl.DataFrame:
            near = neighbours(pl.read_parquet(args.out / f"links_eval_{name}.parquet"))
            near = near.rename({"query": "qid"}).join(queries, on="qid").join(source, on="neighbour")
            near = near.with_columns(difference=formula_difference(near["formula"], near["n_formula"]),
                                     mass_agrees=((pl.col("mass") - pl.col("n_mass")) - pl.col("delta")).abs() <= SAME_MASS_DA)
            return relations(near, vocabulary, args.workers)
        _staged(args.out / f"seeds_{name}.parquet", build)

    def shortlist() -> pl.DataFrame:
        pairs = pl.read_parquet(args.shortlist_pairs).filter(pl.col("score_rank") <= K_NEIGHBOURS)
        pairs = pairs.select(pl.col("qid").cast(pl.Int64), "a", "b", "tanimoto", "n_diff", rank="score_rank").sort("a", "b")
        parts = args.out / "seeds_shortlist.parts"  # the stage resumes by block
        parts.mkdir(exist_ok=True)
        return pl.concat([_staged(parts / f"part-{i // 4096:05d}.parquet",
                                  lambda block=pairs[i:i + 4096]: exchanges(block, vocabulary, args.workers))
                          for i in range(0, pairs.height, 4096)])
    _staged(args.out / "seeds_shortlist.parquet", shortlist)


# ------------------------------------------------------------------------------------------------ report
def _markdown(frame: pl.DataFrame) -> str:
    def cell(v: object) -> str:
        return "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")

    rows = [frame.columns, ["---"] * frame.width, *([cell(v) for v in r] for r in frame.iter_rows())]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def connectivity(links: pl.DataFrame, best: pl.DataFrame, owners: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group of `owners` (query, and the `by` columns): queries, quantiles of a query's best link score (at
    least `MIN_MATCHED` pairs; 0 for none) and, per threshold, the share of queries with a link, with a link at
    the same neutral mass and with one at another mass."""
    per = owners.join(best.group_by("query").agg(best=pl.col("best").max()), on="query", how="left").with_columns(
        pl.col("best").fill_null(0.0))
    for t in THRESHOLDS:
        at = links.filter(pl.col("score") >= t).group_by("query").agg(
            same=pl.col("same_mass").fill_null(False).any(), other=(~pl.col("same_mass").fill_null(True)).any())
        per = per.join(at.rename({"same": f"same{t}", "other": f"other{t}"}), on="query", how="left").with_columns(
            pl.col(f"same{t}", f"other{t}").fill_null(False))
    return per.group_by(by, maintain_order=True).agg(
        queries=pl.len(), p25=pl.col("best").quantile(0.25), p50=pl.col("best").median(), p75=pl.col("best").quantile(0.75),
        **{f"{name}>={t}": expr.mean() for t in THRESHOLDS for name, expr in (
            ("link", pl.col(f"same{t}") | pl.col(f"other{t}")), ("same", pl.col(f"same{t}")), ("other", pl.col(f"other{t}")))})


def differences(links: pl.DataFrame, threshold: float, symmetric: bool) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Of the linked (query, neighbour) pairs at `threshold` (each unordered pair once when `symmetric`): the
    counts by kind of neutral mass difference (same mass, each tailoring difference, other, unknown adduct),
    the commonest other differences, rounded to 0.01 Da, and the counts by size of the difference."""
    pairs = neighbours(links.filter(pl.col("score") >= threshold), k=1 << 30)
    if symmetric:
        pairs = pairs.filter(pl.col("query") < pl.col("neighbour"))
    kind = (pl.when(pl.col("delta").is_null()).then(pl.lit("unknown adduct")).when(pl.col("same_mass")).then(pl.lit("same mass"))
            .otherwise(tailoring(pl.col("delta")).fill_null("other")))
    pairs = pairs.with_columns(kind=kind)
    counts = pairs.group_by("kind").agg(pairs=pl.len()).with_columns(share=pl.col("pairs") / pairs.height).sort("pairs", descending=True)
    other = (pairs.filter(pl.col("kind") == "other").group_by(delta=pl.col("delta").abs().round(2)).agg(pairs=pl.len())
             .sort("pairs", "delta", descending=[True, False]).head(12))
    edges = (SAME_MASS_DA, 20.0, 50.0, 100.0, 200.0)
    labels = ["same mass", *(f"{a:g}-{b:g} Da" for a, b in zip(edges, edges[1:], strict=False)), f"over {edges[-1]:g} Da"]
    sizes = (pairs.drop_nulls("delta").group_by(size=pl.col("delta").abs().cut(edges, labels=labels).cast(pl.String))
             .agg(pairs=pl.len()).with_columns(share=pl.col("pairs") / pl.col("pairs").sum())
             .sort(pl.col("size").replace_strict({name: i for i, name in enumerate(labels)}, return_dtype=pl.Int32)))
    return counts, other, sizes


def chance_tailoring(masses: np.ndarray) -> float:
    """Share of all pairs of `masses` at different mass whose difference is a tailoring difference: what the
    tailoring share of linked pairs is to be read against."""
    d = np.abs(masses[:, None] - masses[None])[np.triu_indices(len(masses), 1)]
    d = d[d > SAME_MASS_DA]
    table = np.array(list(TAILORING_MASS.values()))
    return float((np.abs(d[:, None] - table[None]).min(1) <= SAME_MASS_DA).mean())


def components(links: pl.DataFrame, threshold: float, n: int) -> tuple[int, int, int]:
    """(components of two or more queries, queries in them, the largest) of the query network at `threshold`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    at = links.filter(pl.col("score") >= threshold)
    graph = coo_matrix((np.ones(at.height), (at["query"].to_numpy(), at["neighbour"].to_numpy())), shape=(n, n))
    sizes = np.bincount(connected_components(graph, directed=False)[1])
    sizes = sizes[sizes > 1]
    return len(sizes), int(sizes.sum()), int(sizes.max(initial=0))


CRITERIA = {"tanimoto": pl.col("tanimoto").max() >= NEAR_TANIMOTO, "edits": pl.col("n_diff").min() <= NEAR_EDITS,
            "exchange": pl.col("one").any(), "exchange_or_move": (pl.col("one") | pl.col("moved")).any()}


def near(seeds: pl.DataFrame, k: int, threshold: float | None = None) -> pl.DataFrame:
    """Per query with a seed (at `threshold`, for links): whether one of its `k` best seeds is near the truth
    by each of `CRITERIA`. Seeds are re-ranked, so a filtered table reads as its own source."""
    if threshold is not None:
        seeds = seeds.filter(pl.col("score") >= threshold)
        seeds = seeds.sort(["qid", "score", "rank"], descending=[False, True, False])
    else:
        seeds = seeds.sort("qid", "rank")
    seeds = seeds.with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid")).filter(pl.col("rank") <= k)
    return seeds.group_by("qid").agg(**{name: expr.fill_null(False) for name, expr in CRITERIA.items()})


def seed_tables(queries: pl.DataFrame, sources: dict[str, pl.DataFrame], shortlist: pl.DataFrame, threshold: float,
                k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(reach, gain) per cell of `queries` (qid, cell). Reach: per source, the share of queries with a link and,
    over all queries, with a near seed among the `k` best by each criterion. Gain: the share of queries (and
    their number) where a source has a near seed and the shortlist's top `K_NEIGHBOURS` same-formula rows do not."""
    have = near(shortlist, K_NEIGHBOURS)
    base = queries.join(have, on="qid", how="left").with_columns(pl.col(*CRITERIA).fill_null(False))
    reach = [base.group_by("cell", maintain_order=True).agg(
        source=pl.lit("shortlist top 20").first(), queries=pl.len(), linked=pl.lit(None, pl.Float64).first(),
        **{c: pl.col(c).mean() for c in CRITERIA})]
    gain = []
    for name, seeds in sources.items():
        got = near(seeds, k, threshold).with_columns(linked=pl.lit(True))
        per = base.join(got, on="qid", how="left", suffix="_net").with_columns(
            pl.col("linked", *[f"{c}_net" for c in CRITERIA]).fill_null(False))
        reach.append(per.group_by("cell", maintain_order=True).agg(
            source=pl.lit(name).first(), queries=pl.len(), linked=pl.col("linked").mean(),
            **{c: pl.col(f"{c}_net").mean() for c in CRITERIA}))
        gain.append(per.group_by("cell", maintain_order=True).agg(
            source=pl.lit(name).first(), queries=pl.len(),
            **{f"{c}{suffix}": agg(pl.col(f"{c}_net") & ~pl.col(c)) for c in CRITERIA
               for suffix, agg in (("", pl.Expr.mean), ("_n", pl.Expr.sum))}))
    return pl.concat(reach).sort("cell", maintain_order=True), pl.concat(gain).sort("cell", maintain_order=True)


def link_precision(seeds: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Per cell, what the best linked neighbour at `threshold` is to the truth: near by each criterion, of the
    truth's formula, a tailoring difference away, and whether the measured mass difference is the structures'."""
    top = (seeds.filter(pl.col("score") >= threshold).sort(["qid", "score", "rank"], descending=[False, True, False])
           .unique("qid", keep="first", maintain_order=True))
    return top.group_by("cell").agg(
        linked=pl.len(), tanimoto_median=pl.col("tanimoto").median(), tanimoto=(pl.col("tanimoto") >= NEAR_TANIMOTO).mean(),
        edits=(pl.col("n_diff") <= NEAR_EDITS).fill_null(False).mean(), exchange=pl.col("one").mean(),
        exchange_or_move=(pl.col("one") | pl.col("moved")).mean(), same_formula=(pl.col("difference") == "same").fill_null(False).mean(),
        tailoring=((pl.col("difference") != "same") & pl.col("difference").is_not_null()).mean(),
        mass_agrees=pl.col("mass_agrees").mean()).sort("cell")


def report(args: argparse.Namespace) -> None:
    out, parts = args.out, []
    test_queries = read_queries(ROOT / "data/test/queries.parquet").select(query=pl.col("qid").cast(pl.Int64), cell=pl.lit("test"))
    eval_queries = read_queries(ROOT / "data/splits/queries.parquet").select(
        query=pl.col("qid").cast(pl.Int64), cell=pl.col("pool") + " " + pl.col("cls"), pool="pool", mass="mass")
    for name, owners, by in (("test_test", test_queries, ["cell"]), ("test_lib", test_queries, ["cell"]),
                             ("eval_eval", eval_queries, ["pool"]), ("eval_lib", eval_queries, ["pool"]),
                             ("eval_eval", eval_queries, ["cell"]), ("eval_lib", eval_queries, ["cell"])):
        if not (out / f"best_{name}.parquet").exists():
            continue
        links, best = pl.read_parquet(out / f"links_{name}.parquet"), pl.read_parquet(out / f"best_{name}.parquet")
        table = connectivity(links, best, owners, by).sort(by)
        parts.append(f"## Connectivity: {name} by {by[0]}\n\nShare of queries with a link (modified cosine >= t, >= {MIN_MATCHED} "
                     f"matched pairs), with one at the same neutral mass (within {SAME_MASS_DA} Da) and with one at another "
                     f"mass; p25/p50/p75 of the query's best score.\n\n{_markdown(table)}")
        if by != ["cell"] and name.startswith("eval"):
            continue
        for t in (0.7,) if name.startswith("eval") else THRESHOLDS:
            counts, other, sizes = differences(links, t, symmetric=name in ("test_test", "eval_eval"))
            parts.append(f"## Mass differences of linked pairs: {name} at {t}\n\n{_markdown(counts)}\n\n"
                         f"Commonest other differences (Da):\n\n{_markdown(other)}\n\nBy size:\n\n{_markdown(sizes)}")
        if name == "test_test":
            store = SpectrumStore(ROOT / "data/test/spectra_store")
            first = read_queries(ROOT / "data/test/queries.parquet")["spectra"].list.first().to_numpy().astype(np.int64)
            chance = chance_tailoring(neutral_masses(store, first))
            net = [(t, *components(links, t, owners.height)) for t in THRESHOLDS]
            parts.append(f"Chance: {chance:.4f} of all test query pairs at different mass differ by a tailoring difference.\n\n"
                         + _markdown(pl.DataFrame(net, schema=["threshold", "components", "queries_in_them", "largest"], orient="row")))
    if (out / "seeds_lib.parquet").exists():
        queries = eval_queries.select(qid="query", cell="cell")
        per_query = pl.read_parquet(args.per_query).select(pl.col("qid").cast(pl.Int64), "truth_in", "best20")
        absent = queries.join(per_query.filter(~pl.col("truth_in")), on="qid", how="semi").with_columns(
            cell=pl.lit("truth absent from shortlist, ") + pl.col("cell").str.split(" ").list.first())
        lib, among = pl.read_parquet(out / "seeds_lib.parquet"), pl.read_parquet(out / "seeds_eval.parquet")
        shortlist = pl.read_parquet(out / "seeds_shortlist.parquet")
        # A neighbour the served ranker gets wrong still takes its place among a query's links, as no seed.
        wrong = ~pl.col("top1_true").fill_null(False)
        known = among.with_columns(tanimoto=pl.when(wrong).then(None).otherwise("tanimoto"),
                                   n_diff=pl.when(wrong).then(None).otherwise("n_diff"),
                                   one=pl.col("one") & ~wrong, moved=pl.col("moved") & ~wrong)
        sources = {"library link": lib, "query link, truth of neighbour": among, "query link, neighbour ranked first": known,
                   "library or ranked-first query link": pl.concat([lib, known.select(lib.columns)])}
        check = per_query.filter(~pl.col("truth_in"))
        parts.append(f"## Seeds\n\nThe coupling study's figure: best-of-20 n_diff <= {NEAR_EDITS} for "
                     f"{(check['best20'] <= NEAR_EDITS).fill_null(False).mean():.3f} of the {check.height} queries whose truth "
                     f"is absent from the shortlist. The shortlist rows below also count a candidate coupled at no "
                     f"difference (the truth's graph under another key), which that figure leaves out.")
        for t in THRESHOLDS:
            for source, seeds in (("library", lib), ("query (truth of neighbour)", among)):
                table = link_precision(seeds.join(queries, on="qid"), t)
                parts.append(f"## Best linked {source} neighbour against the truth, links at {t}\n\n{_markdown(table)}")
        for t, k in ((0.7, 1), (0.7, 5), (0.7, K_NEIGHBOURS), (0.6, K_NEIGHBOURS), (0.8, K_NEIGHBOURS)):
            for label, frame in (("all queries", queries), ("truth absent from the shortlist", absent)):
                reach, gain = seed_tables(frame, sources, shortlist, t, k)
                parts.append(f"## Near seeds, {label}: links at {t}, best {k} neighbours\n\nShare of queries with a seed "
                             f"near the truth (Tanimoto >= {NEAR_TANIMOTO}; n_diff <= {NEAR_EDITS}; one substituent exchange; "
                             f"exchange or move).\n\n{_markdown(reach)}\n\nNear seed from the source and none in the "
                             f"shortlist's top {K_NEIGHBOURS} same-formula rows (share, queries):\n\n{_markdown(gain)}")
    (out / "tables.md").write_text("\n\n".join(parts) + "\n")
    print(f"wrote {out / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("test", "eval", "seeds", "report"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12, help="processes that clean spectra and relate structures")
    ap.add_argument("--threads", type=int, default=12, help="threads that search")
    ap.add_argument("--vocabulary", type=Path, default=ROOT / "data/tmp/mmp_20261109/vocabulary.parquet",
                    help="mmp_reach's substituents with their core counts")
    ap.add_argument("--min-cores", type=int, default=5)
    ap.add_argument("--visible-truth", type=Path, default=ROOT / "data/tmp/lb_diag_20261108/visible_truth.parquet",
                    help="the visible test's molecule_id with the normalized_smiles of its library structure")
    ap.add_argument("--ranked", type=Path, default=ROOT / "data/eval_v2g/ranked_v3frag_g_s2.parquet")
    ap.add_argument("--shortlist-pairs", type=Path, default=ROOT / "data/tmp/e2s_20261109/coupling/eval_pairs_coupled/part-*.parquet",
                    help="the coupling study's pairs: each truth (a) against its shortlist's same-formula rows (b), "
                         "with score_rank, tanimoto and n_diff")
    ap.add_argument("--per-query", type=Path, default=ROOT / "data/tmp/e2s_20261109/coupling/eval_per_query.parquet")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"test": test, "eval": evaluation, "seeds": seeds, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
