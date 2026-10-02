"""Spectral analogs: library spectra that resemble a query at any precursor mass, and the structural
evidence they carry about the candidates.

A molecule without public spectra (class 2 or 3) usually has studied relatives: congeners that
fragment alike, so their spectra share the query's fragment ions or, shifted by the mass difference,
its neutral losses. Flash entropy hybrid search (Li & Fiehn, Nat. Methods 2023) scores every
high-resolution library spectrum of the query's polarity on both at once. Per query, the best
`K_ANALOGS` library structures (by their best spectrum) become analogs, and each candidate is scored
by its Morgan Tanimoto similarity to them, weighted by their spectral similarity:

    ana_max    max over analogs of sim x Tanimoto
    ana_wmean  sum of sim^4 x Tanimoto / sum of sim^4 (dominated by the closest spectra)
    ana_t1     Tanimoto to the best analog;  ana_tmax5  best Tanimoto among the top five
    ana_s1     the best analog's spectral similarity (how much the others can be trusted)

The index is built per library (eval: withheld spectra and molecules removed, as for the library
features; test: everything), written to disk, and memory-mapped by the search workers.

    uv run python -m casmi.analogs   # eval pool -> data/eval/scores/analogs.parquet
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from ms_entropy import clean_spectrum
from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

from casmi.chem import morgan_fingerprints, tanimoto
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
MODES = ("positive", "negative")
TOL_DA = 0.02  # fragment / neutral-loss match tolerance
MAX_TOL_DA = 0.024  # index build parameter; cleaned peaks are >= 0.05 Da apart, as the index requires
K_SPECTRA = 50  # library spectra kept per query spectrum
K_ANALOGS = 25  # analog structures kept per query
FEATURES = ("ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1")


def _clean(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float) -> np.ndarray:
    """Centroided, denoised, sum-normalised (n, 2) float32 peaks below the precursor region."""
    peaks = np.stack([mz, intensity], 1).astype(np.float32)
    return clean_spectrum(peaks, max_mz=precursor_mz - 1.6, noise_threshold=0.01, min_ms2_difference_in_da=0.05,
                          normalize_intensity=True)


def _clean_chunk(store_path: Path, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cleaned peaks of store rows, concatenated, with per-row peak counts."""
    store = _store(store_path)
    parts = [_clean(*store.peaks(int(i)), float(store.precursor_mz[i])) for i in rows]
    lens = np.array([len(p) for p in parts], np.int64)
    return lens, np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)


@cache
def _store(path: Path) -> SpectrumStore:
    return SpectrumStore(path)


def _pool(workers: int) -> ProcessPoolExecutor:
    # Workers only touch numpy and memory-mapped files; forkserver avoids forking polars' thread pool.
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"))


def _cleaned(store: SpectrumStore, rows: np.ndarray, workers: int) -> list[np.ndarray]:
    chunks = np.array_split(rows, max(1, len(rows) // 4096))
    out: list[np.ndarray] = []
    with _pool(workers) as ex:
        for lens, peaks in ex.map(_clean_chunk, [store.path] * len(chunks), chunks):
            out.extend(np.split(peaks, np.cumsum(lens)[:-1]))
    return out


def build_index(store: SpectrumStore, usable: np.ndarray, out: Path, workers: int = 16) -> None:
    """Hybrid-search index per polarity over the usable high-resolution spectra of `store`."""
    mode = store.meta["mode"].to_numpy()
    for m in MODES:
        rows = np.flatnonzero(usable & store.high_res & (mode == m))
        peaks = _cleaned(store, rows, workers)
        keep = np.array([len(p) > 0 for p in peaks], bool)
        rows = rows[keep]
        core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
        core.build_index([{"precursor_mz": float(store.precursor_mz[i]), "peaks": p}
                          for i, p in zip(rows, (p for p, k in zip(peaks, keep, strict=True) if k), strict=True)])
        core.write(out / m)
        np.save(out / m / "rows.npy", rows)
        print(f"analog index {m}: {len(rows)} spectra, {core.total_peaks_num} peaks", flush=True)
        del core, peaks


@cache
def _index(path: Path) -> tuple[FlashEntropySearchCore, np.ndarray]:
    """A memory-mapped index (shared through the page cache by all workers) and its store rows."""
    core = FlashEntropySearchCore()
    info = json.loads((path / "information.json").read_text())
    core.index = [np.memmap(path / f"{n}.npy", dtype=core.index_dtypes[n], mode="r") for n in core.index_names]
    core.total_spectra_num = info["total_spectra_num"]
    core.total_peaks_num = info["total_peaks_num"]
    core.mz_index_step = info["mz_index_step"]
    core.max_ms2_tolerance_in_da = info["max_ms2_tolerance_in_da"]
    return core, np.load(path / "rows.npy")


def _search_chunk(path: Path, precursors: list[float], peaks: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k (store row, hybrid similarity) per query spectrum."""
    core, rows = _index(path)
    k = min(k, len(rows))
    out_row = np.zeros((len(peaks), k), np.int64)
    out_sim = np.zeros((len(peaks), k), np.float32)
    for i, (p, pk) in enumerate(zip(precursors, peaks, strict=True)):
        if len(pk) == 0:
            out_row[i] = -1
            continue
        sim = core.search_hybrid(precursor_mz=p, peaks=pk, ms2_tolerance_in_da=TOL_DA)
        top = np.argpartition(-sim, k - 1)[:k]
        out_row[i], out_sim[i] = rows[top], sim[top]
    return out_row, out_sim


def search_analogs(queries: pl.DataFrame, qstore: SpectrumStore, lstore: SpectrumStore, index: Path,
                   workers: int = 16, k_spectra: int = K_SPECTRA, k_analogs: int = K_ANALOGS) -> pl.DataFrame:
    """(qid, mol_id, sim): per query, the `k_analogs` library structures whose best spectrum (over the
    query's spectra and the structure's library spectra) is most similar."""
    qs = (queries.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls().rename({"spectra": "qidx"})
          .join(qstore.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx"))
    hits = []
    with _pool(workers) as ex:
        for m in MODES:
            sub = qs.filter(pl.col("mode") == m)
            if sub.height == 0 or not (index / m / "rows.npy").exists():
                continue
            qidx = sub["qidx"].to_numpy()
            prec = qstore.precursor_mz[qidx].astype(float).tolist()
            peaks = [_clean(*qstore.peaks(int(i)), p) for i, p in zip(qidx, prec, strict=True)]
            chunks = [slice(a, a + 32) for a in range(0, len(qidx), 32)]
            results = ex.map(_search_chunk, [index / m] * len(chunks), [prec[c] for c in chunks],
                             [peaks[c] for c in chunks], [k_spectra] * len(chunks))
            row, sim = (np.concatenate(x) for x in zip(*results, strict=True))
            hits.append(pl.DataFrame({"qid": np.repeat(sub["qid"].to_numpy(), row.shape[1]),
                                      "row": row.ravel(), "sim": sim.ravel()}))
    hits = pl.concat(hits).filter(pl.col("row") >= 0)
    hits = hits.with_columns(mol_id=pl.Series(lstore.mol_id[hits["row"].to_numpy()]))
    return (hits.group_by("qid", "mol_id").agg(pl.col("sim").max())
            .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(k_analogs))


def _feature_chunk(qid: np.ndarray, smiles: list[str], a_qid: np.ndarray, a_fp: np.ndarray, a_sim: np.ndarray) -> np.ndarray:
    """(len(qid), len(FEATURES)) analog features; rows and analogs are grouped by qid, analogs by
    descending similarity."""
    fp = morgan_fingerprints(smiles)
    out = np.full((len(qid), len(FEATURES)), np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(qid)], strict=True):
        lo, hi = np.searchsorted(a_qid, qid[a], "left"), np.searchsorted(a_qid, qid[a], "right")
        if lo == hi:
            continue
        t, s = tanimoto(fp[a:b], a_fp[lo:hi]), a_sim[lo:hi].astype(np.float64)
        w = s**4
        out[a:b, 0] = (t * s).max(1)
        out[a:b, 1] = (t * w).sum(1) / max(w.sum(), 1e-12)
        out[a:b, 2] = t[:, 0]
        out[a:b, 3] = t[:, :5].max(1)
        out[a:b, 4] = s[0]
    return out


def analog_features(cands: pl.DataFrame | pl.LazyFrame, analogs: pl.DataFrame, mol_smiles: pl.DataFrame,
                    workers: int = 16, rows_per_task: int = 100_000) -> pl.DataFrame:
    """(qid, ik14, *FEATURES) for every (qid, ik14, smiles) row of `cands`, which must be sorted by qid."""
    a = analogs.join(mol_smiles, on="mol_id").sort(["qid", "sim"], descending=[False, True])
    a_qid, a_sim = a["qid"].to_numpy(), a["sim"].to_numpy()
    a_fp = morgan_fingerprints(a["smiles"].to_list())
    lf = cands.lazy().select("qid", "ik14", "smiles")
    qid = lf.select("qid").collect()["qid"]
    assert qid.is_sorted()
    # Tasks are runs of whole queries of about `rows_per_task` rows.
    starts = np.flatnonzero(np.r_[True, qid.to_numpy()[1:] != qid.to_numpy()[:-1]])
    cuts = np.unique(starts[np.searchsorted(starts, np.arange(0, len(qid), rows_per_task))])
    spans = list(zip(cuts, np.r_[cuts[1:], len(qid)], strict=True))
    out: list[pl.DataFrame] = []
    with _pool(workers) as ex:
        pending: deque = deque()
        for lo, hi in spans:
            part = lf.slice(int(lo), int(hi - lo)).collect()
            q = part["qid"].to_numpy()
            sel = slice(np.searchsorted(a_qid, q[0], "left"), np.searchsorted(a_qid, q[-1], "right"))
            pending.append((part.select("qid", "ik14"),
                            ex.submit(_feature_chunk, q, part["smiles"].to_list(), a_qid[sel], a_fp[sel], a_sim[sel])))
            while len(pending) > 2 * workers:  # bound what is held in memory
                keys, f = pending.popleft()
                out.append(keys.with_columns(pl.DataFrame(f.result(), schema=list(FEATURES)).fill_nan(None)))
        for keys, f in pending:
            out.append(keys.with_columns(pl.DataFrame(f.result(), schema=list(FEATURES)).fill_nan(None)))
    return pl.concat(out)


def main() -> None:
    """Analog features for the eval pool, with the eval's withheld spectra and molecules removed."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--index", type=Path, default=ROOT / "data/eval/analog_index")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval/analogs.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/scores/analogs.parquet")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    corpus = SpectrumStore()
    if not all((args.index / m / "rows.npy").exists() for m in MODES):
        usable = np.ones(len(corpus), bool)
        usable[np.load(ROOT / "data/splits/train_excluded_spectra.npy")] = False
        usable &= ~np.isin(corpus.mol_id, np.load(ROOT / "data/splits/train_excluded_mols.npy"))
        build_index(corpus, usable, args.index, args.workers)
    queries = pl.read_parquet(args.queries).with_row_index("qid").select("qid", "spectra")
    analogs = search_analogs(queries, corpus, corpus, args.index, args.workers)
    args.analogs.parent.mkdir(parents=True, exist_ok=True)
    analogs.write_parquet(args.analogs)
    print(f"analogs: {analogs.height} for {analogs['qid'].n_unique()} queries", flush=True)

    mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    feats = analog_features(pl.scan_parquet(args.pool), analogs, mol_smiles, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    print(f"analog features: {feats.height} candidate rows", flush=True)


if __name__ == "__main__":
    main()
