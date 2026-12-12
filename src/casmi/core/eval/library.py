"""Library-match features: entropy similarity between query spectra and the reference spectra of each
candidate structure that has spectra in the (non-withheld) training library.

Per (qid, ik14): `lib_sim_max` (best pair), `lib_sim_mean` (mean over query spectra of the best
same-polarity match), `lib_frag_max` (as max, precursor region removed), `lib_n` (reference spectra).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.data.library import reference_store
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity

ROOT = Path(__file__).resolve().parents[4]


@njit(parallel=True, cache=True)
def _pair_sims(qa, qb, mz_q, in_q, off_q, prec_q, mz_l, in_l, off_l, prec_l):
    n = len(qa)
    full = np.zeros(n)
    frag = np.zeros(n)
    for t in prange(n):
        a, b = qa[t], qb[t]
        ma, ia = mz_q[off_q[a] : off_q[a + 1]], in_q[off_q[a] : off_q[a + 1]]
        mb, ib = mz_l[off_l[b] : off_l[b + 1]], in_l[off_l[b] : off_l[b + 1]]
        full[t] = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
        frag[t] = entropy_similarity(ma[ma < prec_q[a] - 1.6], ia[ma < prec_q[a] - 1.6],
                                     mb[mb < prec_l[b] - 1.6], ib[mb < prec_l[b] - 1.6], 0.01, 10.0, 1e9)
    return full, frag


def library_features(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, lstore: SpectrumStore,
                     usable: np.ndarray, withheld: pl.DataFrame | None = None) -> pl.DataFrame:
    """`cands` needs qid, ik14, lib_mol_id; `queries` needs qid, spectra (indices into `qstore`);
    `usable` masks `lstore` spectra, and `withheld` (qid, spectrum) further masks them per query."""
    lmeta = lstore.meta.with_row_index("lidx").select("lidx", "mol_id", "high_res", "mode")
    lib = lmeta.filter(pl.Series(usable) & pl.col("high_res")).select("lidx", pl.col("mol_id").alias("lib_mol_id"), "mode")
    qmeta = qstore.meta.with_row_index("qidx").select("qidx", "mode")
    qs = queries.select("qid", "spectra").explode("spectra").rename({"spectra": "qidx"}).join(qmeta, on="qidx")
    pairs = (
        cands.filter(pl.col("lib_mol_id").is_not_null()).select("qid", "ik14", "lib_mol_id")
        .join(qs, on="qid")
        .join(lib, on=["lib_mol_id", "mode"])
    )
    if withheld is not None:
        pairs = pairs.join(withheld.select(pl.col("qid").cast(pairs.schema["qid"]),
                                           pl.col("spectrum").cast(pairs.schema["lidx"]).alias("lidx")),
                           on=["qid", "lidx"], how="anti")
    if pairs.height == 0:
        return cands.select("qid", "ik14").with_columns(
            lib_sim_max=pl.lit(None, pl.Float64), lib_sim_mean=pl.lit(None, pl.Float64),
            lib_frag_max=pl.lit(None, pl.Float64), lib_n=pl.lit(0, pl.UInt32),
        )
    full, frag = _pair_sims(
        pairs["qidx"].to_numpy().astype(np.int64), pairs["lidx"].to_numpy().astype(np.int64),
        np.asarray(qstore.mz), np.asarray(qstore.intensity), qstore.peak_off, qstore.precursor_mz,
        np.asarray(lstore.mz), np.asarray(lstore.intensity), lstore.peak_off, lstore.precursor_mz,
    )
    pairs = pairs.with_columns(pl.Series("sim", full), pl.Series("frag", frag))
    per_q = pairs.group_by("qid", "ik14", "qidx").agg(pl.col("sim").max(), pl.col("frag").max())
    feats = per_q.group_by("qid", "ik14").agg(
        pl.col("sim").max().alias("lib_sim_max"),
        pl.col("sim").mean().alias("lib_sim_mean"),
        pl.col("frag").max().alias("lib_frag_max"),
    )
    n = pairs.select("qid", "ik14", "lidx").unique().group_by("qid", "ik14").len("lib_n")
    return cands.select("qid", "ik14").join(feats, on=["qid", "ik14"], how="left").join(n, on=["qid", "ik14"], how="left").with_columns(
        pl.col("lib_n").fill_null(0)
    )


MIRROR_SIM = 0.95


def c1_mirrors(store: SpectrumStore, queries: pl.DataFrame, candidates: np.ndarray) -> np.ndarray:
    """Spectrum indices among `candidates` (a mask) that mirror a C1 query spectrum: same structure and
    mode, entropy similarity >= MIRROR_SIM. These are the query's own measurement deposited in another
    public library; a test query, measured by Enveda, never has its measurement in the library."""
    meta = store.meta.with_row_index("idx").select("idx", "mol_id", "mode")
    q = (queries.filter(pl.col("cls") == "C1").select("mol_id", "spectra").explode("spectra", empty_as_null=False)
         .drop_nulls().rename({"spectra": "qidx"}).join(meta.rename({"idx": "qidx"}).drop("mol_id"), on="qidx"))
    pairs = q.join(meta.filter(pl.Series(candidates)).rename({"idx": "lidx"}), on=["mol_id", "mode"])
    if not pairs.height:
        return np.zeros(0, np.int64)
    full, _ = _pair_sims(
        pairs["qidx"].to_numpy().astype(np.int64), pairs["lidx"].to_numpy().astype(np.int64),
        np.asarray(store.mz), np.asarray(store.intensity), store.peak_off, store.precursor_mz,
        np.asarray(store.mz), np.asarray(store.intensity), store.peak_off, store.precursor_mz,
    )
    return np.unique(pairs["lidx"].to_numpy()[full >= MIRROR_SIM]).astype(np.int64)


def eval_library(store: SpectrumStore, queries: pl.DataFrame, withheld_spectra: np.ndarray,
                 withheld_mols: np.ndarray | None) -> np.ndarray:
    """Mask of library spectra usable by eval-side features.

    Removed: the withheld query spectra; mirrors of C1 query spectra (`c1_mirrors`; the splits also
    withhold them, this keeps older splits honest); and, if given, every spectrum of `withheld_mols`.
    """
    usable = np.ones(len(store), bool)
    usable[withheld_spectra] = False
    if withheld_mols is not None:
        usable &= ~np.isin(store.mol_id, withheld_mols)
    mirrors = c1_mirrors(store, queries, usable)
    usable[mirrors] = False
    print(f"eval library: {len(mirrors)} mirror spectra of C1 query spectra removed", flush=True)
    return usable


def main() -> None:
    """Library features for the eval pool, with the eval's withheld spectra and molecules removed."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/scores/library.parquet")
    args = ap.parse_args()
    cands = pl.scan_parquet(args.pool).filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id").collect()
    queries = read_queries(args.queries)
    # Query spectra index the corpus, the reference library's first rows; withholding by mol id also withholds a
    # held-out structure's added spectra, and mirrors are found among them too.
    reference = reference_store()
    usable = eval_library(reference, queries, np.load(ROOT / "data/splits/train_excluded_spectra.npy"),
                          np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    feats = library_features(cands, queries.select("qid", "spectra"), reference, reference, usable)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    print(f"library features: {feats.height} candidate rows, {feats['lib_sim_max'].is_not_null().sum()} with a match")


if __name__ == "__main__":
    main()
