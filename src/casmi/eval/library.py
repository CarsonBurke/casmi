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

from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity

ROOT = Path(__file__).resolve().parents[3]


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
                     withheld_spectra: np.ndarray, withheld_mols: np.ndarray) -> pl.DataFrame:
    """`cands` needs qid, ik14, lib_mol_id; `queries` needs qid, spectra (indices into `qstore`)."""
    lmeta = lstore.meta.with_row_index("lidx").select("lidx", "mol_id", "high_res", "mode")
    ok = np.ones(len(lstore), bool)
    ok[withheld_spectra] = False
    ok &= ~np.isin(lstore.mol_id, withheld_mols)
    lib = lmeta.filter(pl.Series(ok) & pl.col("high_res")).select("lidx", pl.col("mol_id").alias("lib_mol_id"), "mode")
    qmeta = qstore.meta.with_row_index("qidx").select("qidx", "mode")
    qs = queries.select("qid", "spectra").explode("spectra").rename({"spectra": "qidx"}).join(qmeta, on="qidx")
    pairs = (
        cands.filter(pl.col("lib_mol_id").is_not_null()).select("qid", "ik14", "lib_mol_id")
        .join(qs, on="qid")
        .join(lib, on=["lib_mol_id", "mode"])
    )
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


def main() -> None:
    """Library features for the eval pool, with the eval's withheld spectra and molecules removed."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/scores/library.parquet")
    args = ap.parse_args()
    cands = pl.scan_parquet(args.pool).filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id").collect()
    queries = pl.read_parquet(args.queries).with_row_index("qid").select("qid", "spectra")
    corpus = SpectrumStore()
    feats = library_features(cands, queries, corpus, corpus,
                             np.load(ROOT / "data/splits/train_excluded_spectra.npy"),
                             np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    print(f"library features: {feats.height} candidate rows, {feats['lib_sim_max'].is_not_null().sum()} with a match")


if __name__ == "__main__":
    main()
