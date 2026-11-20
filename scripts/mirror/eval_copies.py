"""Where copies of the eval queries' own records sit, and what the served exclusion does with them.

    PYTHONPATH=src python scripts/mirror/eval_copies.py OUT_DIR

Reads `data/splits` (the W1 eval: queries, train_excluded_{spectra,mols}), the library store and its copy map
(`casmi.data.mirrors`). Writes:
  library_pairs.parquet  per (lib, partner lib): rows with a copy there, over the lib's rows (whole store)
  query_copies.parquet   per (qid, own spectrum, copy row): the copy's mol, lib, and whether the served masks keep it
                         (library features: `eval_library` with withheld mols; analogs: without, own mol for C2/C3)
  c1_same_mol.parquet    per (C1 qid, own spectrum, same-mol same-mode library row outside the own list): entropy
                         similarity, equal-count copy flag, processed-copy statistics, removed by c1_mirrors or not
  summary.json
Own spectra are each query's full list before `subsample_spectra` (the splits withheld those), rebuilt from the split
rules; the subsampled list must be inside it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi import usage
from casmi.chem import TEST_ADDUCTS
from casmi.data.library import reference_store
from casmi.data.mirrors import Mirrors
from casmi.eval.library import _pair_sims, c1_mirrors, eval_library
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data/splits"


def full_lists(q: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """(qid, spectrum): every spectrum the split drew the query from (np: its enveda-np-examples spectra; e180: its
    enveda-180 spectra; pub: its query library's high-resolution spectra), test adducts only."""
    m = meta.with_row_index("spectrum").filter(pl.col("adduct").is_in(TEST_ADDUCTS))
    sub = q.select("qid", "mol_id", "pool", "spectra").explode("spectra").rename({"spectra": "spectrum"})
    qlib = sub.join(meta.with_row_index("spectrum").select("spectrum", "lib"), on="spectrum").group_by("qid").agg(
        pl.col("lib").unique())
    if (qlib["lib"].list.len() != 1).any():
        raise ValueError("a query draws from more than one library")
    qlib = qlib.with_columns(pl.col("lib").list.first())
    full = (q.select("qid", "mol_id", "pool").join(qlib, on="qid")
            .join(m.select("spectrum", "mol_id", "lib", "high_res"), on=["mol_id", "lib"])
            .filter((pl.col("pool") != "pub") | pl.col("high_res")).select("qid", "spectrum"))
    missing = sub.select("qid", "spectrum").join(full, on=["qid", "spectrum"], how="anti")
    if missing.height:
        raise ValueError(f"{missing.height} subsampled spectra outside the rebuilt full lists")
    return full


@njit(parallel=True, cache=True)
def _overlap(qa, qb, mz, it, off, tol):
    """Per pair: peaks of the smaller spectrum within `tol` of a peak of the larger (share), the largest such distance,
    and the cosine of the matched intensities (each normalised over its whole spectrum)."""
    n = len(qa)
    share = np.zeros(n)
    worst = np.zeros(n)
    cos = np.zeros(n)
    for t in prange(n):
        a, b = qa[t], qb[t]
        if off[a + 1] - off[a] > off[b + 1] - off[b]:
            a, b = b, a
        ma, ia = mz[off[a]:off[a + 1]], it[off[a]:off[a + 1]].astype(np.float64)
        mb, ib = mz[off[b]:off[b + 1]], it[off[b]:off[b + 1]].astype(np.float64)
        na, nb = np.sqrt((ia * ia).sum()), np.sqrt((ib * ib).sum())
        j = 0
        hit = 0
        w = 0.0
        dot = 0.0
        for i in range(len(ma)):
            while j < len(mb) and mb[j] < ma[i] - tol:
                j += 1
            best = -1
            bd = tol + 1.0
            k = j
            while k < len(mb) and mb[k] <= ma[i] + tol:
                d = abs(mb[k] - ma[i])
                if d < bd:
                    bd = d
                    best = k
                k += 1
            if best >= 0:
                hit += 1
                w = max(w, bd)
                dot += ia[i] * ib[best]
        share[t] = hit / len(ma)
        worst[t] = w
        cos[t] = dot / max(na * nb, 1e-300)
    return share, worst, cos


def main() -> None:
    out = Path(sys.argv[1])
    with usage.Scope() as scope:
        store = reference_store()
        meta = store.meta
        mirrors = Mirrors.open()
        group = mirrors.group
        q = read_queries(SPLITS / "queries.parquet")
        withheld = np.load(SPLITS / "train_excluded_spectra.npy")
        mols = np.load(SPLITS / "train_excluded_mols.npy")
        lib_mask = eval_library(store, q, withheld, mols)  # library_k's mask
        ana_mask = eval_library(store, q, withheld, None)  # analogs_k's mask (own mol excluded per C2/C3 query)
        n = len(store)

        # 1. copy rates per library pair, whole store
        a, b = mirrors.copy_pairs()
        lib = meta["lib"].to_numpy()
        er, eo = np.concatenate([a, b]), np.concatenate([b, a])
        edges = pl.DataFrame({"row": er, "other": eo, "lib": lib[er], "partner": lib[eo]})
        size = meta.group_by("lib").len("rows")
        lp = (edges.select("row", "lib", "partner").unique().group_by("lib", "partner").len("with_copy")
              .join(size, on="lib").with_columns(share=pl.col("with_copy") / pl.col("rows")))
        any_ = (edges.select("row", "lib").unique().group_by("lib").len("any").join(size, on="lib")
                .with_columns(share=pl.col("any") / pl.col("rows")))
        cross = (edges.filter(pl.col("lib") != pl.col("partner")).select("row", "lib").unique().group_by("lib")
                 .len("cross").join(size, on="lib").with_columns(share=pl.col("cross") / pl.col("rows")))
        lp.write_parquet(out / "library_pairs.parquet")

        # 2. copies of every query's own spectra
        full = full_lists(q, meta)
        own = full.with_columns(grp=pl.Series(group[full["spectrum"].to_numpy()]))
        rows = pl.DataFrame({"copy": np.arange(n), "grp": group}).filter(
            pl.col("grp").is_in(own["grp"].unique().implode()))
        qc = (own.join(rows, on="grp").filter(pl.col("copy") != pl.col("spectrum"))
              .join(full.rename({"spectrum": "copy"}), on=["qid", "copy"], how="anti")  # another own spectrum
              .join(q.select("qid", "pool", "cls", "mol_id"), on="qid"))
        c, o = qc["copy"].to_numpy(), qc["spectrum"].to_numpy()
        qc = (qc.with_columns(copy_mol=pl.Series(store.mol_id[c].astype(np.int64)), copy_lib=pl.Series(lib[c]),
                              own_lib=pl.Series(lib[o]), lib_kept=pl.Series(lib_mask[c]), ana_kept=pl.Series(ana_mask[c]))
              .with_columns(same_mol=pl.col("copy_mol") == pl.col("mol_id"))
              .with_columns(ana_kept=pl.col("ana_kept") & ((pl.col("cls") == "C1") | ~pl.col("same_mol"))))
        qc.write_parquet(out / "query_copies.parquet")
        sub = q.select("qid", "spectra").explode("spectra").rename({"spectra": "spectrum"})
        qc_sub = qc.join(sub, on=["qid", "spectrum"])  # copies of the spectra the eval actually reads

        # 3. C1: every same-mol, same-mode library row outside the own list, against each own spectrum
        c1 = q.filter(pl.col("cls") == "C1")
        cand = np.ones(n, bool)
        c1_own = full.join(c1.select("qid"), on="qid")["spectrum"].to_numpy()
        cand[c1_own] = False
        removed_split = np.zeros(n, bool)
        removed_split[withheld] = True
        removed_split[c1_own] = False  # the split's mirrors (full lists)
        removed_eval = ~lib_mask & cand & ~np.isin(store.mol_id, mols)  # what eval_library dropped beyond own rows
        mm = meta.with_row_index("row").select("row", "mol_id", "mode", "lib")
        pairs = (full.join(c1.select("qid", "pool", "mol_id"), on="qid")
                 .join(mm.rename({"row": "spectrum"}).select("spectrum", "mode", own_lib="lib"), on="spectrum")
                 .join(mm, on=["mol_id", "mode"])
                 .join(full.rename({"spectrum": "row"}), on=["qid", "row"], how="anti"))
        qa, qb = pairs["spectrum"].to_numpy().astype(np.int64), pairs["row"].to_numpy().astype(np.int64)
        ent, _ = _pair_sims(qa, qb, store.mz, store.intensity, store.peak_off, store.precursor_mz,
                            store.mz, store.intensity, store.peak_off, store.precursor_mz)
        share, worst, mcos = _overlap(qa, qb, store.mz, store.intensity, store.peak_off, 2e-4)
        share3, worst3, mcos3 = _overlap(qa, qb, store.mz, store.intensity, store.peak_off, 1e-3)
        pairs = pairs.with_columns(
            ent=pl.Series(ent), share2e4=pl.Series(share), worst=pl.Series(worst), mcos=pl.Series(mcos),
            share1e3=pl.Series(share3), worst1e3=pl.Series(worst3), mcos1e3=pl.Series(mcos3),
            n_own=pl.Series(np.diff(store.peak_off)[qa]), n_row=pl.Series(np.diff(store.peak_off)[qb]),
            copy=pl.Series(group[qa] == group[qb]), removed_split=pl.Series(removed_split[qb]),
            removed_eval=pl.Series(removed_eval[qb]), kept=pl.Series(lib_mask[qb]))
        pairs.write_parquet(out / "c1_same_mol.parquet")

        summary = {
            "store_rows": n, "rows_with_copy": int(np.isin(np.arange(n), np.concatenate([a, b])).sum()),
            "copy_pairs": len(a),
            "by_lib": any_.join(cross, on=["lib", "rows"], how="left", suffix="_cross").sort("rows", descending=True).to_dicts(),
            "mirrors_c1_full_lists": int((removed_split & cand).sum()), "mirrors_eval_extra": int((removed_eval & ~removed_split).sum()),
        }
        for name, t in (("full", qc), ("subsampled", qc_sub)):
            per_q = (q.select("qid", "pool", "cls").join(
                t.group_by("qid").agg(
                    any_copy=pl.len() > 0,
                    same_mol_lib_kept=(pl.col("same_mol") & pl.col("lib_kept")).any(),
                    same_mol_ana_kept=(pl.col("same_mol") & pl.col("ana_kept")).any(),
                    other_mol=(~pl.col("same_mol")).any(),
                    other_mol_ana_kept=(~pl.col("same_mol") & pl.col("ana_kept")).any(),
                    other_mol_lib_kept=(~pl.col("same_mol") & pl.col("lib_kept")).any()),
                on="qid", how="left").fill_null(False))
            summary[f"queries_{name}"] = per_q.group_by("pool", "cls").agg(
                pl.len(), *[pl.col(c).sum() for c in per_q.columns if c not in ("qid", "pool", "cls")]).sort("pool", "cls").to_dicts()
    summary["usage"] = scope.report()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
