"""Duplicate acquisitions across structure labels.

The splits withhold a C1 query's mirrors (`casmi.eval.library.c1_mirrors`): spectra of the same structure that
match a query spectrum at entropy similarity >= `MIRROR_SIM`. A measurement can also be deposited under another
structure (a salt or charge form, a tautomer drawn differently, a mislabelled isomer, a stereo variant), and those
copies are joined by structure only, so they stay in training and the library. This audit finds, for every eval
query spectrum, the training-usable spectra of other structures with the same polarity and precursor (within
`PREC_TOL` Da) whose peaks match at >= `MIRROR_SIM`, and relates their structures to the query's truth:
same metric key (a pure leak), same formula (an isomer label: a leak if it is the same compound, misleading
evidence if not), or unrelated.

    uv run python -m casmi.studies.dup_audit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.eval.library import MIRROR_SIM, _pair_sims
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
PREC_TOL = 0.01


def candidate_pairs(store: SpectrumStore, queries: pl.DataFrame, usable: np.ndarray) -> pl.DataFrame:
    """(qid, qidx, lidx): query spectra against usable spectra of other structures, same mode, |dprec| <= PREC_TOL."""
    meta = store.meta.with_row_index("idx").select("idx", "mol_id", "mode", "precursor_mz")
    q = (queries.select("qid", "mol_id", "spectra").explode("spectra").drop_nulls().rename({"spectra": "qidx"})
         .join(meta.rename({"idx": "qidx", "mol_id": "q_mol"}).select("qidx", "mode", "precursor_mz"), on="qidx"))
    lib = meta.filter(pl.Series(usable)).rename({"idx": "lidx", "mol_id": "l_mol", "precursor_mz": "l_prec"})
    lib = lib.with_columns(bin=(pl.col("l_prec") / PREC_TOL).floor().cast(pl.Int64))
    q = q.with_columns(bin=(pl.col("precursor_mz") / PREC_TOL).floor().cast(pl.Int64))
    q = pl.concat([q.with_columns(pl.col("bin") + d) for d in (-1, 0, 1)])
    return (q.join(lib, on=["mode", "bin"])
            .filter(((pl.col("l_prec") - pl.col("precursor_mz")).abs() <= PREC_TOL) & (pl.col("l_mol") != pl.col("mol_id")))
            .select("qid", "mol_id", "qidx", "lidx", "l_mol"))


def tanimoto(a: str, b: str, gen) -> float:
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return float("nan")
    return DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma), gen.GetFingerprint(mb))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/v12/dup_audit.parquet")
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    queries = read_queries(args.splits / "queries.parquet")
    store = SpectrumStore()
    usable = np.ones(len(store), bool)
    usable[np.load(args.splits / "train_excluded_spectra.npy")] = False
    usable &= ~np.isin(store.mol_id, np.load(args.splits / "train_excluded_mols.npy"))
    usable &= np.asarray(store.meta["high_res"])

    pairs = candidate_pairs(store, queries, usable)
    print(f"{pairs.height} same-precursor pairs with other structures", flush=True)
    full, _ = _pair_sims(
        pairs["qidx"].to_numpy().astype(np.int64), pairs["lidx"].to_numpy().astype(np.int64),
        np.asarray(store.mz), np.asarray(store.intensity), store.peak_off, store.precursor_mz,
        np.asarray(store.mz), np.asarray(store.intensity), store.peak_off, store.precursor_mz,
    )
    dups = pairs.with_columns(pl.Series("sim", full)).filter(pl.col("sim") >= MIRROR_SIM)

    structs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    lib_of = store.meta.with_row_index("lidx").select("lidx", pl.col("lib").alias("l_lib"))
    dups = (dups.join(structs.rename({"mol_id": "l_mol", "key": "l_key", "smiles": "l_smiles", "formula": "l_formula"}),
                      on="l_mol")
            .join(queries.select("qid", "pool", "cls", "key", "smiles", "formula"), on="qid")
            .join(lib_of, on="lidx"))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pairs_u = dups.select("smiles", "l_smiles").unique()
    pairs_u = pairs_u.with_columns(pl.Series("tani", [tanimoto(a, b, gen) for a, b in pairs_u.iter_rows()]))
    dups = dups.join(pairs_u, on=["smiles", "l_smiles"]).with_columns(
        relation=pl.when(pl.col("l_key") == pl.col("key")).then(pl.lit("same key"))
        .when(pl.col("l_formula") == pl.col("formula")).then(pl.lit("same formula"))
        .otherwise(pl.lit("other formula")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dups.write_parquet(args.out)

    per_q = dups.group_by("qid", "pool", "cls", "relation").agg(pl.col("tani").max(), pl.len().alias("n_spectra"))
    n_q = queries.group_by("pool", "cls").len("queries")
    summary = (per_q.group_by("pool", "cls", "relation").agg(pl.len().alias("queries_hit"), pl.col("tani").median().alias("tani_med"))
               .join(n_q, on=["pool", "cls"]).sort("pool", "cls", "relation"))
    with pl.Config(tbl_rows=100, tbl_width_chars=200):
        print(summary)
        print(dups.group_by("relation", "l_lib").len().sort("relation", "len", descending=[False, True]))
        print(dups.filter(pl.col("relation") != "other formula").select("qid", "pool", "cls", "relation", "tani", "sim", "l_lib",
                                                                      "smiles", "l_smiles").unique("qid").head(40))


if __name__ == "__main__":
    main()
