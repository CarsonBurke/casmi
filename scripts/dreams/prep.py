"""CPU inputs of the DreaMS evidence features, with the analog features' exact library and holdouts.

Library: the spectra of the eval analog index (`data/eval_v2/analog_index/{positive,negative}/rows.npy`, the index
`casmi.analogs` built from `casmi.eval.library.eval_library(corpus, queries, train_excluded_spectra, None)`: the
withheld C1 query spectra and their mirrors removed, high-res only, empty-after-cleaning spectra dropped). We
recompute that mask and check the index rows against it. Per query, `exclude_mol` (the query's own structure for
C2/C3, as `casmi.analogs.main`) is removed later on the GPU. Structures are metric-key molecules (`mol_id`), so the
exclusion covers every metric-equivalent identity of the truth.

Outputs (data/tmp/dreams_20261108/feat/): lib.parquet (row, emb, mol_id, positive), queries.parquet (qid, cls,
exclude_mol, spectra rows/emb/modes), cands.parquet (qid, ik14, self_mol) + cand_fp.npy, lib_mols.npy + lib_fp.npy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from casmi.chem import morgan_cache, pack_morgan  # noqa: E402
from casmi.eval.library import eval_library  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

OUT = ROOT / "data/tmp/dreams_20261108/feat"
EMB_ROWS = ROOT / "data/tmp/dreams_20261108/emb/rows.npy"
INDEX = ROOT / "data/eval_v2/analog_index"
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    store = SpectrumStore()
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    usable = eval_library(store, queries, np.load(ROOT / "data/splits/train_excluded_spectra.npy"), None)
    mode = store.meta["mode"].to_numpy()
    emb_rows = np.load(EMB_ROWS)
    lib = []
    for m in ("positive", "negative"):
        rows = np.load(INDEX / m / "rows.npy")
        mols = np.load(INDEX / m / "mols.npy")
        expect = np.flatnonzero(usable & store.high_res & (mode == m))
        assert np.isin(rows, expect).all(), f"{m}: analog index rows outside the recomputed eval library"
        assert (store.mol_id[rows] == mols).all()
        print(f"{m}: index {len(rows)} spectra of {len(expect)} usable high-res (rest empty after cleaning)", flush=True)
        lib.append(pl.DataFrame({"row": rows.astype(np.int64), "mol_id": mols.astype(np.int64),
                                 "positive": np.full(len(rows), m == "positive")}))
    lib = pl.concat(lib).sort("row")
    emb = np.searchsorted(emb_rows, lib["row"].to_numpy())
    assert (emb_rows[emb] == lib["row"].to_numpy()).all()
    lib = lib.with_columns(emb=pl.Series(emb.astype(np.int64)))
    lib.write_parquet(OUT / "lib.parquet")

    q = queries.select("qid", "cls", "mol_id", "spectra").with_columns(
        exclude_mol=pl.when(pl.col("cls") != "C1").then(pl.col("mol_id").cast(pl.Int64)).otherwise(-1))
    qs = q.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls("spectra")
    srows = qs["spectra"].to_numpy()
    # C1 query spectra are withheld globally; a C2/C3 query's own spectra stay in the library for the other queries
    # and leave only through that query's exclude_mol (casmi.analogs' leave-one-out).
    own = qs.join(q.select("qid", "exclude_mol"), on="qid")
    inlib = usable[srows]
    assert (store.mol_id[srows[inlib]] == own["exclude_mol"].to_numpy()[inlib]).all(), "an unexcluded query spectrum"
    print(f"query spectra in the library (removed per query via exclude_mol): {inlib.sum()} of {len(srows)}", flush=True)
    qe = np.searchsorted(emb_rows, srows)
    assert (emb_rows[qe] == srows).all()
    qs = qs.with_columns(emb=pl.Series(qe.astype(np.int64)), positive=pl.Series(mode[srows] == "positive"))
    qs.join(q.select("qid", "cls", "mol_id", "exclude_mol"), on="qid").write_parquet(OUT / "query_spectra.parquet")

    t = pl.read_parquet(SHORT, columns=["qid", "ik14", "smiles", "is_true"]).sort("qid", "ik14")
    libmol = pl.read_parquet(OUT / "a3_libmol.parquet")
    t = t.join(libmol, on=["qid", "ik14"], how="left")
    # The truth row of an in-library query structure must name the query's molecule.
    chk = t.filter(pl.col("is_true") & pl.col("lib_mol_id").is_not_null()).join(q.select("qid", "mol_id"), on="qid")
    bad = chk.filter(pl.col("lib_mol_id").cast(pl.Int64) != pl.col("mol_id").cast(pl.Int64))
    print(f"truth rows with lib_mol_id: {chk.height}, mismatching the query molecule: {bad.height}", flush=True)
    assert bad.height == 0
    fps = morgan_cache()
    cand_rows = fps.rows(t["smiles"], 16)
    idx, _, off = fps.arrays()
    np.save(OUT / "cand_fp.npy", pack_morgan(idx, off, cand_rows))
    t.select("qid", "ik14", pl.col("lib_mol_id").cast(pl.Int64).fill_null(-1).alias("self_mol"), "is_true").write_parquet(
        OUT / "cands.parquet")

    mols = np.unique(lib["mol_id"].to_numpy())
    smi = (pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
           .with_columns(pl.col("mol_id").cast(pl.Int64)).join(pl.DataFrame({"mol_id": mols}), on="mol_id", how="right"))
    assert smi["smiles"].null_count() == 0 and (smi["mol_id"].to_numpy() == mols).all()
    lrows = fps.rows(smi["smiles"], 16)
    idx, _, off = fps.arrays()
    np.save(OUT / "lib_mols.npy", mols)
    np.save(OUT / "lib_fp.npy", pack_morgan(idx, off, lrows))
    print(f"library: {lib.height} spectra, {len(mols)} structures; candidates {t.height}", flush=True)


if __name__ == "__main__":
    main()
