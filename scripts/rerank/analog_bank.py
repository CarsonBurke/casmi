"""Materialise the shared donor/acquisition evidence for a judge query table."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import polars as pl

from casmi import usage
from casmi.analog_evidence import PEAK_FIELDS, mirror_exclusions, peak_evidence, shift_usable
from casmi.analogs import _clean, _published, search_analogs
from casmi.data.library import reference_store, reference_structures
from casmi.data.mirrors import Mirrors
from casmi.molgraph import GraphStore, graph_cache
from casmi.receipt import file_digest

ROOT = Path(__file__).resolve().parents[2] / "data"
EVAL = ROOT / "eval_lists/v1/queries.parquet"
KG = ROOT / "aligned/c2tables/v1/kgroups5k/bags.parquet"
INDEX = ROOT / "eval/analog_index"
PROCESSED = ROOT / "tmp/mirror_20261120/c1_rows.parquet"


def processed_exclusions() -> pl.DataFrame:
    return (pl.read_parquet(PROCESSED, columns=["qid", "row", "kind"])
            .filter(pl.col("kind") == "processed")
            .select("qid", lib_row=pl.col("row").cast(pl.Int64)).unique())


def build(source: str, out: Path, workers: int, k: int, peaks: int) -> dict:
    start = monotonic()
    queries_path = EVAL if source == "eval" else KG
    manifest, index = _published(INDEX)
    library = reference_store()
    if manifest["definition"]["inputs"]["meta.parquet"] != file_digest(library.path / "meta.parquet"):
        raise ValueError("the analog index names a different library row set")
    queries = pl.read_parquet(queries_path)
    if source == "kgroups":
        queries = queries.rename({"bag": "qid"}).with_columns(exclude_mol=pl.col("mol_id"))
    else:
        queries = queries.with_columns(
            exclude_mol=pl.when(pl.col("cls") != "C1").then(pl.col("mol_id")).otherwise(-1))
    mirrors = Mirrors.open()
    q = mirror_exclusions(queries.select("qid", "spectra", "exclude_mol"), mirrors.group)
    processed = processed_exclusions()
    excluded = None
    if source == "kgroups":
        held = pl.read_parquet(EVAL, columns=["spectra"])["spectra"].explode().drop_nulls().to_numpy()
        held = np.r_[held, processed["lib_row"].to_numpy()]
        excluded = np.flatnonzero(mirrors.copies(held))
    hits = search_analogs(q, library, index, workers=workers, k_analogs=k, rows=True, query_rows=True,
                          exclude_index_rows=excluded)
    if source == "eval":
        hits = hits.join(processed, on=["qid", "lib_row"], how="anti", maintain_order="left")
    if hits.is_empty():
        raise RuntimeError("the index returned no donor spectra")
    print(f"{hits.height} hits, retrieval wall {monotonic() - start:.2f} s", flush=True)

    donors = (reference_structures(["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
              .join(hits.select("mol_id").unique(), on="mol_id", how="semi"))
    cache = graph_cache()
    graph_rows = cache.rows(donors["smiles"], workers=workers)
    graph_atoms = GraphStore.cached(cache).atoms(graph_rows)
    graphs = donors.select("mol_id").with_columns(graph_row=pl.Series(graph_rows), n_atoms=pl.Series(graph_atoms))
    hits = hits.join(graphs, on="mol_id", validate="m:1", maintain_order="left").filter(pl.col("n_atoms") > 0)

    @lru_cache(maxsize=4096)
    def cleaned(i: int) -> np.ndarray:
        return _clean(*library.peaks(i), float(library.precursor_mz[i]))

    def adduct(i: int) -> str:
        idx = library.adduct_id[i]
        return library.adducts.names[idx] if idx >= 0 else ""

    precursor = library.precursor_mz
    # Allocate one bounded arena. Only the used prefix is written.
    values = np.empty((len(hits) * peaks, len(PEAK_FIELDS)), np.float32)
    off = np.zeros(len(hits) + 1, dtype=np.int64)
    shifts = np.empty(len(hits), dtype=np.float32)
    can_shift = np.empty(len(hits), dtype=bool)
    shifted_hits = 0
    for j, (qr, dr) in enumerate(hits.select("query_row", "lib_row").iter_rows()):
        delta = float(precursor[qr]) - float(precursor[dr])
        shifted = shift_usable(adduct(qr), adduct(dr), delta)
        e = peak_evidence(cleaned(qr), cleaned(dr), float(precursor[qr]), delta, shifted, peaks)
        off[j + 1] = off[j] + len(e)
        values[off[j]:off[j + 1]] = e
        shifts[j], can_shift[j] = delta, shifted
        shifted_hits += bool(np.any(e[:, 5]))
    hits = hits.with_columns(delta_mz=pl.Series(shifts), shift_usable=pl.Series(can_shift))
    out.mkdir(parents=True, exist_ok=False)
    hits.write_parquet(out / "donors.parquet")
    np.save(out / "peaks.npy", values[:off[-1]])
    np.save(out / "peak_off.npy", off)
    return {
        "schema": 1, "source": source, "query_input": file_digest(queries_path),
        "processed_exclusions": file_digest(PROCESSED), "global_exclusions": 0 if excluded is None else len(excluded),
        "index_generation": index.path.name, "graph_cache": cache.root.name, "graph_generation": cache.generation(),
        "k": k, "peaks_per_donor": peaks, "queries": q.height, "query_scans": q["spectra"].list.len().sum(),
        "supported_queries": hits["qid"].n_unique(), "donors": len(hits), "donor_graphs": hits["graph_row"].n_unique(),
        "unsupported_graphs": int((graph_atoms == 0).sum()), "donors_with_shift_match": shifted_hits,
        "peak_rows": int(off[-1]), "seconds": monotonic() - start,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("eval", "kgroups"))
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--donors", type=int, default=8)
    p.add_argument("--peaks", type=int, default=32)
    args = p.parse_args()
    if args.donors <= 0 or args.peaks <= 0 or args.workers <= 0:
        p.error("donors, peaks, and workers must be positive")
    if args.out.exists():
        p.error(f"output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".analog-bank-") as scratch:
        stage = Path(scratch) / "bank"
        with usage.Scope() as scope:
            result = build(args.source, stage, args.workers, args.donors, args.peaks)
        result |= {"scope": scope.report(), "main": usage.process()}
        (stage / "build.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
