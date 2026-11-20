"""Reach ceiling on the np-series panel with its truths made catalogue-absent.

np-series (`data/bench/np-series/v1`) is 2,000 natural products, one per formula and scaffold, all in the catalogue.
Making the truth absent is a deletion, and what else is deleted with it decides what the read means:

- `truth`: the truth's own structure (every corpus structure of its metric key) and its spectra leave the library.
  Its congeners stay: the regime of a new member of a studied series.
- `series`: the series guard's whole held set leaves the library (`casmi.data.held_panels`: the panels' truths,
  measured Morgan neighbours at Tanimoto >= .70, specific scaffolds, and their scans). The regime of new chemistry.

Sources are library spectral analogues (top 8 by entropy similarity, `casmi.analogs.search_analogs` on the eval
index) edited per `casmi.absent.reach`. The served writer and W1 trained on these queries' spectra, so they give no
honest read here and are not run.

    python -m casmi.absent.npseries --out data/tmp/writer_20261120/reach_np --workers 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.absent.reach import SEEDS_SCHEMA, Truths, ik14s, reach
from casmi.analogs import AnalogIndex, search_analogs
from casmi.data.held_panels import exclusion
from casmi.data.library import reference_store

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
PANEL = DATA / "bench/np-series/v1"
INDEX = DATA / "eval/analog_index"
K = 8


def truths(workers: int) -> Truths:
    q = pl.read_parquet(PANEL / "queries.parquet", columns=["qid", "mol_id", "key", "formula", "domain", "np_db"])
    corpus = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "smiles"])
    q = q.join(corpus.cast({"mol_id": q.schema["mol_id"]}), on="mol_id", how="left")
    if q["smiles"].null_count():
        raise ValueError("an np-series truth has no corpus structure")
    q = q.join(ik14s(q["smiles"].to_list(), workers), on="smiles", how="left")
    return Truths(q.with_columns(pool=pl.lit("np-series"), nn_band=pl.col("domain")))


def analogues(t: Truths, regime: str, workers: int) -> pl.DataFrame:
    store = reference_store()
    index = AnalogIndex.published(INDEX)
    scans = pl.read_parquet(PANEL / "scans.parquet", columns=["qid", "spectrum_row"])
    queries = scans.group_by("qid").agg(spectra=pl.col("spectrum_row").cast(pl.Int64)).join(
        t.frame.select("qid", "key"), on="qid")
    corpus = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "key"])
    same_key = corpus.join(t.frame.select("qid", "key"), on="key").group_by("qid").agg(
        exclude_mols=pl.col("mol_id").cast(pl.Int64))
    # The truth's listed reference scans, copies under other owners included (the panel's tables and its
    # processed-copy overlay), by the owners that carry the truth's key.
    listed = pl.concat([pl.read_parquet(PANEL / "held-reference-scans.parquet", columns=["mol_id", "spectrum_row"]),
                        pl.read_parquet(PANEL.parent / "processed-guard-v2/extra-reference-scans.parquet",
                                        columns=["mol_id", "spectrum_row"])]).cast(pl.Int64)
    own = (same_key.explode("exclude_mols").rename({"exclude_mols": "mol_id"})
           .join(listed, on="mol_id").group_by("qid").agg(exclude_spectra=pl.col("spectrum_row").unique()))
    queries = queries.join(same_key, on="qid", how="left").join(own, on="qid", how="left")
    # The series regime withholds every held scan (held structures' own and listed copies) from the index.
    exclude_rows = np.flatnonzero(exclusion().spectra) if regime == "series" else None
    hits = search_analogs(queries.select("qid", "spectra", "exclude_mols", "exclude_spectra"), store, index, workers,
                          k_analogs=K, exclude_index_rows=exclude_rows)
    smiles = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    return (hits.join(smiles, on="mol_id").sort("qid", "sim", descending=[False, True])
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
            .select("qid", source=pl.lit(f"lib_{regime}"), rank="rank", smiles="smiles"))


def summarize(r: pl.DataFrame, t: Truths) -> dict:
    out = {}
    for src in r["source"].unique().sort():
        part = t.frame.select("qid", "domain", "np_db").join(r.filter(pl.col("source") == src), on="qid", how="left")
        cols = {}
        for k in (1, 3, 8):
            cols[f"direct@{k}"] = (pl.col("direct") <= k).fill_null(False)
            cols[f"edit1@{k}"] = ((pl.col("edit1") <= k) & ~pl.col("derivative").fill_null(False)).fill_null(False)
            cols[f"edit1_any@{k}"] = (pl.col("edit1") <= k).fill_null(False)
            cols[f"edit2@{k}"] = (pl.col("edit2") <= k).fill_null(False)
        cols["within2@8"] = cols["direct@8"] | cols["edit1@8"] | cols["edit2@8"]
        rows = []
        for by in (None, "domain", "np_db"):
            g = part.with_columns(**cols)
            g = (g.select(pl.len().alias("n"), *[pl.col(c).mean() for c in cols]) if by is None
                 else g.group_by(by).agg(pl.len().alias("n"), *[pl.col(c).mean() for c in cols]).sort(by))
            rows += g.with_columns(by=pl.lit(by or "all")).to_dicts()
        out[src] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        t = truths(args.workers)
        parts = []
        for regime in ("truth", "series"):
            # each regime's analogue search is the slow step: persist it, and reuse it on a rerun
            path = args.out / f"seeds_{regime}.parquet"
            if not path.exists():
                analogues(t, regime, args.workers).cast(SEEDS_SCHEMA).write_parquet(path)
            parts.append(pl.read_parquet(path))
        seeds = pl.concat(parts)
        seeds.write_parquet(args.out / "seeds.parquet")
        r = reach(seeds, t, {"lib_truth": K, "lib_series": K}, args.workers)
        r.write_parquet(args.out / "reach.parquet")
        t.frame.write_parquet(args.out / "truths.parquet")
    summary = summarize(r, t)
    summary["scope"] = scope.report()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
