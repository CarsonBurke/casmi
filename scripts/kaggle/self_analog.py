"""Whether each visible molecule's top spectral analog is its own reference: the mechanism by which S2o-nbL, which
withholds a candidate's own structure from its analog features, scores the visible rehearsal below S2o.

Every visible scan copies an Enveda-180 training record, so the library holds each truth's own spectrum. Per visible
molecule: the top analog structure (`casmi.analogs.search_analogs`, as the kernel runs it, on the analog index the
local end-to-end run built from the corpus store), its similarity, whether its key is the truth's key, and the rank
the truth's own structure reaches among the analogs.

    PYTHONPATH=OVERLAY/src python scripts/kaggle/self_analog.py --test CONVERTED_TEST --index ANALOG_INDEX --out FILE
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.analogs import search_analogs
from casmi.spectra import SpectrumStore

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
TRUTHS = DATA / "tmp/kaggle_20261120/rehearsal/truths.parquet"
STRUCTURES = DATA / "corpus/structures.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", type=Path, required=True, help="the converted visible test (queries.parquet, spectra_store)")
    ap.add_argument("--index", type=Path, required=True, help="an analog index of the corpus store (`analogs.build_index`)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    queries = pl.read_parquet(args.test / "queries.parquet").with_row_index("qid")
    analogs = search_analogs(queries.select("qid", "spectra"), SpectrumStore(args.test / "spectra_store"), args.index,
                             args.workers)
    keys = pl.read_parquet(STRUCTURES, columns=["mol_id", "key"]).cast({"mol_id": pl.Int64})
    truths = pl.read_parquet(TRUTHS)
    ranked = (analogs.join(keys, on="mol_id", how="left")
              .with_columns(rank=pl.col("sim").rank("ordinal", descending=True).over("qid"))
              .join(queries.select("qid", "molecule_id"), on="qid").join(truths, on="molecule_id"))
    top = ranked.filter(pl.col("rank") == 1).select("molecule_id", top_key="key", top_sim="sim")
    own = (ranked.filter(pl.col("key").str.slice(0, 14) == pl.col("truth_key"))
           .group_by("molecule_id").agg(own_rank=pl.col("rank").min(), own_sim=pl.col("sim").max()))
    out = (truths.join(top, on="molecule_id", how="left").join(own, on="molecule_id", how="left")
           .with_columns(top_is_own=pl.col("top_key").str.slice(0, 14) == pl.col("truth_key")))
    out.write_parquet(args.out)
    print(out.select(pl.len(), pl.col("top_is_own").mean(), pl.col("own_rank").is_not_null().mean(),
                     pl.col("top_sim").median(), pl.col("own_sim").median()))


if __name__ == "__main__":
    main()
