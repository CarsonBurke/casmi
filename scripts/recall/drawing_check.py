"""Do the inverse's inputs for a truth's pool copies equal those of its corpus drawing? (CPU, exposed eval pool)

For each eval query, every in-pool truth copy's legacy graph record and count fingerprint are compared with those of
the query's own corpus SMILES. A copy drawn differently (charges, tautomer, explicit H) gives the towers another
input, hence another embedding. Split by the copy's origin (catalogue, W1-guided, plain edit product).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

from casmi.inverse.fingerprint import _fp_chunk
from casmi.molgraph import encode

ROOT = Path("/home/marvin/Documents/repositories/casmi")


def fp(smiles: str) -> bytes:
    idx, val, _ = _fp_chunk([smiles])
    return idx.tobytes() + val.tobytes()


def main(out: Path) -> None:
    copies = (pl.scan_parquet(ROOT / "data/eval_v2g/pool.parquet").filter("is_true")
              .select("qid", "smiles", "generated", "guided").collect())
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["smiles"]).with_row_index("qid").with_columns(
        pl.col("qid").cast(pl.UInt32)).rename({"smiles": "truth_smiles"})
    origin = pl.read_parquet(out / "exposed_per_query.parquet", columns=["qid", "origin", "xe_above", "inv_above"])
    copies = copies.join(queries, on="qid").join(origin, on="qid")
    g_same = [encode(a).tobytes() == encode(b).tobytes() for a, b in zip(copies["smiles"], copies["truth_smiles"], strict=True)]
    f_same = [fp(a) == fp(b) for a, b in zip(copies["smiles"], copies["truth_smiles"], strict=True)]
    copies = copies.with_columns(graph_same=pl.Series(g_same), fp_same=pl.Series(f_same),
                                 kind=pl.when(~pl.col("generated")).then(pl.lit("catalogue"))
                                 .when(pl.col("guided")).then(pl.lit("guided")).otherwise(pl.lit("plain")))
    by_copy = copies.group_by("kind").agg(pl.len(), pl.col("graph_same").mean(), pl.col("fp_same").mean()).sort("kind")
    # Per query: does any copy carry the corpus drawing's exact inputs?
    per_q = copies.group_by("qid", "origin").agg((pl.col("graph_same") & pl.col("fp_same")).any().alias("exact_any"),
                                                 pl.col("xe_above").first(), pl.col("inv_above").first())
    by_q = per_q.group_by("origin", "exact_any").agg(pl.len(), (pl.col("xe_above") < 1000).mean().alias("xe@1k"),
                                                     (pl.col("inv_above") < 1000).mean().alias("inv@1k")).sort("origin", "exact_any")
    print(by_copy)
    print(by_q)
    (out / "drawing_check.json").write_text(json.dumps({"by_copy": by_copy.to_dicts(), "by_query": by_q.to_dicts()},
                                                       indent=1) + "\n")
    copies.write_parquet(out / "drawing_check_copies.parquet")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
