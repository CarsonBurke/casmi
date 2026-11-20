"""Instrument check: are W1's stored is_true flags the competition's matches, within W1's top 25?

The metric matches on tautomer-canonical IK14 after RDKit canonicalisation, and its own notes say protomers /
charge variants share that key while differing in formula. `eval.candidates.label_truth` gates on Hill formula
and skeleton before computing keys, so it can miss them. Exact here: every top-25 row whose heavy-atom
composition equals the truth's gets the metric key (the cached `metric_keys`); any key-equal row is a hit.

Prediction (written before running): disagreements on <1% of queries; W1 MRR moves < .005 in any pool.
Cost: ~69k top-25 rows, heavy-composition filter leaves maybe ~10-20k; keys mostly cached. < 0.05 CPU-h.
Peak RSS: ranked scan of 41.5M rows x 3 cols ~ 1 GB; minimum ~ a few hundred MB.
Run 1 (full sort + window rank): 7.8 GB anon, a defect. Run 2 (streamed row groups, `stream.py`): predict 0.6-1.0 GB.
"""

import re

import polars as pl
from stream import rows_for, top_k

from casmi.eval.candidates import metric_keys
from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
K = 25
_TOK = re.compile(r"([A-Z][a-z]?)(\d*)")


def heavy(formula: str | None) -> str | None:
    if formula is None:
        return None
    body = re.sub(r"[+-]\d*$", "", formula)
    c: dict[str, int] = {}
    for el, n in _TOK.findall(body):
        if el != "H":
            c[el] = c.get(el, 0) + (int(n) if n else 1)
    return ";".join(f"{k}{v}" for k, v in sorted(c.items()))


def rr_table(top: pl.DataFrame, col: str) -> pl.DataFrame:
    first = top.filter(pl.col(col)).group_by("qid").agg(pl.col("rank").min())
    return first.with_columns((1.0 / pl.col("rank")).alias("rr")).select("qid", "rr")


def main() -> None:
    scope = Scope()
    q = pl.read_parquet(f"{ROOT}/data/splits/queries.parquet").with_row_index("qid").select(
        pl.col("qid").cast(pl.UInt32), "pool", "cls", pl.col("key").alias("true_key"), pl.col("formula").alias("tf"))
    ranked = (top_k(f"{ROOT}/data/eval_v2g/ranked_v3frag_g_s2.parquet", K, "rank_score", ["ik14", "is_true"])
              .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rank")))
    pool = rows_for(f"{ROOT}/data/eval_v2g/pool.parquet", ranked, ["smiles", "formula"])
    top = ranked.join(pool, on=["qid", "ik14"], how="left").join(q, on="qid")
    forms = pl.concat([top["formula"], top["tf"]]).unique().drop_nulls()
    hv = pl.DataFrame({"f": forms, "h": [heavy(f) for f in forms.to_list()]})
    top = (top.join(hv.rename({"f": "formula", "h": "hc"}), on="formula", how="left")
           .join(hv.rename({"f": "tf", "h": "thc"}), on="tf", how="left"))
    cand = top.filter(pl.col("hc") == pl.col("thc"))
    keys = metric_keys(cand["smiles"].drop_nulls().unique().to_list(), workers=8)
    top = top.join(keys, on="smiles", how="left").with_columns(
        (pl.col("key") == pl.col("true_key")).fill_null(False).alias("is_true_metric"))
    dis = top.filter(pl.col("is_true") != pl.col("is_true_metric"))
    print(f"top-{K} rows {top.height}, same heavy comp {cand.height}, flag disagreements {dis.height} "
          f"on {dis['qid'].n_unique()} queries")
    print(dis.group_by("pool", "cls", "is_true", "is_true_metric").agg(pl.len(), pl.col("qid").n_unique().alias("q"))
          .sort("pool", "cls"))
    print(dis.select("qid", "pool", "cls", "rank", "is_true", "is_true_metric", "formula", "tf", "smiles").head(40))
    a = rr_table(top, "is_true").rename({"rr": "rr_stored"})
    b = rr_table(top, "is_true_metric").rename({"rr": "rr_metric"})
    per = q.select("qid", "pool", "cls").join(a, on="qid", how="left").join(b, on="qid", how="left").fill_null(0.0)
    print(per.group_by("pool", "cls").agg(pl.len(), pl.col("rr_stored").mean(), pl.col("rr_metric").mean(),
                                          (pl.col("rr_stored") != pl.col("rr_metric")).sum().alias("changed"))
          .sort("pool", "cls"))
    per.write_parquet(f"{ROOT}/data/tmp/rethink_20261120/label_audit.parquet")
    dis.select("qid", "pool", "cls", "rank", "ik14", "is_true", "is_true_metric", "formula", "tf", "smiles", "key",
               "true_key").write_parquet(f"{ROOT}/data/tmp/rethink_20261120/label_disagreements.parquet")
    print("self", process(), "scope", scope.report())


if __name__ == "__main__":
    main()
