"""Per-query reciprocal ranks of every leaderboard-scored system, for calibrating the eval against the LB.

The headline (`casmi.eval.report`) compresses each system into one weighted number. To ask which test
composition is consistent with *all* leaderboard results at once (`casmi.studies.lb_calibration`), we need
each system's reciprocal rank on every eval query, plus the query attributes a test composition can be
expressed in (pool, class, truth popularity, library coverage, NP-database membership).

Reciprocal ranks here are the *expected* MRR@25 term under a random tie break (`casmi.metric.expected_rr`,
the canonical definition), which is what a submission gets (it breaks ties by ik14, unrelated to the truth). `casmi.eval.report.true_ranks` counts
ties as half a rank, which understates 1/rank whenever the truth is tied (Jensen); it matters for the
popularity probes, where many candidates share a popularity of 0.

Systems:
  prior, np_prior, np_last   the three probes of `casmi.submit` (`--mode prior / np-prior / np-last`)
  *_clr                      the same with each query's truths stripped of COCONUT/LOTUS membership
                             (what the probe scores if the truth were a PubChem-only compound)
  ranked tables              `rank_score` of `casmi.rank` outputs (and `rank_score_non_np` as *_clr)

Ranked tables are read row-aligned with the pool when they are (both sorted by qid, ik14), else joined on (qid, ik14).

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.query_rr [--out data/eval_v2/studies/query_rr.parquet]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.eval.report import prior_score
from casmi.metric import expected_rr, key_counts
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]
EVAL = ROOT / "data/eval_v2"
# name -> ranked table; the LB-scored and pending submissions plus the library-only reference.
RANKED = {
    "v2base": "ranked.parquet",            # LB 0.318 (casmi-models-v2base)
    "e7": "ranked_e7.parquet",             # LB 0.325 (kernel v2)
    "e7fix_k": "ranked_e7fix_k_nppub.parquet",  # LB 0.351
    "k_np0": "ranked_k_np0.parquet",
    "k_np22": "ranked_k_np22.parquet",     # LB 0.346
    "joint_x2": "ranked_joint_x2.parquet",
    "joint_x2_hn": "ranked_joint_x2_hn.parquet",  # LB 0.380
    "libonly": "ranked_libonly.parquet",
}
def per_query(starts: np.ndarray, is_true: np.ndarray, s: np.ndarray,
              keys_of: Callable[[np.ndarray], Sequence[str | None]] | None = None) -> np.ndarray:
    """Expected RR per query (NaN where the truth is not among the candidates); unscored (NaN) rows rank last. With
    `keys_of` (the metric keys of given rows) a rival counts once per key (`casmi.metric.key_counts`)."""
    _, better, tied, has = key_counts(starts, is_true, np.where(np.isnan(s), -np.inf, s), keys_of)
    return np.where(has, expected_rr(better, tied), np.nan)


def pool_keys(pool: Path) -> Callable[[np.ndarray], list[str | None]]:
    """The metric keys of rows of `pool` by position: of their SMILES, through the key cache, each row resolved once
    across calls (the systems share most contending rows)."""
    from casmi.eval.candidates import metric_keys
    from casmi.rank import read_rows

    known: dict[int, str | None] = {}

    def keys_of(rows: np.ndarray) -> list[str | None]:
        todo = np.array([r for r in rows.tolist() if r not in known], np.int64)
        if len(todo):
            smiles = read_rows(pool, ["smiles"], todo)["smiles"]
            keys = metric_keys(smiles.drop_nulls().unique().to_list(), 8)
            got = smiles.to_frame().join(keys, on="smiles", how="left", maintain_order="left")["key"].to_list()
            known.update(zip(todo.tolist(), got, strict=True))
        return [known[r] for r in rows.tolist()]

    return keys_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=EVAL / "pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=EVAL / "studies/query_rr.parquet")
    ap.add_argument("--ranked", nargs="*", default=[], help="more systems as name=ranked table (ablations)")
    args = ap.parse_args()
    ranked = RANKED | {k: v for k, v in (r.split("=", 1) for r in args.ranked)}

    pool = pl.read_parquet(args.pool, columns=["qid", "is_true", "in_coconut", "in_lotus", "pc_literature",
                                               "pc_patents", "pc_synonyms", "generated", "in_library"])
    qid = pool["qid"].to_numpy()
    assert (np.diff(qid.astype(np.int64)) >= 0).all()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    is_true = pool["is_true"].to_numpy()
    keys_of = pool_keys(args.pool)  # rivals count once per metric key; keys are read for the contending rows only
    member = (pool["in_coconut"] | pool["in_lotus"]).fill_null(False).to_numpy().astype(np.float64)
    prior = pool.select(prior_score()).to_series().to_numpy()
    out = {"qid": qid[starts]}
    # Truth attributes (max over true rows).
    t = pool.filter(pl.col("is_true")).group_by("qid").agg(
        (pl.col("in_coconut") | pl.col("in_lotus")).any().alias("truth_member"),
        prior_score().max().alias("truth_pop"), pl.col("generated").any().alias("truth_generated"),
        pl.col("in_library").any().alias("truth_in_library"))
    n = pool.group_by("qid").agg(pl.len().alias("n_cands"), (pl.col("in_coconut") | pl.col("in_lotus")).sum().alias("n_member"))
    del pool

    clr_member = np.where(is_true, 0.0, member)
    for name, m in (("prior", None), ("np_prior", member), ("np_last", -member)):
        s = prior if m is None else 100 * m + prior
        out[name] = per_query(starts, is_true, s, keys_of)
        if m is not None:
            out[f"{name}_clr"] = per_query(starts, is_true, 100 * (clr_member if name == "np_prior" else -clr_member) + prior, keys_of)
    out["prior_clr"] = out["prior"]
    del member, clr_member, prior

    for name, f in ranked.items():
        path = EVAL / f if not Path(f).is_absolute() and not Path(f).exists() else Path(f)
        cols = [c for c in ("qid", "is_true", "rank_score", "rank_score_non_np") if c in pq.read_schema(path).names]
        r = pl.read_parquet(path, columns=cols)
        if r.height != len(qid) or not ((r["qid"].to_numpy() == qid).all() and (r["is_true"].to_numpy() == is_true).all()):
            # Not row-aligned with the pool: align by (qid, ik14); pool rows missing from the table score -inf.
            keys = pl.read_parquet(args.pool, columns=["qid", "ik14"]).with_row_index("row")
            r = keys.join(pl.read_parquet(path, columns=[*cols, "ik14"]).drop("is_true"), on=["qid", "ik14"],
                          how="left").sort("row")
            print(f"{name}: aligned by (qid, ik14); {r['rank_score'].is_null().sum()} pool rows unscored", flush=True)
            r = r.with_columns(pl.col("^rank_score.*$").fill_null(-np.inf))
        out[name] = per_query(starts, is_true, r["rank_score"].to_numpy(), keys_of)
        if "rank_score_non_np" in cols:
            out[f"{name}_clr"] = per_query(starts, is_true, r["rank_score_non_np"].to_numpy(), keys_of)
        print(f"{name}: done", flush=True)
        del r

    q = read_queries(args.queries).select("qid", "pool", "cls", "nn_lib", "mass", pl.col("spectra").list.len().alias("n_spectra"))
    res = (q.join(pl.DataFrame(out).with_columns(pl.col("qid").cast(q.schema["qid"])), on="qid", how="left")
           .join(t.with_columns(pl.col("qid").cast(q.schema["qid"])), on="qid", how="left")
           .join(n.with_columns(pl.col("qid").cast(q.schema["qid"])), on="qid", how="left"))
    systems = [c for c in res.columns if c in out and c != "qid"]
    res = res.with_columns(pl.col(systems).fill_null(0.0).fill_nan(0.0), found=pl.col("truth_pop").is_not_null())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(args.out)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(300)
    print(res.group_by("pool", "cls").agg(pl.len(), pl.col(systems).mean().round(3)).sort("pool", "cls"))


if __name__ == "__main__":
    main()
