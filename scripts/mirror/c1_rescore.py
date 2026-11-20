"""C1 queries under other copy exclusions: library and analog features, and W1's Stage-2 RR with them.

    PYTHONPATH=src python scripts/mirror/c1_rescore.py OUT_DIR

Arms (each C1 query's library view; every other query is untouched and not scored):
  served        W1's masks (`eval_library`: own full lists, the split's `c1_mirrors` at entropy >= .95)
  no_processed  served, minus each query's processed copies the served mask keeps (`c1_rows.parquet`, kind
                "processed": every peak of the smaller spectrum within 1 mDa of the larger's, matched intensities
                at cosine >= .99, >= 4 peaks): the exact copy rule's view
  copy_rule     no_processed, plus the same-mol rows c1_mirrors removed that are neither copy nor processed copy
                (library features only: the analog index cannot add rows)
  record_only   only the own full lists withheld (what a record-ID exclusion leaves; library features only)
Analog features of the arms without their own analog table are the served ones.

Stage 2: W1's boosters (`data/models/ranker_v3frag_g_s2`, its folds from the Stage-1 table) on the C1 queries'
Stage-1 shortlists (top 500 of `ranked_v3_frag_hn_nosid`), all other scores as W1 read them. Stage 1 is not
re-run: a C1 truth's Stage-1 rank under the arms is checked against the shortlist cut instead.
Writes lib_<arm>.parquet, ana_<arm>.parquet, rr.parquet (qid, arm, rr, rr_non_np), rescore.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import usage
from casmi.analogs import _published, analog_features, index_ready, search_analogs
from casmi.data.library import reference_store, reference_structures
from casmi.eval.library import eval_library, library_features
from casmi.metric import grouped_rr
from casmi.queries import read_queries
from casmi.rank import KEYS, aligned, ranked_folds, read_pool, read_rows, score_oof

sys.path.insert(0, str(Path(__file__).parent))
from eval_copies import full_lists  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data/splits"
E = ROOT / "data/eval_v2g"
STAGE1 = E / "ranked_v3_frag_hn_nosid.parquet"
W1 = E / "ranked_v3frag_g_s2.parquet"
LIBRARY_K = ROOT / "data/eval_v2/scores/library_k.parquet"
ANALOGS_K = E / "scores/analogs_k.parquet"
OTHER = [E / "scores/inv_v3_frag.parquet", E / "scores/fwd_v2_pk.parquet", E / "scores/fwd_v2_readout.parquet"]
TOP = 500
WORKERS = 8


def stage2_base(c1_ids: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame, list[dict]]:
    """The queries' Stage-1 shortlists (keys, is_true, Stage-1 rank) and their Stage-2 inputs other than the library and
    analog features (pool columns, inverse and forward scores, as W1 read them); the truths' Stage-1 ranks."""
    at = np.flatnonzero(np.isin(pl.read_parquet(STAGE1, columns=["qid"])["qid"].to_numpy(), c1_ids.to_numpy()))
    s1 = read_rows(STAGE1, [*KEYS, "is_true", "rank_score"], at).with_columns(row=pl.Series(at))
    s1 = s1.with_columns(s1_rank=pl.col("rank_score").rank("ordinal", descending=True).over("qid"))
    ranks = s1.filter("is_true").group_by("qid").agg(pl.col("s1_rank").min())["s1_rank"].describe().to_dicts()
    short = s1.filter(pl.col("s1_rank") <= TOP)
    prow = short["row"].to_numpy()
    base = read_pool(E / "pool.parquet", rows=prow)
    n_pool = pl.scan_parquet(E / "pool.parquet").select(pl.len()).collect().item()
    for p in OTHER:  # a pool-aligned table at the same positions (checked by key); a shortlist table by key
        if pl.scan_parquet(p).select(pl.len()).collect().item() == n_pool:
            t = read_rows(p, rows=prow)
            assert t.select(KEYS).equals(base.select(KEYS)), p
        else:
            t = pl.scan_parquet(p).filter(pl.col("qid").is_in(c1_ids.implode())).collect()
        base = aligned(base, t)
    return short, base, ranks


def w1_stage2() -> tuple[list[lgb.Booster], pl.DataFrame]:
    return ([lgb.Booster(model_file=str(ROOT / f"data/models/ranker_v3frag_g_s2/fold{f}.txt")) for f in range(5)],
            ranked_folds(STAGE1, 5))


def rr_of(frame: pl.DataFrame, col: str) -> np.ndarray:
    """Expected RR per query (in order of first appearance) of `col` over the rows (sorted by qid); no truth: 0."""
    starts = np.flatnonzero(np.r_[True, frame["qid"].to_numpy()[1:] != frame["qid"].to_numpy()[:-1]])
    return np.nan_to_num(grouped_rr(starts, frame["is_true"].to_numpy(), frame[col].to_numpy()), nan=0.0)


def as_rows(frame: pl.DataFrame, arm: str) -> pl.DataFrame:
    frame = frame.sort(KEYS)
    uq = frame["qid"].unique(maintain_order=True)
    return pl.DataFrame({"qid": uq, "arm": arm, "rr": rr_of(frame, "rank_score"), "rr_non_np": rr_of(frame, "rank_score_non_np")})


def main() -> None:
    out = Path(sys.argv[1])
    report: dict = {}
    with usage.Scope() as scope:
        store = reference_store()
        q = read_queries(SPLITS / "queries.parquet")
        c1 = q.filter(pl.col("cls") == "C1")
        c1_ids = c1["qid"].cast(pl.UInt32)
        withheld = np.load(SPLITS / "train_excluded_spectra.npy")
        mols = np.load(SPLITS / "train_excluded_mols.npy")
        lib_mask = eval_library(store, q, withheld, mols)
        ana_mask = eval_library(store, q, withheld, None)
        rows = pl.read_parquet(out / "c1_rows.parquet")
        processed = rows.filter((pl.col("kind") == "processed") & ~pl.col("removed")).select(
            pl.col("qid").cast(pl.Int64), spectrum=pl.col("row").cast(pl.Int64))
        restored = rows.filter((pl.col("kind") == "independent") & pl.col("removed"))["row"].to_numpy()
        own = full_lists(q, store.meta).join(c1.select("qid"), on="qid")["spectrum"].to_numpy()
        record = np.ones(len(store), bool)
        record[own] = False
        record &= ~np.isin(store.mol_id, mols)
        copy_rule = lib_mask.copy()
        copy_rule[restored] = True

        # library features of the C1 queries' library candidates
        lib_cands = (pl.scan_parquet(E / "pool.parquet").filter(pl.col("qid").is_in(c1_ids.implode()) & pl.col("in_library"))
                     .select("qid", "ik14", "lib_mol_id").collect())
        qs = c1.select("qid", "spectra")
        lib = {arm: library_features(lib_cands, qs, store, store, mask, wh) for arm, (mask, wh) in {
            "served": (lib_mask, None), "no_processed": (lib_mask, processed), "copy_rule": (copy_rule, processed),
            "record_only": (record, None)}.items()}
        k = pl.read_parquet(LIBRARY_K).filter(pl.col("qid").is_in(c1_ids.implode()))
        chk = lib["served"].join(k, on=KEYS, how="full", suffix="_k", coalesce=True)
        report["library_k_vs_served"] = {
            "rows": chk.height, "max_abs_diff": float(chk.select((pl.col("lib_sim_max") - pl.col("lib_sim_max_k")).abs().max()).item() or 0),
            "rows_diff": int(chk.select(((pl.col("lib_sim_max") - pl.col("lib_sim_max_k")).abs() > 1e-6).sum()).item()),
            "null_mismatch": int(chk.select((pl.col("lib_sim_max").is_null() != pl.col("lib_sim_max_k").is_null()).sum()).item())}
        for arm, t in lib.items():
            t.write_parquet(out / f"lib_{arm}.parquet")

        # analog features: served search, and with each query's processed copies excluded
        index_dir = ROOT / "data/eval/analog_index"
        if not index_ready(index_dir, ana_mask, store):
            raise SystemExit("the published analog index is not the served mask's; refusing to rebuild it here")
        index = _published(index_dir)[1]
        aq = c1.select("qid", "spectra").cast({"qid": pl.Int64}).join(
            processed.group_by("qid").agg(pl.col("spectrum").sort().alias("exclude_spectra")), on="qid", how="left"
        ).with_columns(pl.col("exclude_spectra").fill_null(pl.lit([], pl.List(pl.Int64))),
                       exclude_mols=pl.lit([], pl.List(pl.Int64)))
        mol_smiles = reference_structures(["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
        pool_c1 = pl.scan_parquet(E / "pool.parquet").filter(pl.col("qid").is_in(c1_ids.implode())).select("qid", "ik14", "smiles")
        ana = {}
        for arm, frame in (("served", aq.with_columns(exclude_spectra=pl.lit([], pl.List(pl.Int64)))), ("no_processed", aq)):
            hits = search_analogs(frame.select("qid", "spectra", "exclude_mols", "exclude_spectra"), store, index, WORKERS)
            hits.write_parquet(out / f"analogs_{arm}.parquet")
            ana[arm] = analog_features(pool_c1.collect(), hits, mol_smiles, WORKERS).cast({"qid": pl.UInt32})
            ana[arm].write_parquet(out / f"ana_{arm}.parquet")
        ana_k = pl.scan_parquet(ANALOGS_K).filter(pl.col("qid").is_in(c1_ids.implode())).collect()
        chk = ana["served"].join(ana_k, on=KEYS, suffix="_k")
        report["analogs_k_vs_served"] = {
            "rows": chk.height, "max_abs_diff_ana_max": float(chk.select((pl.col("ana_max") - pl.col("ana_max_k")).abs().max()).item() or 0),
            "rows_diff": int(chk.select(((pl.col("ana_max") - pl.col("ana_max_k")).abs() > 1e-5).sum()).item())}
        ana |= {"copy_rule": ana["no_processed"], "record_only": ana["served"]}

        # Stage 2 on the C1 shortlists
        short, base, report["truth_stage1_rank"] = stage2_base(c1_ids)
        boosters, folds = w1_stage2()
        w1 = pl.read_parquet(W1, columns=[*KEYS, "rank_score", "rank_score_non_np"]).join(short.select(KEYS), on=KEYS)
        rr_rows = []

        w1t = base.select(*KEYS, "is_true").join(w1, on=KEYS)
        rr_rows.append(as_rows(w1t, "w1_stored"))
        for arm in ("served", "no_processed", "copy_rule", "record_only"):
            c = aligned(aligned(base, lib[arm]), ana[arm].join(base.select(KEYS), on=KEYS))
            oof, oof_non_np = score_oof(c, boosters, fold_map=folds, num_threads=WORKERS)
            t = c.select(*KEYS, "is_true").with_columns(rank_score=pl.Series(oof), rank_score_non_np=pl.Series(oof_non_np))
            t.write_parquet(out / f"s2_{arm}.parquet")
            rr_rows.append(as_rows(t, arm))
        rr = pl.concat(rr_rows).join(c1.select(pl.col("qid").cast(pl.UInt32), "pool"), on="qid")
        rr.write_parquet(out / "rr.parquet")
        report["rr"] = rr.group_by("pool", "arm").agg(pl.len(), pl.col("rr").mean(), pl.col("rr_non_np").mean()).sort("pool", "arm").to_dicts()
    report["usage"] = scope.report()
    (out / "rescore.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
