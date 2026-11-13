"""Part-keyed coupling retrieval (`casmi.generate.couple`) on the eval: recall per filter, candidate volume, and
MRR@25 once the coupled rows are admitted into W1's pipeline.

Work directory `data/tmp/parts_20261109/` (`--work`). Stages (each one mlq job, or sharded):

    index       the parts index of every enveda-180 training structure and COCONUT/LOTUS structure (couple index)
    targets     each query's target formulas: the distinct formulas of W1's guided stage-1 ranking, best first
    withheld    per query, the index sources its simulation removes (`couple.withheld_sources`)
    truth       each truth's own cuts, as index part-roles and sites
    pairs       per query, the pairs that couple to a target (`Joiner.query_pairs`), with per-stage counts and
                whether the truth's pair survives each (sharded: --shard I/N)
    products    the pairs' products, one row per (qid, ik14), truth-labelled (`casmi.eval.candidates.label_truth`)
    rows        the products not in W1's guided pool, as pool rows (`admit/new_rows.parquet`) for
                `scripts/parts_coupling/admit.py`
    recall      recall and volume per filter stage and cell

Recall stages, per query (a truth counts at a stage when one of its cuts survives every filter so far):
    cut         the truth has an amide/ester/acetal cut at all
    parts       both parts of a cut, in their roles, are contributed by some source the query does not withhold
    formula     ... and the truth's formula is among the query's top-k target formulas
    peaks       ... and one of the two parts has a diagnostic peak (`couple.peak_evidence`)
    attested    ... and both parts' sites are attested by a non-withheld source (else the site comes from
                enumeration, `couple.ROLE_SITES`)
    product     the truth is among the query's coupled structures (metric key)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.generate import couple as cp
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data/tmp/parts_20261109"
E = ROOT / "data/eval_v2g"
QUERIES = ROOT / "data/splits/queries.parquet"
STAGE1 = E / "ranked_v3_frag_hn_nosid.parquet"
TOL_PPM, TOL_ABS = 20.0, 0.003  # `casmi.inverse.annotate`'s fragment tolerance; every query spectrum is high-res


# ------------------------------------------------------------------------------------------------ targets
def targets(a) -> None:
    """Top-`k` formulas per query by their best W1 guided stage-1 score (the pipeline's formula call)."""
    chunks = []
    for lo in range(0, 3000, 250):  # query ranges (both tables are sorted by qid): bounded memory
        sel = pl.col("qid").is_between(lo, lo + 249)
        pool = pl.scan_parquet(E / "pool.parquet").filter(sel).select("qid", "ik14", "formula")
        ranked = pl.scan_parquet(STAGE1).filter(sel).select("qid", "ik14", "rank_score")
        chunks.append(pool.join(ranked, on=["qid", "ik14"]).group_by("qid", "formula").agg(pl.col("rank_score").max())
                      .collect())
    best = (pl.concat(chunks).sort(["qid", "rank_score", "formula"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(a.k).group_by("qid", maintain_order=True)
            .agg(pl.col("formula").alias("formulas")))
    q = read_queries(QUERIES).select(pl.col("qid").cast(pl.UInt32), "pool", "cls", "formula")
    t = q.join(best, on="qid", how="left")
    hill = {f: cp.formula_vectors([f])[0].tobytes() for f in set(t["formula"].to_list()) | {
        x for xs in t["formulas"].drop_nulls().to_list() for x in xs}}
    rank = [next((i + 1 for i, f in enumerate(fs or []) if hill[f] == hill[tf]), None)
            for tf, fs in zip(t["formula"].to_list(), t["formulas"].to_list(), strict=True)]
    t = t.with_columns(truth_formula_rank=pl.Series(rank, dtype=pl.Int8))
    t.write_parquet(a.work / "targets.parquet")
    print(t.group_by("pool", "cls").agg(*(((pl.col("truth_formula_rank") <= k).fill_null(False).mean()).alias(f"top{k}")
                                          for k in range(1, a.k + 1))).sort("pool", "cls"))


# ------------------------------------------------------------------------------------------------ withheld
_INDEX: cp.PartsIndex | None = None
_JOINER: cp.Joiner | None = None


def _load(index_dir: Path, joiner: bool) -> None:
    global _INDEX, _JOINER
    _INDEX = cp.PartsIndex.load(index_dir)
    _JOINER = cp.Joiner(_INDEX) if joiner else None


def _withheld_one(task: tuple[int, str, str, str, str, dict]) -> tuple[int, list[int]]:
    qid, key, smiles, formula, cls, keys = task
    return qid, cp.withheld_sources(_INDEX, cp.Withheld(key, smiles, formula, cls), keys).tolist()


def eval_truths() -> pl.DataFrame:
    return read_queries(QUERIES).select(pl.col("qid").cast(pl.UInt32), "pool", "cls", "key", "smiles", "formula")


def withheld(a) -> None:
    from casmi.eval.candidates import metric_keys

    index = cp.PartsIndex.load(a.work / "index")
    q = eval_truths()
    ws = {qid: cp.Withheld(k, s, f, c) for qid, k, s, f, c in q.select("qid", "key", "smiles", "formula", "cls").iter_rows()}
    cand = {qid: cp.record_candidates(index, w) for qid, w in ws.items()}
    need = sorted({index.sources["smiles"][int(s)] for c in cand.values() for s in c
                   if index.sources["key"][int(s)] is None})
    keys = dict(metric_keys(need, a.workers).iter_rows()) if need else {}
    print(f"record candidates: {sum(len(c) for c in cand.values())} over {sum(len(c) > 0 for c in cand.values())} "
          f"queries; {len(need)} database keys", flush=True)
    tasks = [(qid, w.key, w.smiles, w.formula, w.cls, {index.sources["smiles"][int(s)]: keys.get(index.sources["smiles"][int(s)])
                                                       for s in cand[qid]}) for qid, w in ws.items()]
    with mp.get_context("forkserver").Pool(a.workers, initializer=_load, initargs=(a.work / "index", False)) as pool:
        out = dict(pool.imap_unordered(_withheld_one, tasks, chunksize=8))
    t = pl.DataFrame({"qid": list(out), "src": list(out.values())}, schema={"qid": pl.UInt32, "src": pl.List(pl.Int64)})
    t = t.sort("qid")
    t.write_parquet(a.work / "withheld.parquet")
    s = q.join(t.with_columns(n=pl.col("src").list.len()), on="qid")
    print(s.group_by("pool", "cls").agg(pl.col("n").mean().alias("mean_withheld"), (pl.col("n") > 0).mean().alias("any"))
          .sort("pool", "cls"))


# ------------------------------------------------------------------------------------------------ truth cuts
def truth(a) -> None:
    """Each truth's cuts as index units (null where a part, part-role or site is not in the index)."""
    index = cp.PartsIndex.load(a.work / "index")
    q = eval_truths()
    rows = []
    for qid, smiles in q.select("qid", "smiles").iter_rows():
        for kind, e, es, n, ns in cp.hydrolyse(smiles):
            rows.append((qid, kind, e, es, n, ns))
    t = pl.DataFrame(rows, schema={"qid": pl.UInt32, "kind": pl.String, "e_smiles": pl.String, "e_site": pl.Int32,
                                   "n_smiles": pl.String, "n_site": pl.Int32}, orient="row")
    role = {d.name: (cp.ROLE[d.e_role], cp.ROLE[d.n_role]) for d in cp.DISCONNECTIONS}
    t = t.with_columns(e_role=pl.col("kind").replace_strict({k: r[0] for k, r in role.items()}, return_dtype=pl.Int8),
                       n_role=pl.col("kind").replace_strict({k: r[1] for k, r in role.items()}, return_dtype=pl.Int8))
    parts = index.parts.select("smiles", "part")
    units = index.units.select("unit", "rp", "part", "role", "site")
    for side in ("e", "n"):
        t = (t.join(parts.rename({"smiles": f"{side}_smiles", "part": f"{side}_part"}), on=f"{side}_smiles", how="left")
             .join(index.rps.select("rp", "part", "role").rename({"rp": f"{side}_rp", "part": f"{side}_part", "role": f"{side}_role"}),
                   on=[f"{side}_part", f"{side}_role"], how="left")
             .join(units.select("unit", "rp", "site").rename({"unit": f"{side}_unit", "rp": f"{side}_rp", "site": f"{side}_site"}),
                   on=[f"{side}_rp", f"{side}_site"], how="left"))
    t.write_parquet(a.work / "truth_cuts.parquet")
    print(f"truth cuts: {t.height} over {t['qid'].n_unique()} truths; both part-roles indexed: "
          f"{t.filter(pl.col('e_rp').is_not_null() & pl.col('n_rp').is_not_null())['qid'].n_unique()}")


# ------------------------------------------------------------------------------------------------ pairs
def query_spectra(store: SpectrumStore, rows: list[int]) -> cp.QuerySpectra:
    mz, rel, prec, sign = [], [], [], []
    for i in rows:
        m, it = store.peaks(i)
        order = np.argsort(m)
        m, it = np.asarray(m, np.float64)[order], np.asarray(it, np.float64)[order]
        mz.append(m)
        rel.append((it / it.max()).astype(np.float32) if len(it) else it.astype(np.float32))
        prec.append(store.precursor_mz[i])
        sign.append(np.sign(store.adducts.charge[store.adduct_id[i]]))
    n = len(rows)
    return cp.QuerySpectra(mz, rel, np.asarray(prec, np.float64), np.asarray(sign, np.float64),
                           np.full(n, TOL_PPM), np.full(n, TOL_ABS))


def _pairs_one(joiner: cp.Joiner, store: SpectrumStore, task: tuple) -> tuple[int, pl.DataFrame, dict]:
    qid, formulas, spectra, withheld_src, truth_units = task
    vecs = cp.formula_vectors(formulas)
    pairs = joiner.query_pairs(vecs, query_spectra(store, spectra), np.asarray(withheld_src, np.int64),
                               require_peak=False)
    peak = (pl.col("e_peaks") > 0) | (pl.col("n_peaks") > 0)
    stats = {"pairs_formula": pairs.height, "pairs_peaks": int(pairs.select(peak.sum()).item()),
             "pairs_attested": int(pairs.filter(peak & pl.col("e_attested") & pl.col("n_attested")).height)}
    for k in range(1, len(formulas) + 1):
        stats[f"pairs_peaks_top{k}"] = int(pairs.filter(peak & (pl.col("target") < k)).height)
    # Truth stages: the truth's (e_unit, n_unit) pairs among the joined pairs.
    if truth_units:
        tu = pl.DataFrame(truth_units, schema={"e_unit": pl.Int64, "n_unit": pl.Int64}, orient="row")
        hit = pairs.join(tu, on=["e_unit", "n_unit"])
        stats["truth_formula"] = hit.height > 0
        stats["truth_formula_target"] = int(hit["target"].min()) if hit.height else None
        stats["truth_peaks"] = hit.filter(peak).height > 0
        stats["truth_attested"] = hit.filter(peak & pl.col("e_attested") & pl.col("n_attested")).height > 0
    return qid, pairs.filter(peak).with_columns(qid=pl.lit(qid, pl.UInt32)), stats


def pairs(a) -> None:
    i, n = map(int, a.shard.split("/"))
    q = read_queries(QUERIES).select(pl.col("qid").cast(pl.UInt32), "spectra")
    t = pl.read_parquet(a.work / "targets.parquet").select("qid", "formulas").drop_nulls("formulas")
    w = pl.read_parquet(a.work / "withheld.parquet")
    tc = (pl.read_parquet(a.work / "truth_cuts.parquet").drop_nulls(["e_unit", "n_unit"])
          .group_by("qid").agg(pl.concat_list("e_unit", "n_unit").alias("units")))
    tasks = (q.join(t, on="qid").join(w, on="qid", how="left").join(tc, on="qid", how="left").sort("qid")
             .filter(pl.int_range(pl.len()) % n == i))
    jobs = [(qid, f[:a.k], s, wsrc or [], [tuple(x) for x in (u or [])])
            for qid, s, f, wsrc, u in tasks.select("qid", "spectra", "formulas", "src", "units").iter_rows()]
    out_dir = a.work / "pairs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # One index and spectrum store shared by threads (numpy releases the GIL in the join's array work).
    from concurrent.futures import ThreadPoolExecutor
    joiner, store = cp.Joiner(cp.PartsIndex.load(a.work / "index")), SpectrumStore()
    t0, frames, stats = time.perf_counter(), [], []
    with ThreadPoolExecutor(a.workers) as pool:
        for j, (qid, p, s) in enumerate(pool.map(lambda t: _pairs_one(joiner, store, t), jobs)):
            frames.append(p)
            stats.append({"qid": qid, **s})
            if j % 100 == 0:
                print(f"{j}/{len(jobs)} queries, {time.perf_counter() - t0:.0f} s", flush=True)
    pl.concat(frames).write_parquet(out_dir / f"pairs_{i:02d}.parquet")
    pl.DataFrame(stats, infer_schema_length=None).write_parquet(out_dir / f"stats_{i:02d}.parquet")
    print(f"shard {i}/{n}: {len(jobs)} queries, {sum(f.height for f in frames)} pairs, "
          f"{time.perf_counter() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ products
def products(a) -> None:
    """Products of each query's `--budget` best pairs (`budgeted`; all with 0), one row per structure, truth
    labelled; `--shard I/N` takes pair files I, I+N, ... (each partitions the queries) into `coupled{suffix}_I`."""
    from casmi.eval.candidates import label_truth

    i, n = map(int, a.shard.split("/"))
    index = cp.PartsIndex.load(a.work / "index")
    truth = eval_truths().select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                                 pl.col("smiles").alias("true_smiles"))
    t0, frames = time.perf_counter(), []
    for f in sorted((a.work / "pairs").glob("pairs_*.parquet"))[i::n]:
        # qid ranges (the files are qid-ordered): budgeting never holds a whole shard's pairs
        chunks = (pl.scan_parquet(f).filter(pl.col("qid").is_between(lo, lo + 249)).collect() for lo in range(0, 2750, 250))
        pairs = pl.concat([budgeted(c, a.budget) if a.budget else c for c in chunks])
        rows = cp.products(index, pairs, a.workers)
        frames.append(cp.per_structure(rows))
        print(f"{f.name}: {rows.height} routes from {pairs.height} pairs, {frames[-1].height} structures, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
        del pairs, rows
    s = pl.concat(frames)
    s = s.with_columns(label_truth(s, truth, a.workers))
    s.write_parquet(a.work / f"coupled{a.suffix}_{i:02d}.parquet")
    print(f"{s.height} structures, {int(s['is_true'].sum())} true, {time.perf_counter() - t0:.0f} s")


def coupled(work: Path, suffix: str) -> pl.DataFrame:
    return pl.scan_parquet(sorted(work.glob(f"coupled{suffix}_*.parquet"))).collect()


PAIR_ORDER = "target_attested_both_rel"  # chosen on the eval's recall at fixed budgets (budget.json): declared


def budgeted(pairs: pl.DataFrame, budget: int) -> pl.DataFrame:
    """Each query's `budget` best pairs by the truth-free order `PAIR_ORDER` (`orderings`)."""
    order = orderings()[PAIR_ORDER]
    keys = [f"_k{i}" for i in range(len(order))]
    return (pairs.with_columns(*(e.alias(k) for k, (e, _) in zip(keys, order, strict=True)))
            .sort(["qid", *keys, "e_unit", "n_unit"], descending=[False, *(d for _, d in order), False, False])
            .group_by("qid", maintain_order=True).head(budget).drop(keys))


# ------------------------------------------------------------------------------------------------ budget
BUDGETS = (250, 500, 1000, 2000, 5000, 10000, 20000)


def orderings() -> dict[str, list[tuple[pl.Expr, bool]]]:
    """Truth-free pair orders within a query (expression, descending), most promising first."""
    peaks = pl.col("e_peaks") + pl.col("n_peaks")
    both = ((pl.col("e_peaks") > 0) & (pl.col("n_peaks") > 0)).cast(pl.Int8)
    attested = pl.col("e_attested").cast(pl.Int8) + pl.col("n_attested").cast(pl.Int8)
    min_s, max_s = pl.min_horizontal("e_support", "n_support"), pl.max_horizontal("e_support", "n_support")
    return {
        "target_peaks_support": [(pl.col("target"), False), (peaks, True), (min_s, True), (attested, True), (max_s, True)],
        "target_both_peaks_rel": [(pl.col("target"), False), (both, True), (peaks, True), (pl.col("peak_rel"), True),
                                  (min_s, True)],
        "both_peaks_rel_target": [(both, True), (peaks, True), (pl.col("peak_rel"), True), (pl.col("target"), False),
                                  (min_s, True)],
        "target_attested_both_rel": [(pl.col("target"), False), (attested, True), (both, True), (peaks, True),
                                     (pl.col("peak_rel"), True), (min_s, True)],
    }


def budget(a) -> None:
    """Rank of each truth's best pair under each truth-free order (`orderings`), shard by shard, and recall at the
    pair budgets `BUDGETS` per cell: what a per-query budget keeps."""
    tc = (pl.read_parquet(a.work / "truth_cuts.parquet").drop_nulls(["e_unit", "n_unit"])
          .select("qid", "e_unit", "n_unit").unique().with_columns(truth=pl.lit(True)))
    ranks = []
    for f, lo in ((f, lo) for f in sorted((a.work / "pairs").glob("pairs_*.parquet")) for lo in range(0, 2750, 100)):
        pairs = pl.scan_parquet(f).filter(pl.col("qid").is_between(lo, lo + 99)).collect()  # bounded memory
        for name, order in orderings().items():
            r = (pairs.with_columns(*(e.alias(f"_k{i}") for i, (e, _) in enumerate(order)))
                 .sort(["qid", *(f"_k{i}" for i in range(len(order))), "e_unit", "n_unit"],
                       descending=[False, *(d for _, d in order), False, False])
                 .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
                 .join(tc, on=["qid", "e_unit", "n_unit"]).group_by("qid").agg(pl.col("rank").min()))
            ranks.append(r.with_columns(order=pl.lit(name)))
        print(f"{f.name} queries {lo}+: {pairs.height} pairs", flush=True)
        del pairs
    r = pl.concat(ranks)
    q = eval_truths().select("qid", "pool", "cls")
    admit = _admit_module()
    q = q.join(admit.no_route_e180(), on="qid", how="left")
    cells = pl.concat([q, q.filter(pl.col("no_route").fill_null(False)).with_columns(cls=pl.lit("C3 no-route 264"))])
    out = []
    for name in orderings():
        j = cells.join(r.filter(pl.col("order") == name).select("qid", "rank"), on="qid", how="left")
        out.append(j.group_by("pool", "cls").agg(pl.len().alias("n"), *(
            (pl.col("rank") <= b).fill_null(False).mean().alias(f"@{b}") for b in BUDGETS),
            pl.col("rank").is_not_null().mean().alias("@all")).with_columns(order=pl.lit(name)))
    t = pl.concat(out).sort("pool", "cls", "order")
    r.write_parquet(a.work / "budget_ranks.parquet")
    (a.work / "budget.json").write_text(json.dumps(t.to_dicts(), indent=1) + "\n")
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=250, float_precision=3):
        print(t)


# ------------------------------------------------------------------------------------------------ rows
POOL_KEYS = ["qid", "ik14"]


def reference_fps(qids: list[int], refs: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """(qid per reference, packed Morgan fingerprints) of each query's top `refs` unguided stage-1 candidates, the
    references W1's guided generation chose its seeds by (`casmi.generate.guided.reference_smiles`)."""
    from casmi.chem import morgan_fingerprints
    from casmi.generate.guided import reference_smiles

    u = ROOT / "data/eval_v2"
    frames = []
    for lo in range(0, len(qids), 250):
        sel = pl.col("qid").is_in(qids[lo:lo + 250])
        frames.append(reference_smiles(pl.scan_parquet(u / "pool.parquet").filter(sel),
                                       pl.scan_parquet(u / "ranked_v3_frag_hn_nosid.parquet").filter(sel), refs))
    r = pl.concat(frames)
    return r["qid"].to_numpy(), morgan_fingerprints(r["smiles"].to_list(), workers)


def rows(a) -> None:
    """The coupled structures not already in the guided pool, as pool rows of W1's guided encoding (see
    `scripts/parts_coupling/admit.py`): guided, no edit kind, guided_sim the structure's max Morgan Tanimoto to the
    query's top-5 unguided stage-1 candidates, guided_routes its coupling routes, database flags false, priors 0."""
    from casmi.chem import morgan_fingerprints, tanimoto

    out_dir = a.work / "admit"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = coupled(a.work, a.suffix)
    pool = pl.scan_parquet(E / "pool.parquet")
    inpool = (pool.select(*POOL_KEYS, pl.col("is_true").alias("is_true_pool"))
              .join(s.lazy().select(POOL_KEYS), on=POOL_KEYS, how="semi").collect())
    qmass = pool.group_by("qid").agg(pl.col("query_mass").first()).collect()
    new = (s.join(inpool, on=POOL_KEYS, how="anti").join(qmass, on="qid")
           .with_columns(ppm=(pl.col("mono") - pl.col("query_mass")) / pl.col("query_mass") * 1e6).sort(POOL_KEYS))
    assert new["ppm"].abs().max() <= 10, "a coupled structure outside the pool's mass window"
    rq, rfp = reference_fps(new["qid"].unique().sort().to_list(), 5, a.workers)
    fp = morgan_fingerprints(new["smiles"].to_list(), a.workers)
    nq = new["qid"].to_numpy()
    sim = np.zeros(new.height, np.float32)
    for q in np.unique(nq):
        m = nq == q
        r = rq == q
        if r.any():
            sim[m] = tanimoto(fp[m], rfp[r]).max(1)
    schema = pl.read_parquet_schema(E / "pool.parquet")
    fill = {"in_pubchem": False, "in_coconut": False, "in_lotus": False, "in_library": False, "pc_n_cids": 0,
            "pc_literature": 0.0, "pc_patents": 0.0, "pc_synonyms": 0, "pc_sids": 0, "n_routes": 0,
            "generated": False, "guided": True, "guided_seed_literature": 0.0}
    out = new.select(*POOL_KEYS, "smiles", "formula", "mono", "is_true", "query_mass",
                     pl.col("routes").alias("guided_routes")).with_columns(guided_sim=pl.Series(sim))
    out = out.with_columns(*(pl.lit(fill.get(c), dtype=dt).alias(c) for c, dt in schema.items() if c not in out.columns)
                           ).select([pl.col(c).cast(dt) for c, dt in schema.items()])
    out.write_parquet(out_dir / "new_rows.parquet")
    new.select(*POOL_KEYS, "kind", "target", "peaks", "peak_rel", "min_support", "max_support", "attested", "routes",
               "is_true").write_parquet(out_dir / "new_rows_meta.parquet")
    q = eval_truths()
    per = (out.group_by("qid").agg(pl.len().alias("new_rows"), pl.col("is_true").any().alias("new_truth"))
           .join(q.select("qid", "pool", "cls"), on="qid"))
    summary = {
        "coupled_structures": s.height, "already_in_pool": inpool.height,
        "already_in_pool_true": int(inpool["is_true_pool"].sum()),
        "label_disagreement_in_pool": int(s.join(inpool, on=POOL_KEYS).filter(
            pl.col("is_true") != pl.col("is_true_pool")).height),
        "new_rows": out.height, "new_true_rows": int(out["is_true"].sum()),
        "guided_sim_quantiles": [float(np.quantile(sim, x)) for x in (.05, .25, .5, .75, .95)] if len(sim) else [],
        "cells": q.join(per, on="qid", how="left").group_by("pool", "cls").agg(
            pl.len().alias("n"), pl.col("new_truth").fill_null(False).sum().alias("new_truth"),
            pl.col("new_rows").fill_null(0).mean().alias("mean_new_rows")).sort("pool", "cls").to_dicts()}
    (out_dir / "rows.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------------------ recall
def _admit_module():
    """`scripts/parts_coupling/admit.py`, for its cell definitions (unreached_v1, no_route_e180)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("parts_admit", ROOT / "scripts/parts_coupling/admit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recall(a) -> None:
    q = eval_truths()
    t = pl.read_parquet(a.work / "targets.parquet").select("qid", "truth_formula_rank")
    tc = pl.read_parquet(a.work / "truth_cuts.parquet")
    w = pl.read_parquet(a.work / "withheld.parquet")
    index = cp.PartsIndex.load(a.work / "index")
    j = cp.Joiner(index)
    # The truth's own sites still available after withholding (`Joiner.available`).
    cuts = {qid: g.select("e_unit", "n_unit").rows() for (qid,), g in tc.group_by("qid")}
    withheld_src = dict(w.iter_rows())
    avail = []
    for qid, units in cuts.items():
        ok = j.available(*j.counts(np.asarray(withheld_src.get(qid) or [], np.int64)))
        avail += [(qid, e is not None and n is not None and bool(ok[e] and ok[n])) for e, n in units]
    parts_ok = (pl.DataFrame(avail, schema={"qid": pl.UInt32, "parts": pl.Boolean}, orient="row")
                .group_by("qid").agg(pl.col("parts").any()))
    stats = pl.scan_parquet(sorted((a.work / "pairs").glob("stats_*.parquet"))).collect()
    per_q = coupled(a.work, a.suffix).group_by("qid").agg(
        pl.len().alias("structures"), pl.col("is_true").any().alias("product"))
    r = (q.join(t, on="qid").join(tc.select("qid").unique().with_columns(cut=pl.lit(True)), on="qid", how="left")
         .join(parts_ok, on="qid", how="left").join(stats, on="qid", how="left").join(per_q, on="qid", how="left")
         .with_columns(pl.col("cut", "parts", "truth_formula", "truth_peaks", "truth_attested", "product").fill_null(False),
                       pl.col("structures").fill_null(0)))
    r.write_parquet(a.work / f"recall{a.suffix}.parquet")
    admit = _admit_module()
    sub = r.join(admit.unreached_v1(), on="qid", how="left").join(admit.no_route_e180(), on="qid", how="left")
    r = pl.concat([
        r, sub.filter(pl.col("unreached_v1") & (pl.col("cls") == "C3")).with_columns(cls=pl.lit("C3 unreached_v1")),
        sub.filter(pl.col("no_route").fill_null(False)).with_columns(cls=pl.lit("C3 no-route 264"))],
        how="diagonal_relaxed")
    cells = r.group_by("pool", "cls").agg(
        pl.len().alias("n"), pl.col("cut").mean(), pl.col("parts").mean(), pl.col("truth_formula").mean().alias("formula"),
        pl.col("truth_peaks").mean().alias("peaks"), pl.col("truth_attested").mean().alias("attested"),
        pl.col("product").mean(), pl.col("pairs_formula").median().alias("pairs_formula_med"),
        pl.col("pairs_peaks").median().alias("pairs_peaks_med"), pl.col("pairs_peaks").quantile(0.9).alias("pairs_peaks_p90"),
        pl.col("structures").median().alias("structures_med"), pl.col("structures").quantile(0.9).alias("structures_p90"),
    ).sort("pool", "cls")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print(cells)
    (a.work / f"recall{a.suffix}.json").write_text(json.dumps(cells.to_dicts(), indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("targets", "withheld", "truth", "pairs", "budget", "products", "rows", "recall"):
        s = sp.add_parser(name)
        s.add_argument("--work", type=Path, default=WORK)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--k", type=int, default=3, help="target formulas per query")
        s.add_argument("--shard", default="0/1")
        s.add_argument("--budget", type=int, default=0, help="products: pairs per query (0: all)")
        s.add_argument("--suffix", default="")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"targets": targets, "withheld": withheld, "truth": truth, "pairs": pairs, "products": products,
     "rows": rows, "recall": recall, "budget": budget}[a.cmd](a)


if __name__ == "__main__":
    main()
