"""Admit coupled rows (`casmi.generate.couple`) into W1's pipeline and rerank: W1's guided stage 1, top-500 shortlist,
forward v2 + fold readouts, W1's stage 2, all out of fold. Runs under the frozen W1 tree, whose features, readouts
and boosters W1's stored scores came from:

    PYTHONPATH=data/tmp/fcp_transfer_v4/w1_source/src python scripts/parts_coupling/admit.py <step> ...

Inputs (`casmi.studies.parts_coupling rows`, main tree): `<work>/admit/new_rows.parquet` (W1 pool schema, truth
labelled), then the W1-tree CLIs score them: inverse v3_frag (GPU) and analogs (CPU), into `<work>/admit/scores/`.

    stage1 --shard I/N   per query chunk: control (W1 as stored; parity asserted) and each arm through W1's guided
                         stage-1 fold boosters (each query by the booster that held it out); keeps every arm's
                         top-500 and its truth rows
    s2prep               shortlist rows without a forward-v2 score -> fwd_missing.parquet (for forward.score --peaks)
    readout              (GPU) fold readouts over each arm's whole shortlist (the readout contrasts a row with its
                         shortlist), from W1's peak dump plus the missing rows' dump
    stage2               W1's stage-2 fold boosters over each arm's shortlist
    report               MRR@25 per cell and headline, each arm against control, paired bootstrap CIs

Arms: `control` (no coupled rows) and the encodings of `ENCODINGS`: coupled rows enter as what W1's boosters know
as a spectrum-guided novel product (guided=1, guided_kind null, guided_sim the product's max Morgan Tanimoto to the
query's top-5 stage-1 candidates, guided_routes its routes, guided_seed_literature 0, database flags false).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data/eval_v2g"
POOL = E / "pool.parquet"
INV = E / "scores/inv_v3_frag.parquet"
LIB = ROOT / "data/eval_v2/scores/library_k.parquet"
ANA = E / "scores/analogs_k.parquet"
S1_STORED = E / "ranked_v3_frag_hn_nosid.parquet"
S1_RANKER = ROOT / "data/models/ranker_v3_frag_hn_nosid_g"
FWD = E / "scores/fwd_v2_pk.parquet"
PEAKS = E / "peaks/fwd_v2"
READOUT_STORED = E / "scores/fwd_v2_readout.parquet"
READOUT_MODEL = ROOT / "data/models/readout_fwd_v2_g.pt"
S2_RANKER = ROOT / "data/models/ranker_v3frag_g_s2"
S2_STORED = E / "ranked_v3frag_g_s2.parquet"
POOL_UNREAD = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}
KEYS = ["qid", "ik14"]
TOP = 500


def paths(work: Path) -> dict[str, Path]:
    a = work / "admit"
    return {"dir": a, "new": a / "new_rows.parquet", "inv": a / "scores/new_inv_v3_frag.parquet",
            "ana": a / "scores/new_analogs_k.parquet", "fwd_missing": a / "fwd_missing.parquet",
            "fwd_new": a / "scores/fwd_v2_pk_missing.parquet", "peaks_new": a / "peaks/fwd_v2_missing"}


def fold_map() -> pl.DataFrame:
    from casmi.rank import query_folds
    uq = pl.scan_parquet(POOL).select(pl.col("qid").unique()).collect()["qid"].sort().to_numpy()
    return pl.DataFrame({"qid": uq, "fold": query_folds(len(uq), 5, 0)}).cast({"qid": pl.UInt32})


def boosters(path: Path):
    import lightgbm as lgb
    return [lgb.Booster(model_file=str(path / f"fold{i}.txt")) for i in range(5)]


def score_oof(cands: pl.DataFrame, bs, folds: pl.DataFrame, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """`fit_oof`'s scoring of `cands` (sorted by qid): each row by the fold booster that held its query out, and
    again with its query's truths cleared of NP-database annotations (`rank_score_non_np`; `casmi.rank.clear_np`)."""
    from casmi.rank import clear_np, feature_blocks, member_truth_queries, np_features
    names = bs[0].feature_name()
    cleared = [n for n in np_features(cands) if n in names]
    q = cands["qid"].to_numpy()
    fold = cands.select("qid").join(folds, on="qid", how="left", maintain_order="left")["fold"].to_numpy()
    member = np.isin(q, member_truth_queries(cands))

    def score(rows: np.ndarray, m: np.ndarray, out: np.ndarray) -> None:
        for f, b in enumerate(bs):
            sel = fold[rows] == f
            if sel.any():
                out[rows[sel]] = b.predict(m[sel], num_threads=threads)

    oof = np.full(len(cands), -np.inf)
    oof_non_np = oof.copy()
    for rows, block, m in feature_blocks(cands, names):
        score(rows, m, oof)
        oof_non_np[rows] = oof[rows]
        changed = clear_np(block, m, member[rows], names, cleared)
        score(rows[changed], m[changed], oof_non_np)
    return oof, oof_non_np


def encode(new: pl.DataFrame, encoding: str) -> pl.DataFrame:
    """`guided`: as `casmi.studies.parts_coupling rows` wrote them (guided_kind null, outside the joint support of
    W1's guided rows, every one of which has a kind); `guided_attach`: kind `attach`, the guided edit that adds a
    group to a seed, the nearest real kind to a coupling."""
    if encoding == "guided":
        return new
    if encoding == "guided_attach":
        return new.with_columns(guided_kind=pl.lit("attach", new.schema["guided_kind"]))
    raise ValueError(encoding)


ENCODINGS = ("guided", "guided_attach")


def chunk_filter(shard: str, folds: pl.DataFrame) -> list[int]:
    i, n = map(int, shard.split("/"))
    q = folds["qid"].to_list()
    size = -(-len(q) // n)
    return q[i * size:(i + 1) * size]


def keep_top(t: pl.DataFrame) -> pl.DataFrame:
    """Rows within their query's top `TOP` by `score` (ordinal rank over the (qid, ik14)-sorted table: W1's
    shortlist, `rank`) or by `score_non_np`, and every true row: all rows any MRR@25 of the table reads."""
    def rank(c: str) -> pl.Expr:
        return pl.col(c).rank("ordinal", descending=True).over("qid").cast(pl.UInt32)

    t = t.sort(KEYS).with_columns(rank=rank("score"), rank_non_np=rank("score_non_np"))
    return t.filter((pl.col("rank") <= TOP) | (pl.col("rank_non_np") <= TOP) | pl.col("is_true")).drop("rank_non_np")


def stage1(a) -> None:
    p = paths(a.work)
    folds = fold_map()
    qids = chunk_filter(a.shard, folds)
    sel = pl.col("qid").is_in(qids)
    bs = boosters(S1_RANKER)
    cols = [c for c in pl.read_parquet_schema(POOL) if c not in POOL_UNREAD]
    t0 = time.perf_counter()
    out = {name: [] for name in ("control", *ENCODINGS)}
    parity = 0.0
    new_all = pl.scan_parquet(p["new"]).filter(sel).select(cols).collect()
    new_all = (new_all.join(pl.scan_parquet(p["inv"]).filter(sel).collect(), on=KEYS, how="left")
               .join(pl.scan_parquet(LIB).head(0).collect(), on=KEYS, how="left")  # no library member: null
               .join(pl.scan_parquet(p["ana"]).filter(sel).collect(), on=KEYS, how="left"))
    assert new_all["joint_mean"].null_count() == 0, "new rows without inverse scores"
    for lo in range(0, len(qids), a.chunk):
        part = qids[lo:lo + a.chunk]
        s = pl.col("qid").is_in(part)
        c = pl.scan_parquet(POOL).filter(s).select(cols)
        for t in (INV, LIB, ANA):
            c = c.join(pl.scan_parquet(t).filter(s), on=KEYS, how="left")
        c = c.collect().sort(KEYS).with_columns(coupled_row=pl.lit(False))
        score, score_nn = score_oof(c, bs, folds, a.threads)
        ref = pl.scan_parquet(S1_STORED).filter(s).select(*KEYS, "rank_score", "rank_score_non_np").collect().sort(KEYS)
        assert ref.select(KEYS).equals(c.select(KEYS))
        parity = max(parity, float(np.abs(score - ref["rank_score"].to_numpy()).max()),
                     float(np.abs(score_nn - ref["rank_score_non_np"].to_numpy()).max()))
        assert parity < 1e-9, f"stage-1 control parity {parity}"
        out["control"].append(keep_top(c.select(*KEYS, "is_true", "coupled_row").with_columns(
            score=pl.Series(score), score_non_np=pl.Series(score_nn))))
        new = new_all.filter(s).with_columns(coupled_row=pl.lit(True))
        for enc in ENCODINGS:
            arm = pl.concat([c, encode(new, enc).select(c.columns)], how="vertical_relaxed").sort(KEYS)
            arm_score, arm_nn = score_oof(arm, bs, folds, a.threads)
            out[enc].append(keep_top(arm.select(*KEYS, "is_true", "coupled_row").with_columns(
                score=pl.Series(arm_score), score_non_np=pl.Series(arm_nn))))
        print(f"queries {lo + len(part)}/{len(qids)}, {time.perf_counter() - t0:.0f} s, parity {parity:.2e}", flush=True)
    d = p["dir"] / "stage1"
    d.mkdir(parents=True, exist_ok=True)
    i = a.shard.split("/")[0]
    for name, frames in out.items():
        pl.concat(frames).write_parquet(d / f"{name}_{int(i):02d}.parquet")


def shortlists(work: Path) -> dict[str, pl.DataFrame]:
    d = paths(work)["dir"] / "stage1"
    arms = sorted({f.stem.rsplit("_", 1)[0] for f in d.glob("*.parquet")})
    return {arm: pl.scan_parquet(sorted(d.glob(f"{arm}_*.parquet"))).collect().sort(KEYS) for arm in arms}


def s2prep(a) -> None:
    p = paths(a.work)
    arms = shortlists(a.work)
    short = pl.concat([t.filter(pl.col("rank") <= TOP).select(KEYS) for t in arms.values()]).unique()
    stored = pl.read_parquet(E / "shortlist_v3_frag_nosid_f.parquet", columns=KEYS)
    ctrl = arms["control"].filter(pl.col("rank") <= TOP).select(KEYS)
    assert ctrl.sort(KEYS).equals(stored.sort(KEYS)), "control shortlist differs from W1's"
    have = pl.read_parquet(FWD, columns=KEYS)
    miss = short.join(have, on=KEYS, how="anti")
    smiles = pl.concat([pl.scan_parquet(POOL).select(*KEYS, "smiles").join(miss.lazy(), on=KEYS, how="semi").collect(),
                        pl.read_parquet(p["new"], columns=[*KEYS, "smiles"]).join(miss, on=KEYS, how="semi")]).unique(KEYS)
    miss = miss.join(smiles, on=KEYS, how="left").sort(KEYS)
    assert miss["smiles"].null_count() == 0
    miss.write_parquet(p["fwd_missing"])
    info = {"shortlist_union": short.height, "fwd_missing": miss.height,
            "coupled_in_shortlist": {k: int(v.filter((pl.col("rank") <= TOP) & pl.col("coupled_row")).height)
                                     for k, v in arms.items()}}
    (p["dir"] / "s2prep.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def merged_peaks(p: dict[str, Path], out: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One peak dump of W1's rows and the missing rows (their query layouts must agree), and the forward table."""
    q_w1 = pl.read_parquet(PEAKS / "queries.parquet")
    q_new = pl.read_parquet(p["peaks_new"] / "queries.parquet")
    j = q_new.join(q_w1, on="qid", suffix="_w1", how="left")
    assert j["peak_off_w1"].null_count() == 0 and (j["n_peaks"] == j["n_peaks_w1"]).all()
    desc_w1, w_w1 = np.load(PEAKS / "desc.npy"), np.load(PEAKS / "w.npy")
    desc_new, w_new = np.load(p["peaks_new"] / "desc.npy"), np.load(p["peaks_new"] / "w.npy")
    for o, ow, n in zip(j["peak_off"].to_list(), j["peak_off_w1"].to_list(), j["n_peaks"].to_list(), strict=True):
        assert np.array_equal(desc_new[o:o + n], desc_w1[ow:ow + n]) and np.array_equal(w_new[o:o + n], w_w1[ow:ow + n])
    d_w1 = np.load(PEAKS / "dens.npy", mmap_mode="r")
    d_new = np.load(p["peaks_new"] / "dens.npy", mmap_mode="r")
    c_w1 = pl.read_parquet(PEAKS / "cands.parquet").drop_nulls(["peak_off", "n_peaks"])
    c_new = pl.read_parquet(p["peaks_new"] / "cands.parquet").drop_nulls(["peak_off", "n_peaks"])
    out.mkdir(parents=True, exist_ok=True)
    total = int(c_w1["n_peaks"].sum() + c_new["n_peaks"].sum())
    dens = np.lib.format.open_memmap(out / "dens.npy", mode="w+", dtype=d_w1.dtype, shape=(total,))
    layout, off = [], 0
    for c, d in ((c_w1, d_w1), (c_new, d_new)):
        o, n = c["peak_off"].to_numpy(), c["n_peaks"].to_numpy()
        src = np.concatenate([np.arange(a, a + b) for a, b in zip(o, n, strict=True)]) if len(o) else np.zeros(0, np.int64)
        dens[off:off + len(src)] = d[src]
        layout.append(c.select(*KEYS, pl.Series("peak_off", off + np.concatenate([[0], np.cumsum(n)[:-1]])), "n_peaks"))
        off += len(src)
    dens.flush()
    np.save(out / "desc.npy", desc_w1)
    np.save(out / "w.npy", w_w1)
    q_w1.write_parquet(out / "queries.parquet")
    lay = pl.concat(layout, how="vertical_relaxed").cast({"peak_off": pl.Int64, "n_peaks": pl.Int64})
    assert lay.select(KEYS).is_unique().all()
    lay.write_parquet(out / "cands.parquet")
    fwd = pl.concat([pl.read_parquet(FWD).select(*KEYS, "fwd_ll", "fwd_explained"),
                     pl.read_parquet(p["fwd_new"]).select(*KEYS, "fwd_ll", "fwd_explained")], how="vertical_relaxed")
    return lay, fwd


def readout(a) -> None:
    import torch

    from casmi.forward import readout as ro
    p = paths(a.work)
    device = torch.device("cuda")
    folds = fold_map()
    tmp = p["dir"] / "peaks/merged"
    _, fwd = merged_peaks(p, tmp)
    fwd.write_parquet(p["dir"] / "scores/fwd_v2_pk_all.parquet")
    models = ro.load_readouts(READOUT_MODEL, device)
    res = {}
    for arm, t in shortlists(a.work).items():
        sh = t.filter(pl.col("rank") <= TOP).select(KEYS).with_columns(is_true=pl.lit(False))
        uq = sh["qid"].unique().sort()
        sh = sh.join(pl.DataFrame({"qid": uq, "q": np.arange(len(uq))}), on="qid")
        cands, scored = ro.peak_rows(sh, fwd, tmp)
        table = ro.PeakTable(tmp, scored, len(uq), device)
        out = torch.full((len(scored),), torch.nan, device=device)
        fq = pl.DataFrame({"qid": uq}).join(folds, on="qid", how="left", maintain_order="left")["fold"].to_numpy()
        with torch.no_grad():
            for f, m in enumerate(models):
                ro.predict([m], table, np.flatnonzero(fq == f), out)
        score = out.cpu().numpy()
        assert not np.isnan(score).any()
        r = cands.select(KEYS).join(scored.select(*KEYS, pl.Series("fwd_readout", score)), on=KEYS, how="left")
        (p["dir"] / "readout").mkdir(parents=True, exist_ok=True)
        r.write_parquet(p["dir"] / f"readout/{arm}.parquet")
        if arm == "control":
            ref = pl.read_parquet(READOUT_STORED)
            jj = r.join(ref, on=KEYS, suffix="_ref", how="full", coalesce=True)
            res["control_parity"] = {
                "rows": jj.height, "max_abs_diff": float((jj["fwd_readout"] - jj["fwd_readout_ref"]).abs().max()),
                "null_mismatch": int((jj["fwd_readout"].is_null() != jj["fwd_readout_ref"].is_null()).sum())}
            print(res, flush=True)
            assert res["control_parity"]["null_mismatch"] == 0 and res["control_parity"]["max_abs_diff"] < 1e-3, res
        del table
        torch.cuda.empty_cache()
    (p["dir"] / "readout/parity.json").write_text(json.dumps(res) + "\n")


def stage2(a) -> None:
    from casmi.rank import above_shortlist
    p = paths(a.work)
    folds = fold_map()
    bs = boosters(S2_RANKER)
    cols = [c for c in pl.read_parquet_schema(POOL) if c not in POOL_UNREAD]
    arms = shortlists(a.work)
    union = pl.concat([t.filter(pl.col("rank") <= TOP).select(KEYS) for t in arms.values()]).unique().sort(KEYS)
    pool = pl.scan_parquet(POOL).select(cols).join(union.lazy(), on=KEYS, how="semi").collect()
    new = pl.read_parquet(p["new"]).select(cols)
    inv = pl.concat([pl.scan_parquet(INV).join(union.lazy(), on=KEYS, how="semi").collect(), pl.read_parquet(p["inv"])],
                    how="vertical_relaxed")
    ana = pl.concat([pl.scan_parquet(ANA).join(union.lazy(), on=KEYS, how="semi").collect(), pl.read_parquet(p["ana"])],
                    how="vertical_relaxed")
    lib = pl.scan_parquet(LIB).join(union.lazy(), on=KEYS, how="semi").collect()
    fwd = pl.read_parquet(p["dir"] / "scores/fwd_v2_pk_all.parquet")
    stored = pl.read_parquet(S2_STORED, columns=[*KEYS, "rank_score"])
    (p["dir"] / "stage2").mkdir(parents=True, exist_ok=True)
    res = {}
    for arm, s1 in arms.items():
        short = s1.filter(pl.col("rank") <= TOP).select(KEYS)
        rows = pool if arm == "control" else pl.concat([pool, encode(new, arm).select(cols)], how="vertical_relaxed")
        c = short.join(rows, on=KEYS, how="left")
        for t in (inv, lib, ana, fwd, pl.read_parquet(p["dir"] / f"readout/{arm}.parquet")):
            c = c.join(t, on=KEYS, how="left")
        c = c.sort(KEYS)
        assert c["joint_mean"].null_count() == 0 and c.height == short.height
        s2, s2_nn = score_oof(c, bs, folds, a.threads)
        out = s1.join(c.select(KEYS).with_columns(s2=pl.Series(s2), s2_non_np=pl.Series(s2_nn)), on=KEYS, how="left")
        short_mask = out["s2"].is_not_null().to_numpy()
        out = out.with_columns(
            final=pl.Series(above_shortlist(out["score"].to_numpy(), short_mask, out["s2"].fill_null(0).to_numpy()[short_mask])),
            final_non_np=pl.Series(above_shortlist(out["score_non_np"].to_numpy(), short_mask,
                                                   out["s2_non_np"].fill_null(0).to_numpy()[short_mask])))
        out.write_parquet(p["dir"] / f"stage2/{arm}.parquet")
        if arm == "control":
            j = c.select(KEYS).with_columns(s2=pl.Series(s2)).join(stored, on=KEYS, how="left")
            d = j.with_columns(a=pl.col("s2") - pl.col("s2").max().over("qid"),
                               b=pl.col("rank_score") - pl.col("rank_score").max().over("qid"))
            res["control_parity_rel"] = float((d["a"] - d["b"]).abs().max())
            print(res, flush=True)
            assert res["control_parity_rel"] < 1e-6, res
    (p["dir"] / "stage2/parity.json").write_text(json.dumps(res) + "\n")


def unreached_v1() -> pl.DataFrame:
    """(qid, unreached_v1): the truth is no row of the first eval pool (`data/eval/pool.parquet`), the probe's
    "unreached" (ABLATIONS 2026-11-09)."""
    hit = pl.scan_parquet(ROOT / "data/eval/pool.parquet").filter("is_true").select("qid").unique().collect()
    return pl.DataFrame({"qid": np.arange(2750, dtype=np.uint32)}).with_columns(
        unreached_v1=~pl.col("qid").is_in(hit["qid"].cast(pl.UInt32).implode()))


def no_route_e180() -> pl.DataFrame:
    """(qid, no_route): e180 C3 truths absent from W1's guided pool with no database predecessor within two
    supported edits (`scripts/e180fix/c3_absence.py`'s 263 + 1: absent from `data/tmp/c3_reach.parquet`, or in
    it without any route), forensics' coverage target of 264."""
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["pool", "cls"]).with_row_index("qid")
    present = pl.scan_parquet(POOL).filter("is_true").select("qid").unique().collect()["qid"]
    r = pl.read_parquet(ROOT / "data/tmp/c3_reach.parquet")
    routed = r.filter(((pl.col("steps") == 1) & pl.col("verified")) | (pl.col("steps") == 2))["qid"].unique()
    t = q.filter((pl.col("pool") == "e180") & (pl.col("cls") == "C3") & ~pl.col("qid").is_in(present.implode())
                 & ~pl.col("qid").cast(r.schema["qid"]).is_in(routed.implode()))
    assert t.height == 264, t.height
    return t.select(pl.col("qid").cast(pl.UInt32), no_route=pl.lit(True))


def report(a) -> None:
    """MRR@25 per cell and the headline (`casmi.eval.report`: 1/midrank, `NON_NP_SHARE` of the cleared-truth rank
    mixed in) per arm against control, paired: per cell a query bootstrap of the mean difference, the headline by
    `casmi.eval.report.bootstrap` (within-cell resampling, the headline's weights)."""
    from casmi.eval.report import bootstrap, reciprocal_ranks
    from casmi.queries import read_queries

    p = paths(a.work)
    queries = read_queries(ROOT / "data/splits/queries.parquet").with_columns(pl.col("qid").cast(pl.UInt32))
    prior_cols = ["pc_literature", "pc_patents", "pc_synonyms"]
    res = {}
    for stage, col in (("stage1", "score"), ("stage2", "final")):
        tabs = shortlists(a.work) if stage == "stage1" else {
            f.stem: pl.read_parquet(f) for f in sorted((p["dir"] / "stage2").glob("*.parquet"))}
        arms = list(tabs)
        union = pl.concat([t.select(*KEYS, "is_true", "coupled_row") for t in tabs.values()]).unique(KEYS)
        for arm, t in tabs.items():
            union = union.join(t.select(*KEYS, pl.col(col).alias(arm), pl.col(f"{col}_non_np").alias(f"{arm}_non_np")),
                               on=KEYS, how="left")
        truths = union.filter("is_true").select(KEYS)
        prior = pl.concat([pl.scan_parquet(POOL).select(*KEYS, *prior_cols).join(truths.lazy(), on=KEYS, how="semi").collect(),
                           pl.read_parquet(p["new"], columns=[*KEYS, *prior_cols]).join(truths, on=KEYS, how="semi")])
        cands = union.join(prior, on=KEYS, how="left").sort(KEYS)
        boot = bootstrap(cands, queries, arms, n=4000)
        per = (queries.select("qid", "pool", "cls").join(unreached_v1(), on="qid", how="left")
               .join(no_route_e180(), on="qid", how="left").with_columns(pl.col("no_route").fill_null(False)))
        for arm in arms:
            per = per.join(reciprocal_ranks(cands, arm).rename({"rr": arm}), on="qid", how="left")
        per = per.with_columns(pl.col(arms).fill_null(0.0))
        per.write_parquet(p["dir"] / f"{stage}_per_query.parquet")
        rng = np.random.default_rng(0)
        cells = [(f"{pool} {cls}", (pl.col("pool") == pool) & (pl.col("cls") == cls))
                 for pool, cls in per.select("pool", "cls").unique().sort("pool", "cls").iter_rows()]
        cells += [("pub C3 unreached_v1", (pl.col("pool") == "pub") & (pl.col("cls") == "C3") & pl.col("unreached_v1")),
                  ("e180 C3 unreached_v1", (pl.col("pool") == "e180") & (pl.col("cls") == "C3") & pl.col("unreached_v1")),
                  ("e180 C3 no-route 264", pl.col("no_route"))]
        out = {"headline": boot.to_dicts(), "cells": {}}
        for name, sel in cells:
            c = per.filter(sel)
            out["cells"][name] = {"n": c.height, "control": float(c["control"].mean())}
            for arm in arms:
                if arm == "control":
                    continue
                d = (c[arm] - c["control"]).to_numpy()
                bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
                out["cells"][name][arm] = {
                    "mrr": float(c[arm].mean()), "delta": float(d.mean()),
                    "ci95": [float(x) for x in np.quantile(bs, [0.025, 0.975])],
                    "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
                    "top25": int((c[arm] > 0).sum()), "top25_control": int((c["control"] > 0).sum())}
        res[stage] = out
    (p["dir"] / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("stage1", "s2prep", "readout", "stage2", "report"))
    ap.add_argument("--work", type=Path, default=ROOT / "data/tmp/parts_20261109")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=60, help="stage1: queries scored together")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    {"stage1": stage1, "s2prep": s2prep, "readout": readout, "stage2": stage2, "report": report}[a.step](a)


if __name__ == "__main__":
    main()
