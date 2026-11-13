"""CPU steps of `sf_lists_a` through W1's chain (pre-registration A, ABLATIONS.md 2026-11-09). Run via run.sh.

Base = W1's stored chain (data/eval_v2g): its forward table and peak dump, Stage 1 and Stage 2. An arm directory
holds one chain: `sf` (inverse = runs/inverse/sf_lists_a, scored here) or `ctl` (W1's own stored inverse table
pushed through the same refit path).

    chain.py split            guided-pool candidate rows in N contiguous qid chunks of about equal rows (GPU jobs <= 15 min)
    chain.py stack            chunk score tables -> one table in pool order; raw inverse MRR by pool vs stored tables
    chain.py jitter           W1's stored inverse table + re-scoring noise (the `ctlj` arm's input; noise-floor control)
    chain.py missing ARM      ARM's shortlist rows absent from W1's forward table (for the GPU forward job)
    chain.py merge ARM        forward table and peak dump = W1's + the missing rows' (offsets shifted)
    chain.py same ARM         ARM's Stage 1 / shortlist / readout / Stage 2 against W1's stored files, row by row
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi")
E = M / "data/eval_v2g"
D = M / "data/tmp/chain_sf_20261109"
KEYS = ["qid", "ik14"]
POOL = E / "pool.parquet"
CHUNKS = 4
INV_SF = D / "scores/inv_sf_lists_a_g.parquet"
INV_JIT = D / "scores/inv_v3_frag_jitter.parquet"
W_INV, W_FWD, W_PEAKS, W_READOUT = (E / "scores/inv_v3_frag.parquet", E / "scores/fwd_v2_pk.parquet",
                                    E / "peaks/fwd_v2", E / "scores/fwd_v2_readout.parquet")
W_S1, W_S2, W_SHORT = (E / "ranked_v3_frag_hn_nosid.parquet", E / "ranked_v3frag_g_s2.parquet",
                       E / "shortlist_v3_frag_nosid_f.parquet")
A3_INV = M / "data/tmp/w2_p1_20261022/scores/inv_v3_mined8x_g.parquet"


def atomic_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    df.write_parquet(tmp)
    os.replace(tmp, path)


def note(name: str, stats: dict) -> None:
    (D / "checks").mkdir(parents=True, exist_ok=True)
    (D / f"checks/{name}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def split() -> None:
    n = pl.scan_parquet(POOL).group_by("qid").agg(n=pl.len()).sort("qid").collect()
    cum = n["n"].cum_sum().to_numpy()
    part = np.minimum((cum - 1) * CHUNKS // cum[-1], CHUNKS - 1)  # contiguous in qid, about equal rows
    stats = {}
    for k in range(CHUNKS):
        qids = n["qid"].to_numpy()[part == k]
        out = D / f"cands/chunk{k}.parquet"
        df = (pl.scan_parquet(POOL).select("qid", "ik14", "smiles", "formula")
              .filter(pl.col("qid").is_between(int(qids.min()), int(qids.max()))).collect())
        assert df.height == int(n["n"].to_numpy()[part == k].sum())
        atomic_parquet(df, out)
        stats[out.name] = {"rows": df.height, "queries": len(qids), "qid_min": int(qids.min()), "qid_max": int(qids.max())}
    assert sum(s["rows"] for s in stats.values()) == int(cum[-1])
    note("split", stats)


def raw_mrr(table: Path, pool: pl.DataFrame, q: pl.DataFrame) -> dict:
    """Unweighted MRR@25 (midrank) of one raw inverse column over the whole guided pool, by pool."""
    from casmi.eval.report import reciprocal_ranks
    out = {}
    for col in ("inv_mean", "xe_mean", "joint_mean"):
        t = pl.read_parquet(table, columns=[*KEYS, col])
        assert t.select(KEYS).equals(pool.select(KEYS)), f"{table} is not in pool order"
        rr = reciprocal_ranks(pool.select("qid", "is_true").with_columns(t[col]), col)
        j = q.join(rr, on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))
        out[col] = {p: round(v, 4) for p, v in j.group_by("pool").agg(pl.col("rr").mean()).sort("pool").iter_rows()}
    return out


def stack() -> None:
    from casmi.queries import read_queries
    parts = [pl.read_parquet(D / f"scores/inv_chunk{k}.parquet") for k in range(CHUNKS)]
    out = pl.concat(parts)
    ref = pl.read_parquet_schema(W_INV)
    assert dict(out.schema) == dict(ref), f"columns differ from W1's inverse table: {out.schema}"
    pool = pl.read_parquet(POOL, columns=[*KEYS, "is_true"])
    assert out.select(KEYS).equals(pool.select(KEYS)), "the stacked table is not the pool, row for row"
    nonfinite = {c: int((~out[c].is_finite()).sum()) for c in out.columns if c not in KEYS}
    atomic_parquet(out, INV_SF)
    q = read_queries(M / "data/splits/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "pool")
    q = q.join(pool.select("qid").unique(), on="qid", how="semi")
    stats = {"rows": out.height, "nonfinite": nonfinite,
             "raw_mrr_whole_pool_midrank": {name: raw_mrr(t, pool, q) for name, t in
                                            (("sf_lists_a", INV_SF), ("v3_frag (W1)", W_INV), ("v3_mined8x (A3)", A3_INV))}}
    note("stack", stats)


def jitter() -> None:
    """W1's stored v3_frag table with each row's six scores moved by one empirical re-scoring delta: the difference
    between a W1-tree rescoring of 20,000 guided-pool rows (P1 parity sample, mlq stage 01) and their stored values,
    drawn with replacement (seed 0), the six columns of a draw kept together. The inputs of every query then
    differ from W1's by what rescoring the same checkpoint moves them (median |delta| ~1e-3 to 3e-3), nothing else,
    which is what `s2_sensitivity --jitter-from` did for W1's bag on the forward columns."""
    P = M / "data/tmp/w2_p1_20261022/parity"
    stored = pl.read_parquet(W_INV)
    cols = [c for c in stored.columns if c not in KEYS]
    re = pl.read_parquet(P / "inv_sample_v3_frag.parquet").join(stored, on=KEYS, suffix="_w1")
    delta = np.column_stack([(re[c] - re[f"{c}_w1"]).to_numpy() for c in cols]).astype(np.float32)
    delta = delta[np.isfinite(delta).all(1)]
    draw = np.random.default_rng(0).integers(0, len(delta), stored.height)
    out = stored.with_columns((pl.col(c) + pl.Series(delta[draw, i])).alias(c) for i, c in enumerate(cols))
    atomic_parquet(out, INV_JIT)
    note("jitter", {"delta_rows": len(delta), "median_abs_delta": {c: float(np.median(np.abs(delta[:, i]))) for i, c in enumerate(cols)},
                    "sd_delta": {c: float(delta[:, i].std()) for i, c in enumerate(cols)},
                    "sd_stored": {c: float(stored[c].std()) for c in cols}})


def missing(arm: str) -> None:
    a = pl.read_parquet(D / arm / "shortlist.parquet")
    base = pl.read_parquet(W_FWD, columns=KEYS)
    miss = a.join(base, on=KEYS, how="anti").sort(KEYS)
    atomic_parquet(miss, D / arm / "fwd_missing.parquet")
    per_q = a.join(base, on=KEYS, how="semi").group_by("qid").len()["len"]
    note(f"union_{arm}", {"arm_shortlist_rows": a.height, "w1_forward_rows": base.height, "missing_rows": miss.height,
                          "missing_queries": miss["qid"].n_unique(), "missing_unique_smiles": miss["smiles"].n_unique(),
                          "shared_rows_per_query_median": float(per_q.median())})


def merge(arm: str) -> None:
    A = D / arm
    fwd_u, peaks_u, peaks_m = A / "scores/fwd_union.parquet", A / "peaks/fwd_union", A / "peaks/fwd_missing"
    peaks_u.parent.mkdir(parents=True, exist_ok=True)
    miss = pl.read_parquet(A / "fwd_missing.parquet", columns=KEYS)
    if miss.height == 0:  # nothing new: the arm reads W1's tables as they are
        if peaks_u.is_symlink():
            peaks_u.unlink()
        peaks_u.symlink_to(W_PEAKS)
        atomic_parquet(pl.read_parquet(W_FWD), fwd_u)
        print("no missing rows: W1's forward table and peak dump as is")
        return
    c_fwd, m_fwd = pl.read_parquet(W_FWD), pl.read_parquet(A / "scores/fwd_missing.parquet")
    assert m_fwd.select(KEYS).sort(KEYS).equals(miss.sort(KEYS)), "the forward job did not score exactly the missing rows"
    fwd = pl.concat([c_fwd, m_fwd.select(c_fwd.columns).cast(c_fwd.schema)]).sort(KEYS)
    assert fwd.select(KEYS).is_unique().all()
    tmp = peaks_u.with_name("." + peaks_u.name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    assert (W_PEAKS / "max_peaks.txt").read_text() == (peaks_m / "max_peaks.txt").read_text()
    shutil.copy2(W_PEAKS / "max_peaks.txt", tmp / "max_peaks.txt")
    cq, mq = pl.read_parquet(W_PEAKS / "queries.parquet"), pl.read_parquet(peaks_m / "queries.parquet")
    cdesc, cw = np.load(W_PEAKS / "desc.npy", mmap_mode="r"), np.load(W_PEAKS / "w.npy", mmap_mode="r")
    mdesc, mw = np.load(peaks_m / "desc.npy"), np.load(peaks_m / "w.npy")
    j = mq.join(cq, on="qid", suffix="_c", how="left")
    assert j["peak_off_c"].null_count() == 0, "a missing row's query has no peaks in W1's dump"
    assert (j["n_peaks"] == j["n_peaks_c"]).all(), "query peak counts differ between dumps"
    for o, oc, n in zip(j["peak_off"].to_list(), j["peak_off_c"].to_list(), j["n_peaks"].to_list(), strict=True):
        assert np.array_equal(mdesc[o:o + n], cdesc[oc:oc + n]) and np.array_equal(mw[o:o + n], cw[oc:oc + n]), \
            "query peak descriptors or weights differ between dumps"
    for f in ("queries.parquet", "desc.npy", "w.npy"):
        shutil.copy2(W_PEAKS / f, tmp / f)
    cd = np.load(W_PEAKS / "dens.npy", mmap_mode="r")
    md = np.load(peaks_m / "dens.npy", mmap_mode="r")
    assert cd.dtype == md.dtype
    out = np.lib.format.open_memmap(tmp / "dens.npy", "w+", cd.dtype, (len(cd) + len(md),))
    out[: len(cd)] = cd
    out[len(cd):] = md
    out.flush()
    del out
    cc, mc = pl.read_parquet(W_PEAKS / "cands.parquet"), pl.read_parquet(peaks_m / "cands.parquet")
    mc = mc.with_columns(pl.col("peak_off") + len(cd))
    cands = pl.concat([cc, mc.select(cc.columns).cast(cc.schema)]).sort(KEYS)
    assert cands.select(KEYS).equals(fwd.select(KEYS)), "peak layout rows differ from the forward table's"
    cands.write_parquet(tmp / "cands.parquet")
    shutil.rmtree(peaks_u, ignore_errors=True)
    os.replace(tmp, peaks_u)
    atomic_parquet(fwd, fwd_u)
    print(f"{fwd_u}: {fwd.height} rows ({m_fwd.height} new); {peaks_u}: {len(cd) + len(md)} densities")


def same(arm: str) -> None:
    """Row-by-row deviation of the arm's files from W1's stored ones (the refit-only control should equal them up to
    the readout refit's GPU nondeterminism and a constant shift of the Stage-2 lift)."""
    A = D / arm
    out = {}

    def ranked(name: str, mine: Path, stored: Path) -> None:
        if not mine.exists():
            return
        a, b = (pl.read_parquet(p, columns=[*KEYS, "rank_score", "rank_score_non_np"]) for p in (mine, stored))
        assert a.select(KEYS).equals(b.select(KEYS))
        r = {}
        for c in ("rank_score", "rank_score_non_np"):
            d = a[c].to_numpy() - b[c].to_numpy()
            r[c] = {"max_abs_diff": float(np.abs(d).max()), "rows_differing": int((d != 0).sum())}
        out[name] = r

    ranked("stage1", A / "ranked_stage1.parquet", W_S1)
    if (A / "shortlist.parquet").exists():
        a, b = pl.read_parquet(A / "shortlist.parquet", columns=KEYS), pl.read_parquet(W_SHORT, columns=KEYS)
        out["shortlist"] = {"rows": a.height, "rows_w1": b.height, "not_in_w1": a.join(b, on=KEYS, how="anti").height}
    if (A / "scores/readout.parquet").exists():
        j = pl.read_parquet(A / "scores/readout.parquet").join(pl.read_parquet(W_READOUT), on=KEYS, suffix="_w1")
        d = (j["fwd_readout"] - j["fwd_readout_w1"]).abs()
        out["readout"] = {"rows_joined": j.height, "max_abs_diff": float(d.max()), "median_abs_diff": float(d.median()),
                          "pearson": float(np.corrcoef(j["fwd_readout"].to_numpy(), j["fwd_readout_w1"].to_numpy())[0, 1])}
    if (A / "ranked_s2.parquet").exists():
        a, b = (pl.read_parquet(p, columns=[*KEYS, "rank_score"]) for p in (A / "ranked_s2.parquet", W_S2))
        assert a.select(KEYS).equals(b.select(KEYS))
        d = a["rank_score"].to_numpy() - b["rank_score"].to_numpy()
        top = pl.read_parquet(W_SHORT, columns=KEYS).with_columns(short=pl.lit(True))
        short = a.select(KEYS).join(top, on=KEYS, how="left")["short"].fill_null(False).to_numpy()
        out["stage2"] = {"max_abs_diff_all_rows": float(np.abs(d).max()),
                         "shortlist_rows": int(short.sum()),
                         "shortlist_diff_median": float(np.median(d[short])),
                         "shortlist_max_abs_dev_from_median": float(np.abs(d[short] - np.median(d[short])).max()),
                         "non_shortlist_max_abs_diff": float(np.abs(d[~short]).max())}
    note(f"same_{arm}", out)


if __name__ == "__main__":
    {"split": split, "stack": stack, "jitter": jitter, "missing": missing, "merge": merge, "same": same}[sys.argv[1]](*sys.argv[2:])
