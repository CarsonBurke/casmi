"""CPU steps of the inverse-domain-remap end-to-end check (frozen W1 tree; run via run.sh, which sets PYTHONPATH).

Base = A3's stored chain (data/tmp/w2_p1_20261022): its inverse table, union forward/peaks/env tables and
stage 1. The arm differs only in the np + e180 rows' inverse scores (rescored under the remap), and in whatever
follows from them (shortlist, rows new to the union, readout and booster refits).

    chain.py stack     inverse table = A3's stored rows for untouched queries + the rescored rows, in pool order
    chain.py parity    rescored-unswapped np rows vs A3's stored rows (rescoring noise)
    chain.py missing   arm shortlist rows absent from A3's union forward table (for the GPU forward job)
    chain.py env       env-prior table = A3's union rows + the missing rows (W1 counts, first-SMILES rule)
    chain.py merge     forward table and peak dump = A3's union + the missing rows' (offsets shifted)
    chain.py poe_table arm Stage-2 shortlist with pool columns, six score tables and the arm's single-fit scores
                       (the a3_short.parquet recipe, gate_novelty.py build)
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
P1 = M / "data/tmp/w2_p1_20261022"
E = M / "data/eval_v2g"
U = M / "data/eval_v2"
D = M / "data/tmp/weight_space_20261108/domain_e2e"
KEYS = ["qid", "ik14"]
POOL = E / "pool.parquet"
# A3 (base)
A_INV, A_FWD, A_PEAKS, A_ENV = (P1 / "scores/inv_v3_mined8x_g.parquet", P1 / "scores/fwd_v2_pk_union.parquet",
                                P1 / "peaks/fwd_v2_union", P1 / "scores/envprior_union.parquet")
A_C_SHORT, A_MISSING = E / "shortlist_v3_frag_nosid_f.parquet", P1 / "fwd_missing_candidates.parquet"
# arm
INV_ARM = D / "scores/inv_remap_g.parquet"
RESCORED = [D / "scores/inv_remap_np.parquet", D / "scores/inv_remap_e180.parquet"]
STAGE1, SHORT = D / "ranked_remap_stage1.parquet", D / "shortlist_remap.parquet"
MISSING, FWD_MISS, PEAKS_MISS = D / "fwd_missing.parquet", D / "scores/fwd_missing.parquet", D / "peaks/fwd_missing"
FWD_U, PEAKS_U, ENV_U = D / "scores/fwd_union.parquet", D / "peaks/fwd_union", D / "scores/env_union.parquet"
READOUT, S2 = D / "scores/readout.parquet", D / "ranked_remap_s2_fit.parquet"
POE_TABLE = D / "poe/remap_short.parquet"


def atomic_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    df.write_parquet(tmp)
    os.replace(tmp, path)


def stack() -> None:
    from casmi.eval.extend import extend
    new = pl.concat([pl.read_parquet(p) for p in RESCORED])
    old = pl.read_parquet(A_INV)
    new = new.select(old.columns).cast(old.schema)
    kept = old.join(new.select(KEYS), on=KEYS, how="anti")
    assert kept.height + new.height == old.height, "rescored rows are not a subset of A3's table"
    out = extend(pl.read_parquet(POOL, columns=KEYS), [kept, new])
    atomic_parquet(out, INV_ARM)
    j = new.join(old, on=KEYS, suffix="_a3")
    stats = {c: {"mean_abs_change": float((j[c] - j[f"{c}_a3"]).abs().mean())} for c in new.columns if c not in KEYS}
    print(f"{INV_ARM}: {out.height} rows ({new.height} rescored, {kept.height} stored)\n" + json.dumps(stats, indent=1))


def parity() -> None:
    new = pl.read_parquet(D / "scores/inv_ctl_np.parquet")
    j = new.join(pl.read_parquet(A_INV), on=KEYS, suffix="_a3")
    assert j.height == new.height
    out = {}
    for c in (c for c in new.columns if c not in KEYS):
        d = (j[c].cast(pl.Float64) - j[f"{c}_a3"].cast(pl.Float64)).abs().to_numpy()
        out[c] = {"median_abs": float(np.median(d)), "p99_abs": float(np.quantile(d, .99)), "max_abs": float(d.max()),
                  "pearson": float(np.corrcoef(j[c].to_numpy(), j[f"{c}_a3"].to_numpy())[0, 1])}
    (D / "checks").mkdir(exist_ok=True)
    (D / "checks/inv_parity_np.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def missing() -> None:
    a = pl.read_parquet(SHORT)
    base = pl.read_parquet(A_FWD, columns=KEYS)
    miss = a.join(base, on=KEYS, how="anti").sort(KEYS)
    atomic_parquet(miss, MISSING)
    stats = {"arm_shortlist_rows": a.height, "a3_union_rows": base.height, "missing_rows": miss.height,
             "missing_queries": miss["qid"].n_unique(), "missing_unique_smiles": miss["smiles"].n_unique()}
    (D / "checks").mkdir(exist_ok=True)
    (D / "checks/union.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def env() -> None:
    from casmi.envprior import EnvCounts, env_scores
    # A3's union env rows were scored over [W1 shortlist; A3 missing]: keep that order, append the new rows.
    prior = [pl.read_parquet(p, columns=["qid", "ik14", "smiles"]) for p in (A_C_SHORT, A_MISSING)]
    miss = pl.read_parquet(MISSING, columns=["qid", "ik14", "smiles"])
    scored = env_scores(pl.concat([*prior, miss]), EnvCounts.load(M / "data/tmp/v10_iso/envprior.npz"), 8)
    stored = pl.read_parquet(A_ENV)
    re = prior[1].select(KEYS).join(scored, on=KEYS, how="left", maintain_order="left")
    old = prior[1].select(KEYS).join(stored, on=KEYS, how="left", maintain_order="left")
    assert re.equals(old), "the env counts do not reproduce A3's union rows"
    out = pl.concat([stored, miss.select(KEYS).join(scored, on=KEYS, how="left", maintain_order="left")]).sort(KEYS)
    assert out.select(KEYS).is_unique().all()
    atomic_parquet(out, ENV_U)
    print(f"{ENV_U}: {out.height} rows ({miss.height} new); A3's missing rows re-derived exactly")


def merge() -> None:
    if pl.read_parquet(MISSING).height == 0:  # nothing new: the arm reads A3's union as is
        shutil.rmtree(PEAKS_U, ignore_errors=True)
        PEAKS_U.symlink_to(A_PEAKS)
        atomic_parquet(pl.read_parquet(A_FWD), FWD_U)
        return
    c_fwd, m_fwd = pl.read_parquet(A_FWD), pl.read_parquet(FWD_MISS)
    miss = pl.read_parquet(MISSING, columns=KEYS)
    assert m_fwd.select(KEYS).sort(KEYS).equals(miss.sort(KEYS)), "the forward job did not score exactly the missing rows"
    fwd = pl.concat([c_fwd, m_fwd.select(c_fwd.columns).cast(c_fwd.schema)]).sort(KEYS)
    assert fwd.select(KEYS).is_unique().all()
    tmp = PEAKS_U.with_name("." + PEAKS_U.name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    assert (A_PEAKS / "max_peaks.txt").read_text() == (PEAKS_MISS / "max_peaks.txt").read_text()
    shutil.copy2(A_PEAKS / "max_peaks.txt", tmp / "max_peaks.txt")
    cq, mq = pl.read_parquet(A_PEAKS / "queries.parquet"), pl.read_parquet(PEAKS_MISS / "queries.parquet")
    cdesc, cw = np.load(A_PEAKS / "desc.npy", mmap_mode="r"), np.load(A_PEAKS / "w.npy", mmap_mode="r")
    mdesc, mw = np.load(PEAKS_MISS / "desc.npy"), np.load(PEAKS_MISS / "w.npy")
    j = mq.join(cq, on="qid", suffix="_c", how="left")
    assert j["peak_off_c"].null_count() == 0, "a missing row's query has no peaks in A3's dump"
    assert (j["n_peaks"] == j["n_peaks_c"]).all(), "query peak counts differ between dumps"
    for o, oc, n in zip(j["peak_off"].to_list(), j["peak_off_c"].to_list(), j["n_peaks"].to_list(), strict=True):
        assert np.array_equal(mdesc[o:o + n], cdesc[oc:oc + n]) and np.array_equal(mw[o:o + n], cw[oc:oc + n]), \
            "query peak descriptors or weights differ between dumps"
    for f in ("queries.parquet", "desc.npy", "w.npy"):
        shutil.copy2(A_PEAKS / f, tmp / f)
    cd = np.load(A_PEAKS / "dens.npy", mmap_mode="r")
    md = np.load(PEAKS_MISS / "dens.npy", mmap_mode="r")
    assert cd.dtype == md.dtype
    out = np.lib.format.open_memmap(tmp / "dens.npy", "w+", cd.dtype, (len(cd) + len(md),))
    out[: len(cd)] = cd
    out[len(cd):] = md
    out.flush()
    del out
    cc, mc = pl.read_parquet(A_PEAKS / "cands.parquet"), pl.read_parquet(PEAKS_MISS / "cands.parquet")
    mc = mc.with_columns(pl.col("peak_off") + len(cd))
    cands = pl.concat([cc, mc.select(cc.columns).cast(cc.schema)]).sort(KEYS)
    assert cands.select(KEYS).equals(fwd.select(KEYS)), "peak layout rows differ from the forward table's"
    cands.write_parquet(tmp / "cands.parquet")
    shutil.rmtree(PEAKS_U, ignore_errors=True)
    os.replace(tmp, PEAKS_U)
    atomic_parquet(fwd, FWD_U)
    print(f"{FWD_U}: {fwd.height} rows ({m_fwd.height} new); {PEAKS_U}: {len(cd) + len(md)} densities")


def poe_table() -> None:
    from casmi.rank import aligned, load_scores, query_folds, read_pool, read_rows, stage2_shortlist
    full, short = stage2_shortlist(POOL, STAGE1, 500)
    rows = np.flatnonzero(short)
    keys = full.select(KEYS)
    del full
    cols = [c for c in pl.read_parquet_schema(POOL) if c not in ("coconut_id", "edit_name", "lib_mol_id")]
    cands = read_pool(POOL, columns=cols, rows=rows)
    for spec in (INV_ARM, U / "scores/library_k.parquet", E / "scores/analogs_k.parquet", FWD_U, READOUT, ENV_U):
        cands = aligned(cands, load_scores(str(spec), keys, rows))
    t = read_rows(S2, [*KEYS, "rank_score", "rank_score_non_np"], rows)
    assert t.select(KEYS).equals(cands.select(KEYS))
    cands = cands.with_columns(t["rank_score"], t["rank_score_non_np"])
    atomic_parquet(cands, POE_TABLE)
    uq = np.unique(cands["qid"].to_numpy())
    fm = pl.read_parquet(M / "data/tmp/repair_top_20261025/gate/fold_map.parquet")
    assert np.array_equal(fm["qid"].to_numpy(), uq) and np.array_equal(fm["fold"].to_numpy(), query_folds(len(uq), 5, 0)), \
        "the arm's shortlist queries/folds differ from A3's fold map"
    print(f"{POE_TABLE}: {cands.height} rows, {len(uq)} queries, {len(cands.columns)} columns; fold map identical")


if __name__ == "__main__":
    {"stack": stack, "parity": parity, "missing": missing, "env": env, "merge": merge, "poe_table": poe_table}[sys.argv[1]]()
