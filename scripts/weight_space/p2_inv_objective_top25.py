"""Phase-2 inv_objective, red-team follow-ups on the eval pools (CPU; no model execution).

Parts (env `P2_PARTS`, comma-separated; default all):
  comp   per query, the competitors MRR@25 sees: those scoring above the truth, limited to the top 25 by score.
         Their same-formula share and, among same-formula ones, provenance shares, each against the query's own
         pool base rate (all non-truth candidates; same-formula non-truth candidates), averaged over queries
         with bootstrap CIs. Membership of those competitors in what training could show as a negative: the
         table row is usable (has a graph) and its metric key is not a held-out structure's (`MoleculeData.ok`,
         no negative_exclusions manifest in either run); mined rows also need a trained (non-held-out) owner.
  combo  MRR@25 of inv + a * xe for a grid of a, one rank convention (above + 0.5 * tied + 1, as the ranks part
         of `p2_inv_objective_pool.py`), with paired bootstrap CIs of each a against a = 1 and against xe alone.
  tau    e180 temperature NLL past the earlier grid edge (all e180 truth-present queries).
  truthleak  eval truths whose key training could show as a negative (same mask as comp), by pool and class.

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_inv_objective_top25
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import polars as pl

from casmi.inverse.data import key_hash
from scripts.weight_space.inverse_common import ROOT, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
SCORES = {"m8": ROOT / "data/tmp/w2_p1_20261022/scores/inv_v3_mined8x_g.parquet",
          "frag": ROOT / "data/eval_v2g/scores/inv_v3_frag.parquet"}
PARTS = os.environ.get("P2_PARTS", "comp,combo,tau").split(",")
POOLS = ("np", "e180", "pub")
PROVS = ("db", "gen", "guided")
NBOOT = 2000
CACHE = ROOT / "data/cache/rdkit-2026.03.3"


def load() -> pl.DataFrame:
    cols = ["qid", "ik14", "formula", "is_true", "in_pubchem", "in_coconut", "in_lotus", "in_library", "generated",
            "guided"]
    p = pl.read_parquet(ROOT / "data/eval_v2g/pool.parquet", columns=cols).with_row_index("row")
    for tag, path in SCORES.items():
        s = pl.read_parquet(path, columns=["qid", "ik14", "inv_mean", "xe_mean"])
        assert (s["qid"] == p["qid"]).all() and (s["ik14"] == p["ik14"]).all()
        p = p.with_columns(s["inv_mean"].alias(f"{tag}_inv"), s["xe_mean"].alias(f"{tag}_xe"))
        del s
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["pool"]).with_row_index("qid")
    db = pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus") | pl.col("in_library")
    p = p.with_columns(pl.when(db).then(pl.lit("db")).when(pl.col("generated")).then(pl.lit("gen"))
                       .when(pl.col("guided")).then(pl.lit("guided")).otherwise(pl.lit("other")).alias("prov"))
    tf = p.filter(pl.col("is_true")).group_by("qid").agg(pl.col("formula").first().alias("t_formula"))
    p = (p.join(tf, on="qid", how="inner").join(q.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid")
         .with_columns((pl.col("formula") == pl.col("t_formula")).alias("sf"))
         .drop("t_formula", "in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided")
         .sort("qid", "row"))
    return p


def boot_mean(x: np.ndarray, rng: np.random.Generator) -> list[float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    b = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))]


def trainable_keys() -> dict[str, np.ndarray]:
    """Metric-key hashes that training could show as negatives, per table (`MoleculeData.ok`), as sorted arrays."""
    held = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    arr = {}
    for name in ("structures", "decoys", "mined"):
        (d,) = list((CACHE).glob(f"table_arrays_*/{name}.parquet.*"))
        arr[name] = {k: np.load(d / f"{k}.npy") for k in ("hash", "atoms")}
    s = arr["structures"]
    held_hashes = np.unique(s["hash"][held])
    out = {}
    for name in ("decoys", "mined"):
        ok = (arr[name]["atoms"] > 0) & ~np.isin(arr[name]["hash"], held_hashes)
        if name == "mined":
            owner = pl.read_parquet(ROOT / "data/decoys/mined.parquet", columns=["mol_id"])["mol_id"].to_numpy()
            trained_owner = np.ones(len(s["hash"]), bool)
            trained_owner[held] = False
            trained_owner &= s["atoms"] > 0
            ok &= trained_owner[owner]
        out[name] = np.unique(arr[name]["hash"][ok])
        out[name + "_raw"] = np.unique(arr[name]["hash"])
        log(f"{name}: {ok.mean():.3f} of rows trainable, {len(out[name])} keys")
    out["held"] = held_hashes
    return out


def part_comp(p: pl.DataFrame, res: dict, rng: np.random.Generator) -> None:
    comp = ~pl.col("is_true")
    base = (p.filter(comp).group_by("qid")
            .agg(pl.first("pool"), pl.col("sf").mean().alias("base_sf"),
                 *[((pl.col("prov") == pv) & pl.col("sf")).sum().alias(f"n_sf_{pv}") for pv in PROVS],
                 pl.col("sf").sum().alias("n_sf"))
            .with_columns(*[(pl.col(f"n_sf_{pv}") / pl.col("n_sf")).alias(f"base_{pv}") for pv in PROVS])
            .sort("qid"))
    keys = trainable_keys()
    out, per_q_all = {}, []
    for m in SCORES:
        for h in ("inv", "xe"):
            k = f"{m}_{h}"
            ts = p.filter(pl.col("is_true")).group_by("qid").agg(pl.col(k).max().alias("ts"))
            top = (p.join(ts, on="qid").filter(comp & (pl.col(k) > pl.col("ts")))
                   .sort(["qid", k], descending=[False, True]).group_by("qid", maintain_order=True).head(25))
            agg = top.group_by("qid").agg(
                pl.len().alias("n_a"), pl.col("sf").mean().alias("a_sf"),
                *[(((pl.col("prov") == pv) & pl.col("sf")).sum() / pl.col("sf").sum()).alias(f"a_{pv}")
                  for pv in PROVS])
            d = base.join(agg, on="qid", how="left").with_columns(pl.col("n_a").fill_null(0))
            r = {}
            for pool in POOLS:
                dd = d.filter((pl.col("pool") == pool) & (pl.col("n_a") > 0))
                row = {"n_queries_with_above": dd.height,
                       "a_sf": boot_mean(dd["a_sf"].to_numpy(), rng),
                       "base_sf_same_queries": boot_mean(dd["base_sf"].to_numpy(), rng),
                       "base_sf_median_all": float(d.filter(pl.col("pool") == pool)["base_sf"].median()),
                       "a_sf_minus_base": boot_mean((dd["a_sf"] - dd["base_sf"]).to_numpy(), rng)}
                ds = dd.filter(pl.col("a_db").is_not_null() & (pl.col("n_sf") > 0))
                for pv in PROVS:
                    row[f"a_{pv}_in_sf"] = boot_mean(ds[f"a_{pv}"].to_numpy(), rng)
                    row[f"base_{pv}_in_sf"] = boot_mean(ds[f"base_{pv}"].to_numpy(), rng)
                    row[f"a_minus_base_{pv}"] = boot_mean((ds[f"a_{pv}"] - ds[f"base_{pv}"]).to_numpy(), rng)
                r[pool] = row
            # Membership of these competitors in what training could show (DB rows only can be in a table).
            hs = np.array([key_hash(x) for x in top["ik14"].to_list()], np.int64)
            mem = {}
            for name in ("decoys", "mined", "decoys_raw", "mined_raw", "held"):
                top = top.with_columns(pl.Series(f"in_{name}", np.isin(hs, keys[name])))
            for pool in POOLS:
                for pv in PROVS:
                    dd = top.filter((pl.col("pool") == pool) & (pl.col("prov") == pv))
                    mem[f"{pool}|{pv}"] = {"n": dd.height, **{f"in_{n}": float(dd[f"in_{n}"].mean()) if dd.height else None
                                                              for n in ("decoys", "mined", "decoys_raw", "mined_raw", "held")}}
                dd = top.filter(pl.col("pool") == pool)
                # Share of a query's top-25 competitors that training could ever have shown (decoys, or mined for m8).
                trainable = pl.col("in_decoys") | (pl.col("in_mined") if m == "m8" else pl.lit(False))
                mem[f"{pool}|any_trainable"] = float(dd.select(trainable.mean()).item())
            r["membership"] = mem
            out[k] = r
            per_q_all.append(d.select("qid", *[pl.col(c).alias(f"{c}_{k}") for c in ("n_a", "a_sf", "a_db", "a_gen",
                                                                                      "a_guided")]))
            log(f"comp {k} done")
    tr = p.filter(pl.col("is_true")).select("ik14").unique()
    th = np.array([key_hash(x) for x in tr["ik14"].to_list()], np.int64)
    out["truth_sanity"] = {n: float(np.isin(th, keys[n]).mean()) for n in ("decoys", "mined", "decoys_raw", "held")}
    res["comp"] = out
    pl.concat([base] + [x.drop("qid") for x in per_q_all], how="horizontal").write_parquet(OUT / "top25_per_query.parquet")


def ranks_numpy(s: np.ndarray, is_true: np.ndarray, starts: np.ndarray) -> np.ndarray:
    ts = np.maximum.reduceat(np.where(is_true, s, -np.inf), starts)
    n = np.diff(np.r_[starts, len(s)])
    tr = np.repeat(ts, n)
    above = np.add.reduceat(((s > tr) & ~is_true).astype(np.int64), starts)
    tied = np.add.reduceat(((s == tr) & ~is_true).astype(np.int64), starts)
    return above + 0.5 * tied + 1


def part_combo(p: pl.DataFrame, res: dict, rng: np.random.Generator) -> None:
    qid = p["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    pools = p["pool"].to_numpy()[starts]
    is_true = p["is_true"].to_numpy()
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 1e3, "xe"]
    out, perq = {}, {"qid": qid[starts]}
    for m in SCORES:
        inv = p[f"{m}_inv"].to_numpy().astype(np.float64)
        xe = p[f"{m}_xe"].to_numpy().astype(np.float64)
        rr = {}
        for a in grid:
            s = xe if a == "xe" else inv + a * xe
            rk = ranks_numpy(s, is_true, starts)
            rr[str(a)] = np.where(rk <= 25, 1 / rk, 0.0)
            perq[f"{m}_rr_{a}"] = rr[str(a)]
        o = {}
        for pool in POOLS:
            sel = pools == pool
            idx = rng.integers(0, sel.sum(), (NBOOT, sel.sum()))
            row = {}
            for a in grid:
                x = rr[str(a)][sel]
                d1, dx = x - rr["1.0"][sel], x - rr["xe"][sel]
                row[str(a)] = {"mrr25": float(x.mean()),
                               "minus_a1": [float(d1.mean()), *np.quantile(d1[idx].mean(1), [0.05, 0.95]).tolist()],
                               "minus_xe": [float(dx.mean()), *np.quantile(dx[idx].mean(1), [0.05, 0.95]).tolist()]}
            o[pool] = row
        out[m] = o
        log(f"combo {m} done")
    res["combo"] = {"grid": [str(a) for a in grid], "rank_convention": "above + 0.5 tied + 1", "by_model": out}
    pl.DataFrame(perq).write_parquet(OUT / "combo_per_query.parquet")


def part_tau(p: pl.DataFrame, res: dict) -> None:
    from scripts.weight_space.p2_inv_objective_pool import seg_lse
    p = p.filter(pl.col("pool") == "e180")
    qid = p["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    is_true = p["is_true"].to_numpy()
    taus = [0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    out = {"taus": taus, "n_queries": len(starts)}
    for m in SCORES:
        for h in ("inv", "xe", "joint"):
            s = (p[f"{m}_inv"] + p[f"{m}_xe"]).to_numpy() if h == "joint" else p[f"{m}_{h}"].to_numpy()
            s = s.astype(np.float64)
            ts = np.maximum.reduceat(np.where(is_true, s, -np.inf), starts)
            x = np.where(is_true, -np.inf, s)
            nll = [float(np.mean(np.logaddexp(seg_lse(t * x, starts), t * ts) - t * ts)) for t in taus]
            out[f"{m}_{h}"] = {"nll": nll, "tau_opt": taus[int(np.argmin(nll))]}
    res["tau_e180"] = out
    log("tau done")


def part_truthleak(p: pl.DataFrame, res: dict, rng: np.random.Generator) -> None:
    """Eval truths that training could show as negatives: by pool and query class, and their truth ranks."""
    keys = trainable_keys()
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key"])["key"]
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["cls"]).with_row_index("qid")
    tr = (p.filter(pl.col("is_true")).select("qid", "ik14", "pool").unique()
          .join(q.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid"))
    th = np.array([key_hash(x) for x in tr["ik14"].to_list()], np.int64)
    tr = tr.with_columns(pl.Series("t_decoys", np.isin(th, keys["decoys"])), pl.Series("t_mined", np.isin(th, keys["mined"])),
                         pl.Series("t_held", np.isin(th, keys["held"])), pl.col("ik14").is_in(corpus.implode()).alias("t_corpus"))
    per_q = tr.group_by("qid").agg(pl.first("pool"), pl.first("cls"), *[pl.col(c).any() for c in
                                                                         ("t_decoys", "t_mined", "t_held", "t_corpus")])
    rk = pl.read_parquet(OUT / "pool_per_query.parquet", columns=["qid", "rr25_m8_inv", "rr25_frag_inv", "rr25_m8_xe",
                                                                  "rr25_frag_xe"])
    per_q = per_q.join(rk, on="qid")
    out = {"by_pool_cls": per_q.group_by("pool", "cls").agg(
        pl.len(), *[pl.col(c).mean() for c in ("t_decoys", "t_mined", "t_held", "t_corpus")]).sort("pool", "cls").to_dicts()}
    cmp = {}
    for pool in POOLS:
        d = per_q.filter(pl.col("pool") == pool)
        for k in ("rr25_m8_inv", "rr25_frag_inv", "rr25_m8_xe", "rr25_frag_xe"):
            a, b = d.filter(pl.col("t_decoys"))[k].to_numpy(), d.filter(~pl.col("t_decoys"))[k].to_numpy()
            cmp[f"{pool}|{k}"] = {"n_leak": len(a), "leak": boot_mean(a, rng), "clean": boot_mean(b, rng)}
    out["rr_leak_vs_clean"] = cmp
    res["truthleak"] = out
    per_q.write_parquet(OUT / "truthleak_per_query.parquet")
    log("truthleak done")


def main():
    t0 = time.time()
    p = load()
    log(f"loaded {p.height} rows ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(0)
    res = {}
    if "comp" in PARTS:
        part_comp(p, res, rng)
    if "combo" in PARTS:
        part_combo(p, res, rng)
    if "tau" in PARTS:
        part_tau(p, res)
    if "truthleak" in PARTS:
        part_truthleak(p, res, rng)
    (OUT / f"top25_results_{'_'.join(PARTS)}.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
