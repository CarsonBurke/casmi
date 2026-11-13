"""Where the inverse's gain goes through W1's chain (the lead's follow-up to pre-registration A). Main src, CPU.

    python -m scripts.chain_sf.diagnose flips
        Per weighted (pool, cls) cell of every pair in compare.json: the delta and the share carried by the five
        queries with the largest |weighted contribution| (single-fit refits flip a few heavy queries).
    python -m scripts.chain_sf.diagnose passthrough
        Per query: expected-tie RR@25 of the truth among its same-formula candidates by the raw inverse score
        (v3_frag vs sf_lists_a), by Stage 1 and by Stage 2 (W1 / controls / arm), and the full-list RR at Stages 1
        and 2. Means by pool and cell -> passthrough.json, rows -> passthrough.parquet.
    python -m scripts.chain_sf.diagnose rivals
        Queries (np, pub) whose truth the new inverse ranks better among same-formula candidates while the arm's
        Stage 2 does not improve on the control and the control is below 1: what the arm's Stage 2 puts above the
        truth (up to 5 rows per query), and which evidence favours each such rival over the truth.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import expected_rr
from scripts.chain_sf.compare import D, E, W1_S1, W1_S2, queries

ROOT = Path(__file__).resolve().parents[2]
POOL = E / "pool.parquet"
KEYS = ["qid", "ik14"]
INV_OLD, INV_NEW = E / "scores/inv_v3_frag.parquet", D / "scores/inv_sf_lists_a_g.parquet"
RANKED = {  # name: (file, the full-list rr file compare.py saved for it)
    "s1_w1": (W1_S1, "rr_w1_stage1.npy"), "s1_sf": (D / "sf/ranked_stage1.parquet", "rr_stage1_sf_vs_w1_arm.npy"),
    "s1_ctlj": (D / "ctlj/ranked_stage1.parquet", "rr_stage1_ctlj_vs_w1_arm.npy"),
    "s2_w1": (W1_S2, "rr_w1_stage2.npy"), "s2_ctl": (D / "ctl/ranked_s2.parquet", "rr_s2_ctl_vs_w1_arm.npy"),
    "s2_ctlj": (D / "ctlj/ranked_s2.parquet", "rr_s2_ctlj_vs_w1_arm.npy"),
    "s2_sf": (D / "sf/ranked_s2.parquet", "rr_s2_sf_vs_w1_arm.npy"),
}


def flips() -> None:
    q = queries()
    wh = q["wh"].to_numpy()
    cell = (q["pool"] + "/" + q["cls"]).to_numpy()
    res = {}
    for name in json.loads((D / "compare.json").read_text()):
        d = np.load(D / f"rr_{name}_arm.npy") - np.load(D / f"rr_{name}_ctl.npy")
        out = {}
        for c in np.unique(cell[wh > 0]):
            i = np.flatnonzero((cell == c) & (wh > 0))
            contrib = wh[i] * d[i] / wh[i].sum()
            top = np.argsort(-np.abs(contrib))[:5]
            out[c] = {"n": len(i), "n_eff": float(wh[i].sum() ** 2 / (wh[i] ** 2).sum()), "delta_weighted": float(contrib.sum()),
                      "top5_sum": float(contrib[top].sum()), "rest": float(contrib.sum() - contrib[top].sum()),
                      "top5_qids": q["qid"].to_numpy()[i][top].tolist(),
                      "delta_unweighted": float(d[i].mean()), "queries_changed": int((np.abs(d[i]) > 1e-12).sum())}
        res[name] = out
        print(name)
        for c, v in out.items():
            print(f"  {c:7s} n {v['n']:4d} n_eff {v['n_eff']:6.1f}  weighted {v['delta_weighted']:+.4f}  top5 {v['top5_sum']:+.4f}"
                  f"  rest {v['rest']:+.4f}  unweighted {v['delta_unweighted']:+.4f}")
    (D / "flips.json").write_text(json.dumps(res, indent=1))


def pool_frame(extra: list[str] = ()) -> pl.DataFrame:
    return pl.read_parquet(POOL, columns=[*KEYS, "formula", "is_true", *extra]).with_columns(pl.col("formula").cast(pl.Categorical))


def within_formula_rr(t: pl.DataFrame, col: str, qids: np.ndarray) -> np.ndarray:
    """Expected-tie RR@25 of the best-scored truth row among the non-truth rows of its own formula (0 without a truth
    row). `t` has qid, formula, is_true and `col`."""
    best = (t.filter("is_true").sort(col, descending=True, nulls_last=True)
            .group_by("qid", maintain_order=True).agg(b=pl.col(col).first(), f=pl.col("formula").first()))
    cnt = (t.filter(~pl.col("is_true")).join(best, on="qid").filter(pl.col("formula") == pl.col("f")).group_by("qid")
           .agg(better=(pl.col(col) > pl.col("b")).sum(), tied=(pl.col(col) == pl.col("b")).sum()))
    j = pl.DataFrame({"qid": qids}).join(best, on="qid", how="left").join(cnt, on="qid", how="left")
    rr = expected_rr(j["better"].fill_null(0).to_numpy(), j["tied"].fill_null(0).to_numpy())
    return np.where(j["b"].is_not_null().to_numpy(), rr, 0.0)


def passthrough() -> None:
    q = queries()
    qids = q["qid"].to_numpy()
    base = pool_frame()
    cols = {}
    for tag, path in (("old", INV_OLD), ("new", INV_NEW)):
        for c in ("joint_mean", "inv_mean", "xe_mean"):
            s = pl.read_parquet(path, columns=[*KEYS, c])
            assert s.select(KEYS).equals(base.select(KEYS))
            cols[f"wf_{c}_{tag}"] = within_formula_rr(base.with_columns(s[c]), c, qids)
    for name, (path, rr_file) in RANKED.items():
        if not path.exists():
            continue
        s = pl.read_parquet(path, columns=[*KEYS, "rank_score"])
        assert s.select(KEYS).equals(base.select(KEYS))
        cols[f"wf_{name}"] = within_formula_rr(base.with_columns(s["rank_score"]), "rank_score", qids)
        if (D / rr_file).exists():
            cols[f"rr_{name}"] = np.load(D / rr_file)
    out = q.select("qid", "pool", "cls", "wh").with_columns(pl.Series(k, v) for k, v in cols.items())
    out.write_parquet(D / "passthrough.parquet")
    names = list(cols)
    by = {}
    for label, key in (("pool", pl.col("pool")), ("cell", pl.col("pool") + "/" + pl.col("cls"))):
        g = out.group_by(key.alias("k")).agg(pl.len().alias("n"), *(pl.col(c).mean() for c in names)).sort("k")
        by[label] = {r["k"]: {k: v for k, v in r.items() if k != "k"} for r in g.iter_rows(named=True)}
    (D / "passthrough.json").write_text(json.dumps(by, indent=1))
    for k, r in (by["pool"] | by["cell"]).items():
        print(k, r["n"], {c: round(r[c], 4) for c in names})


def rivals() -> None:
    p = pl.read_parquet(D / "passthrough.parquet").filter(pl.col("pool").is_in(["np", "pub"]))
    ctl = "rr_s2_ctl" if "rr_s2_ctl" in p.columns else "rr_s2_w1"
    up = p.filter(pl.col("wf_joint_mean_new") > pl.col("wf_joint_mean_old") + 1e-9)
    counts = {"queries_np_pub": p.height, "inverse_better_within_formula": up.height,
              "inverse_worse_within_formula": p.filter(pl.col("wf_joint_mean_new") < pl.col("wf_joint_mean_old") - 1e-9).height,
              "control": ctl,
              "of_better: control_at_1": up.filter(pl.col(ctl) >= 1 - 1e-9).height,
              "of_better: stage2_improves": up.filter(pl.col("rr_s2_sf") > pl.col(ctl) + 1e-9).height,
              "of_better: stage2_equal_below_1": up.filter(((pl.col("rr_s2_sf") - pl.col(ctl)).abs() <= 1e-9) & (pl.col(ctl) < 1 - 1e-9)).height,
              "of_better: stage2_worse": up.filter(pl.col("rr_s2_sf") < pl.col(ctl) - 1e-9).height}
    sel = up.filter((pl.col("rr_s2_sf") <= pl.col(ctl) + 1e-9) & (pl.col(ctl) < 1 - 1e-9))
    qsel = sel["qid"].to_list()
    flags = ["generated", "guided", "in_pubchem", "in_coconut", "in_lotus", "in_library"]
    prior = ["pc_synonyms", "pc_literature", "np_likeness", "coconut_organisms"]
    pool = pl.scan_parquet(POOL).select(*KEYS, "formula", "is_true", *flags, *prior).filter(pl.col("qid").is_in(qsel))

    def table(path: Path, columns: list[str], rename: dict | None = None) -> pl.LazyFrame:
        return pl.scan_parquet(path).select(*KEYS, *columns).filter(pl.col("qid").is_in(qsel)).rename(rename or {})

    t = (pool.join(table(D / "sf/ranked_s2.parquet", ["rank_score"], {"rank_score": "s2"}), on=KEYS)
         .join(table(D / "sf/ranked_stage1.parquet", ["rank_score"], {"rank_score": "s1"}), on=KEYS)
         .join(table(INV_NEW, ["joint_mean"], {"joint_mean": "inv_new"}), on=KEYS)
         .join(table(INV_OLD, ["joint_mean"], {"joint_mean": "inv_old"}), on=KEYS)
         .join(table(D / "sf/shortlist.parquet", []).with_columns(short=pl.lit(True)), on=KEYS, how="left")
         .join(table(D / "sf/scores/fwd_union.parquet", ["fwd_ll"]), on=KEYS, how="left")
         .join(table(D / "sf/scores/readout.parquet", ["fwd_readout"]), on=KEYS, how="left")
         .join(table(ROOT / "data/eval_v2/scores/library_k.parquet", ["lib_sim_max"]), on=KEYS, how="left")
         .join(table(E / "scores/analogs_k.parquet", ["ana_max"]), on=KEYS, how="left")
         .with_columns(pl.col("short").fill_null(False)).collect())
    evidence = ["inv_new", "inv_old", "fwd_readout", "fwd_ll", *prior, "lib_sim_max", "ana_max", "s1"]
    truth = (t.filter("is_true").sort("s2", descending=True).group_by("qid", maintain_order=True).first()
             .select("qid", pl.col("formula").alias("t_formula"), pl.col("short").alias("t_short"), pl.col("s2").alias("t_s2"),
                     *(pl.col(c).alias(f"t_{c}") for c in [*evidence, *flags])))
    above = (t.filter(~pl.col("is_true")).join(truth, on="qid").filter(pl.col("s2") > pl.col("t_s2"))
             .sort("qid", "s2", descending=[False, True])
             .with_columns(rank=pl.int_range(pl.len()).over("qid") + 1).filter(pl.col("rank") <= 5))
    fav = {c: (pl.col(c).fill_null(-np.inf) > pl.col(f"t_{c}").fill_null(-np.inf)) for c in evidence}
    above = above.with_columns(same_formula=pl.col("formula") == pl.col("t_formula"),
                               **{f"fav_{c}": e for c, e in fav.items()})
    above = above.with_columns(
        why=pl.when(~pl.col("t_short")).then(pl.lit("truth not shortlisted by Stage 1"))
        .when(pl.col("fav_inv_new") & pl.col("fav_fwd_readout")).then(pl.lit("new inverse and readout both favour the rival"))
        .when(pl.col("fav_inv_new")).then(pl.lit("new inverse favours the rival, readout the truth"))
        .when(pl.col("fav_fwd_readout")).then(pl.lit("readout favours the rival, new inverse the truth"))
        .otherwise(pl.lit("inverse and readout both favour the truth (priors, library, analogs)")))
    above.write_parquet(D / "rivals.parquet")

    def summary(a: pl.DataFrame) -> dict:
        if a.height == 0:
            return {"rows": 0}
        out = {"rows": a.height, "queries": a["qid"].n_unique(), "same_formula": float(a["same_formula"].mean()),
               "rival_flags": {f: float(a[f].mean()) for f in flags}, "truth_flags": {f: float(a[f"t_{f}"].mean()) for f in flags},
               "favours_rival": {c: float(a[f"fav_{c}"].mean()) for c in evidence},
               "why": dict(a.group_by("why").len().sort("len", descending=True).iter_rows())}
        return out

    res = {"counts": counts, "selected_queries": sel.height}
    for pool_name in ("np", "pub"):
        a = above.join(sel.filter(pl.col("pool") == pool_name).select("qid", "cls"), on="qid")
        res[pool_name] = {"top1_rival": summary(a.filter(pl.col("rank") == 1)), "top5_rivals": summary(a),
                          "by_class_top1_why": {c: dict(g.group_by("why").len().sort("len", descending=True).iter_rows())
                                                for (c,), g in a.filter(pl.col("rank") == 1).group_by("cls")}}
    (D / "rivals.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["flips", "passthrough", "rivals"])
    {"flips": flips, "passthrough": passthrough, "rivals": rivals}[ap.parse_args().cmd]()
