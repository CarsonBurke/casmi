from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.core.eval.report import TRAIN_POOLS, prior_score
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, fame, folds, panel
from casmi.pipeline.rank import query_folds

RUN = panel.RUNS / "eval_literature"
QUERIES = ROOT / "data/splits/queries.parquet"
RANKERS = {
    "stage 1": ("data/eval_v2/ranked_v3_frag_hn_nosid.parquet", "data/eval_v2/pool.parquet"),
    "guided": ("data/eval_v2g/ranked_v3_frag_hn_nosid.parquet", "data/eval_v2g/pool.parquet"),
    "stage 2": ("data/eval_v2g/ranked_v3frag_g_s2.parquet", "data/eval_v2g/pool.parquet"),
}
OLD_FOLDS = 5
NEAR = (0.0, 0.4, 0.55, 0.65, 0.8, 1.0001)
SEED = 20261212
DRAWS = 2000


def expected_rr(better: np.ndarray, tied: np.ndarray, listed: np.ndarray) -> np.ndarray:
    gain = np.r_[0.0, np.cumsum(np.r_[1.0 / np.arange(1, MAX_RANK + 1), np.zeros(1)])]
    lo = np.minimum(better, MAX_RANK)
    hi = np.minimum(better + tied + 1, MAX_RANK)
    return np.where(listed, (gain[hi] - gain[lo]) / (tied + 1), 0.0)


def places(path: str, score: pl.Expr, name: str, n: int) -> pl.DataFrame:
    lf = pl.scan_parquet(ROOT / path).select("qid", "is_true", s=score.cast(pl.Float64).fill_nan(None).fill_null(-float("inf")))
    truth = lf.filter("is_true").group_by("qid").agg(t=pl.col("s").max())
    got = (lf.join(truth, on="qid").group_by("qid").agg(better=(pl.col("s") > pl.col("t")).sum(), tied=((pl.col("s") == pl.col("t")) & ~pl.col("is_true")).sum())
           .collect(engine="streaming"))
    full = pl.DataFrame({"qid": np.arange(n, dtype=np.uint32)}).join(got, on="qid", how="left")
    listed = full["better"].is_not_null().to_numpy()
    rr = expected_rr(full["better"].fill_null(0).to_numpy().astype(np.int64), full["tied"].fill_null(0).to_numpy().astype(np.int64), listed)
    return pl.DataFrame({"qid": full["qid"], name: rr, f"{name}_listed": listed, f"{name}_better": full["better"].fill_null(0), f"{name}_tied": full["tied"].fill_null(0)})


def tanimoto(bits: np.ndarray) -> np.ndarray:
    x = np.unpackbits(np.ascontiguousarray(bits).view(np.uint8), axis=1).astype(np.float32)
    both = x @ x.T
    count = x.sum(1)
    return both / np.maximum(count[:, None] + count[None, :] - both, 1.0)


def boot(value: np.ndarray, cluster: np.ndarray, rng: np.random.Generator) -> list[float]:
    if not len(value):
        return [float("nan")] * 3
    ids, inverse = np.unique(cluster, return_inverse=True)
    num, den = np.bincount(inverse, value), np.bincount(inverse).astype(np.float64)
    pick = rng.integers(0, len(ids), (DRAWS, len(ids)))
    draws = num[pick].sum(1) / den[pick].sum(1)
    return [float(value.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def row(g: pl.DataFrame, rng: np.random.Generator) -> dict:
    c = g["cluster"].to_numpy()
    out = {"queries": g.height, "clusters": int(g["cluster"].n_unique()), "truth_in_pool": float(g["ranker_listed"].mean()) if g.height else float("nan")}
    for name in ("ranker", "ranker_non_np", "prior", "np_first"):
        out[name] = boot(g[name].to_numpy(), c, rng)
    out["excess_over_prior"] = boot((g["ranker"] - g["prior"]).to_numpy(), c, rng)
    out["excess_over_np_first"] = boot((g["ranker"] - g["np_first"]).to_numpy(), c, rng)
    return out


def gap(g: pl.DataFrame, flag: str, strata: list[str], rng: np.random.Generator) -> dict:
    g = g.with_columns(excess=pl.col("ranker") - pl.col("prior"), stratum=pl.concat_str(strata, separator="|"))
    sizes = g.group_by("stratum").agg(a=pl.col(flag).sum(), b=(~pl.col(flag)).sum()).filter((pl.col("a") > 0) & (pl.col("b") > 0))
    g = g.join(sizes, on="stratum")
    out = {"leaked": int(g[flag].sum()), "unleaked": int((~g[flag]).sum()), "strata": sizes.height}
    if not sizes.height:
        return out
    ids, inverse = np.unique(g["cluster"].to_numpy(), return_inverse=True)
    stratum = np.unique(g["stratum"].to_numpy(), return_inverse=True)[1]
    k = int(stratum.max()) + 1
    leak = g[flag].to_numpy()

    def stat(v: np.ndarray, w: np.ndarray) -> float:
        la, lb = np.bincount(stratum, w * leak, k), np.bincount(stratum, w * ~leak, k)
        ok = (la > 0) & (lb > 0)
        d = np.bincount(stratum, w * leak * v, k)[ok] / la[ok] - np.bincount(stratum, w * ~leak * v, k)[ok] / lb[ok]
        return float((d * la[ok]).sum() / la[ok].sum()) if ok.any() else float("nan")

    weights = [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse].astype(np.float64) for _ in range(DRAWS)]
    for name in ("ranker", "prior", "excess"):
        v = g[name].to_numpy()
        draws = np.array([stat(v, w) for w in weights])
        out[name] = [stat(v, np.ones(len(v))), float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))]
    return out


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    queries = pl.read_parquet(QUERIES).with_row_index("qid").cast({"qid": pl.UInt32, "mol_id": pl.UInt32})
    n = queries.height
    assert queries["mol_id"].n_unique() == n
    split = folds.load().sort("mol_id")
    queries = fame.labelled(queries.join(split.select(pl.col("mol_id").cast(pl.UInt32), "family", "cluster", pl.col("fold").alias("s2_fold"), "buffer"), on="mol_id", how="left")).sort("qid")
    assert queries["cluster"].null_count() == 0
    sim = tanimoto(np.asarray(folds.relations()["bits"])[queries["mol_id"].to_numpy()])
    np.fill_diagonal(sim, 0.0)
    family, cluster = queries["family"].to_numpy(), queries["cluster"].to_numpy()
    same_family, same_cluster = family[:, None] == family[None, :], cluster[:, None] == cluster[None, :]
    np.fill_diagonal(same_family, False)
    np.fill_diagonal(same_cluster, False)
    member = pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)
    report: dict = {"queries": n, "definitions": {
        "prior": "log1p literature + log1p patents + .5 log1p synonyms on the same pool",
        "np_first": "COCONUT or LOTUS members first, prior inside each group",
        "rr": "expected reciprocal place among the pool's ik14 rows, zero past 25 or when the truth is not in the pool",
        "literature": "largest PubChem literature count over the structure database rows of the molecule's metric key and training aliases; C3 truths carry none inside the pool by construction",
        "leak": "another fitted query (np or pub pool, truth in the pool) outside the query's own random fold shares the s2 cluster or sits at Tanimoto >= .65",
        "interval": "bootstrap over s2 clusters, unweighted queries"}, "rankers": {}}
    frames = {}
    for name, (ranked, pool) in RANKERS.items():
        uq = pl.scan_parquet(ROOT / ranked).select(pl.col("qid").unique().sort()).collect(engine="streaming")["qid"].to_numpy()
        old = np.full(n, -1)
        old[uq] = query_folds(len(uq), OLD_FOLDS, 0)
        parts = [places(ranked, pl.col("rank_score"), "ranker", n), places(ranked, pl.col("rank_score_non_np"), "ranker_non_np", n),
                 places(pool, prior_score(), "prior", n), places(pool, member.cast(pl.Float64) * 1e6 + prior_score(), "np_first", n)]
        pool_lit = pl.scan_parquet(ROOT / pool).filter("is_true").group_by("qid").agg(pool_literature=pl.col("pc_literature").max().fill_null(0)).collect(engine="streaming")
        f = queries.select("qid", "mol_id", "pool", "cls", "cluster", "family", "s2_fold", "literature", "lit_bin")
        for p in parts:
            f = f.join(p, on="qid", how="left")
        f = f.join(pool_lit, on="qid", how="left").sort("qid")
        mismatch = int((f["ranker_listed"] != f["prior_listed"]).sum())
        assert mismatch <= 1, mismatch
        fitted = (f["pool"].is_in(list(TRAIN_POOLS)) & f["ranker_listed"]).to_numpy()
        fit_for = fitted[None, :] & (old[:, None] != old[None, :])
        nearest = np.where(fit_for, sim, 0.0).max(1)
        f = f.with_columns(old_fold=pl.Series(old), fitted=pl.Series(fitted),
                           leak_family=pl.Series((fit_for & same_family).any(1)), leak_cluster=pl.Series((fit_for & same_cluster).any(1)),
                           nearest_fit_query=pl.Series(nearest))
        f = f.with_columns(leak=pl.col("leak_cluster") | (pl.col("nearest_fit_query") >= 0.65),
                           near_bin=pl.col("nearest_fit_query").cut(list(NEAR[1:-1]), left_closed=True).cast(pl.String))
        f.write_parquet(RUN / f"{name.replace(' ', '_')}.parquet")
        frames[name] = f
        both = f.filter(pl.col("pool_literature").is_not_null() & (pl.col("cls") != "C3"))
        out: dict = {"queries_in_table": len(uq), "fitted_queries": int(fitted.sum()), "truth_marked_in_pool_only": mismatch,
                     "pool_literature_same_bin_outside_c3": float((pl.Series(fame.label(both["pool_literature"].to_numpy())) == both["lit_bin"]).mean()),
                     "tables": {}, "gap": {}}
        scopes = [("all", f), *((p, f.filter(pl.col("pool") == p)) for p in ("np", "pub", "e180")), ("np C2+C3", f.filter((pl.col("pool") == "np") & (pl.col("cls") != "C1")))]
        for scope, g in scopes:
            cuts = {"all": [("all", g)], "class": [(k[0], h) for k, h in g.sort("cls").group_by("cls", maintain_order=True)],
                    "literature": [(b, g.filter(pl.col("lit_bin") == b)) for b in fame.LABELS],
                    "leak": [(str(k[0]), h) for k, h in g.sort("leak").group_by("leak", maintain_order=True)],
                    "leak_family": [(str(k[0]), h) for k, h in g.sort("leak_family").group_by("leak_family", maintain_order=True)],
                    "nearest_fit_query": [(k[0], h) for k, h in g.sort("nearest_fit_query").group_by("near_bin", maintain_order=True)],
                    "class x literature": [(f"{c} | {b}", g.filter((pl.col("cls") == c) & (pl.col("lit_bin") == b))) for c in ("C1", "C2", "C3") for b in fame.LABELS],
                    "literature x leak": [(f"{b} | {flag}", g.filter((pl.col("lit_bin") == b) & (pl.col("leak") == flag))) for b in fame.LABELS for flag in (False, True)]}
            out["tables"][scope] = {cut: {label: row(h, rng) for label, h in items if h.height} for cut, items in cuts.items()}
            strata = ["lit_bin", "cls"] if scope != "all" else ["lit_bin", "cls", "pool"]
            out["gap"][scope] = {flag: gap(g.filter("ranker_listed"), flag, strata, rng) for flag in ("leak", "leak_cluster", "leak_family")}
        report["rankers"][name] = out
    (RUN / "eval_literature.json").write_text(json.dumps(report, indent=1))

    def show(v: list[float]) -> str:
        return f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]"

    for name, out in report["rankers"].items():
        print(f"== {name}: {out['queries_in_table']} queries, {out['fitted_queries']} fitted, literature bins agree {out['pool_literature_same_bin_outside_c3']:.3f}")
        for scope, cuts in out["tables"].items():
            for cut, items in cuts.items():
                for label, r in items.items():
                    print(f"{name} | {scope} | {cut} | {label} | n {r['queries']} cl {r['clusters']} in_pool {r['truth_in_pool']:.2f} | ranker {show(r['ranker'])} nonnp {r['ranker_non_np'][0]:.3f} | prior {show(r['prior'])} | np-first {show(r['np_first'])} | excess {show(r['excess_over_prior'])} | over np-first {show(r['excess_over_np_first'])}")
            for flag, g in out["gap"][scope].items():
                if "ranker" in g:
                    print(f"{name} | {scope} | gap {flag} | leaked {g['leaked']} unleaked {g['unleaked']} strata {g['strata']} | ranker {show(g['ranker'])} | prior {show(g['prior'])} | excess {show(g['excess'])}")
                else:
                    print(f"{name} | {scope} | gap {flag} | no stratum holds both: leaked {g['leaked']} unleaked {g['unleaked']}")


if __name__ == "__main__":
    main()
