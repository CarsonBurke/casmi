"""Is the served inverse's np gain under a non-timstof token a structure prior or spectrum calibration? (ABLATIONS,
2026-11-22, registered before the read; lead, from the shortcut audit's red team.)

Input: the token rescore (`kaggle_20261122/token/scores.parquet`): W1's v3_frag `inv_mean` on S2o-nbL's shortlist,
every query read under its own, qtof, orbitrap, timstof and unknown tokens.

D(q, c) = inv_mean_qtof - inv_mean_timstof, demeaned within the query (Dt). Structure prior (S): Dt is mostly a
candidate effect a(c), the same for every query and pool, falling with e180-likeness. Calibration (C): Dt depends on
the query's spectrum, so it varies with spectrum statistics (peak count) and does not carry across queries.

Reads:
  1. leave-one-query-out candidate effect: for rows whose ik14 is on two or more lists, the other queries' mean Dt of
     that candidate predicts Dt (R^2, corr), all shared rows, np rows, and only from queries of another pool (another
     instrument, another spectrum regime: the strongest form of "query-independent");
  2. within-query corr(Dt, e180-likeness), by pool; pooled within-query slope;
  3. per query, RR gain (qtof - timstof) and SD of Dt against the query spectra's peak count, by pool; pub jointly on
     log peaks and the truth's e180-likeness;
  4. np RR gain (qtof - own) by the truth's e180-likeness tercile;
  5. counterfactual on np: own + b * e180-likeness(c) (b from the other pools' within-query slope), and own + the
     cross-pool candidate effect where one exists: the share of np's qtof - own gain each recovers.
e180-likeness: LightGBM on Morgan bits, "has a high-res Enveda-180 training spectrum" against other training structures
of v3_frag's split (data/splits), cross-fitted on four formula folds; every candidate is scored by the model that never
saw its formula.
RR@25: 1 / (1 + rows scoring above the best true row) if within 25, else 0 (best of spellings; 0 when no true row
is listed).
usage: token_sides.py OUT_JSON"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_fingerprints
from casmi.studies.prior import FOLDS, fold_of

D = Path("/home/marvin/Documents/repositories/casmi/data")
TOKEN = D / "tmp/kaggle_20261122/token/scores.parquet"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"  # S2o-nbL's rows, the rescore's order
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
N_NEG, CHUNK, BOOT = 80_000, 100_000, 1000
rng = np.random.default_rng(0)


def bits(smiles: list[str]) -> np.ndarray:
    return np.unpackbits(morgan_fingerprints(smiles, 8).view(np.uint8), axis=1)


def rr25(frame: pl.DataFrame, score: str) -> pl.DataFrame:
    best = frame.group_by("qid").agg(t=pl.col(score).filter("is_true").max())
    return (frame.join(best, on="qid").group_by("qid")
            .agg(rank=(pl.col(score) > pl.col("t")).sum() + 1, listed=pl.col("t").is_not_null().first())
            .select("qid", pl.when(pl.col("listed") & (pl.col("rank") <= 25)).then(1 / pl.col("rank"))
                    .otherwise(0.0).alias(score)))


def mean_ci(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    boot = [rng.choice(x, len(x)).mean() for _ in range(BOOT)]
    return {"mean": round(float(x.mean()), 4), "ci90": [round(float(v), 4) for v in np.quantile(boot, [.05, .95])],
            "n": int(len(x))}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    ra, rb = (pl.Series(v[ok]).rank().to_numpy() for v in (a, b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def r2(y: np.ndarray, p: np.ndarray) -> dict:
    return {"r2": round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
            "corr": round(float(np.corrcoef(y, p)[0, 1]), 4), "rows": int(len(y))}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    t = pl.read_parquet(TOKEN, columns=["qid", "ik14", *(f"inv_mean_{d}" for d in ("own", "qtof", "timstof",
                                                                                    "orbitrap", "unknown"))])
    roster = pl.read_parquet(ROSTER)
    pool = pl.read_parquet(POOL, columns=["qid", "ik14", "is_true"])[np.load(POOL_ROW)]
    assert t.select("qid", "ik14").equals(roster.select("qid", "ik14"))
    assert (pool["ik14"] == t["ik14"]).all() and (pool["qid"].cast(pl.UInt32) == t["qid"]).all()
    queries = pl.read_parquet(QUERIES, columns=["qid", "pool"]).with_columns(pl.col("qid").cast(pl.UInt32))
    t = (t.with_columns(roster["smiles"], roster["formula"], pool["is_true"])
         .join(queries, on="qid", how="left", maintain_order="left"))
    assert t["pool"].null_count() == 0

    # e180-likeness probe on v3_frag's training structures
    meta = pl.read_parquet(D / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib", "high_res", "n_peaks"])
    meta = meta.with_row_index("spec")
    excluded_mols = np.load(D / "splits/train_excluded_mols.npy")
    excluded_spectra = np.load(D / "splits/train_excluded_spectra.npy")
    trained = meta.filter(pl.col("high_res") & ~pl.col("mol_id").is_in(excluded_mols.tolist())
                          & ~pl.col("spec").is_in(excluded_spectra.tolist()))
    by_mol = trained.group_by("mol_id").agg(e180=(pl.col("lib") == "enveda-180").any())
    structures = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "smiles", "formula"])
    train = structures.join(by_mol, on="mol_id")
    pos, neg = train.filter("e180"), train.filter(~pl.col("e180"))
    neg = neg[np.sort(rng.choice(neg.height, min(N_NEG, neg.height), replace=False))]
    train = pl.concat([pos, neg])
    formulas = pl.concat([train["formula"], t["formula"]]).unique().sort()
    fold_map = dict(zip(formulas.to_list(), fold_of(np.arange(len(formulas))).tolist()))
    tf = train["formula"].replace_strict(fold_map).to_numpy()
    X, y = bits(train["smiles"].to_list()), train["e180"].to_numpy().astype(np.int8)
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": 8}
    models, oof = [], np.zeros(len(y))
    for k in range(FOLDS):
        m = lgb.train(params, lgb.Dataset(X[tf != k], y[tf != k]), num_boost_round=400)
        oof[tf == k] = m.predict(X[tf == k])
        models.append(m)
    from sklearn.metrics import roc_auc_score
    probe = {"positives": pos.height, "negatives": neg.height, "oof_auc": round(float(roc_auc_score(y, oof)), 4)}
    print("probe", probe, flush=True)
    del X
    cands = t.select("smiles", "formula").unique(maintain_order=True)
    cf = cands["formula"].replace_strict(fold_map).to_numpy()
    logit = np.zeros(cands.height)
    for start in range(0, cands.height, CHUNK):
        sl = slice(start, start + CHUNK)
        Xc, f = bits(cands["smiles"][sl].to_list()), cf[sl]
        part = np.zeros(len(f))
        for k in range(FOLDS):
            if (f == k).any():
                part[f == k] = models[k].predict(Xc[f == k], raw_score=True)
        logit[sl] = part
    t = t.join(cands.with_columns(e=pl.Series(logit)), on=["smiles", "formula"], how="left", maintain_order="left")

    # Dt, the within-query demeaned qtof - timstof delta (and unknown - timstof)
    t = t.with_columns(D=pl.col("inv_mean_qtof") - pl.col("inv_mean_timstof"),
                       Du=pl.col("inv_mean_unknown") - pl.col("inv_mean_timstof"))
    t = t.with_columns((pl.col(c) - pl.col(c).mean().over("qid")).alias(f"{c}t") for c in ("D", "Du"))
    t = t.with_columns(ec=pl.col("e") - pl.col("e").mean().over("qid"))
    report = {"probe": probe, "rows": t.height, "queries": int(t["qid"].n_unique())}

    # 1. leave-one-query-out candidate effect
    shared = t.with_columns(n=pl.col("qid").n_unique().over("ik14"), s=pl.col("Dt").sum().over("ik14"),
                            c=pl.len().over("ik14")).filter(pl.col("n") >= 2)
    shared = shared.with_columns(loo=(pl.col("s") - pl.col("Dt")) / (pl.col("c") - 1))
    read1 = {"all": r2(shared["Dt"].to_numpy(), shared["loo"].to_numpy())}
    npr = shared.filter(pl.col("pool") == "np")
    read1["np"] = r2(npr["Dt"].to_numpy(), npr["loo"].to_numpy())
    for p in ("np", "e180", "pub"):  # only from other pools' queries
        other = t.filter(pl.col("pool") != p).group_by("ik14").agg(a=pl.col("Dt").mean(), k=pl.col("qid").n_unique())
        g = t.filter(pl.col("pool") == p).join(other, on="ik14")
        read1[f"{p}_from_other_pools"] = r2(g["Dt"].to_numpy(), g["a"].to_numpy()) | {
            "share_of_pool_rows": round(g.height / t.filter(pl.col("pool") == p).height, 4)}
    report["1_candidate_effect"] = read1

    # 2. within-query correlation with e180-likeness
    per_q = t.group_by("qid", "pool").agg(r=pl.corr("Dt", "ec"), ru=pl.corr("Dut", "ec"))
    read2 = {}
    for p in ("np", "e180", "pub"):
        g, rows = per_q.filter(pl.col("pool") == p), t.filter(pl.col("pool") == p)
        read2[p] = {"corr_qtof": mean_ci(g["r"].to_numpy()), "corr_unknown": mean_ci(g["ru"].to_numpy()),
                    "slope_qtof": round(float((rows["Dt"] * rows["ec"]).sum() / (rows["ec"] ** 2).sum()), 4),
                    "sd_Dt": round(float(rows["Dt"].std()), 4), "sd_e": round(float(rows["ec"].std()), 4)}
    report["2_e180_likeness"] = read2

    # per query: RRs, peak count, the truth's e180-likeness
    rr = rr25(t, "inv_mean_own")
    for s in ("inv_mean_qtof", "inv_mean_timstof"):
        rr = rr.join(rr25(t, s), on="qid")
    spectra = pl.read_parquet(D / "splits/queries.parquet", columns=["spectra"]).with_row_index("qid")
    peaks = (spectra.with_columns(pl.col("qid").cast(pl.UInt32)).explode("spectra")
             .join(meta.select(pl.col("spec").cast(pl.Int64), "n_peaks"), left_on="spectra", right_on="spec")
             .group_by("qid").agg(peaks=pl.col("n_peaks").mean()))
    truth = t.filter("is_true").group_by("qid").agg(truth_e=pl.col("e").mean())
    q = (rr.join(peaks, on="qid", how="left").join(truth, on="qid", how="left")
         .join(t.group_by("qid", "pool").agg(sd=pl.col("Dt").std()), on="qid"))
    q = q.with_columns(gain=pl.col("inv_mean_qtof") - pl.col("inv_mean_timstof"),
                       gain_own=pl.col("inv_mean_qtof") - pl.col("inv_mean_own"))
    report["rr25"] = {p: {s: round(float(g[s].mean()), 4) for s in ("inv_mean_own", "inv_mean_qtof",
                                                                    "inv_mean_timstof")}
                      for (p,), g in q.group_by("pool")}

    # 3. calibration: does the spectrum's peak count track the effect?
    read3 = {}
    for (p,), g in q.group_by("pool"):
        pk, gain, sd = (g[c].to_numpy().astype(float) for c in ("peaks", "gain", "sd"))
        read3[p] = {"spearman_gain_peaks": spearman(gain, pk), "spearman_sd_peaks": spearman(sd, pk),
                    "spearman_gain_truth_e": spearman(gain, g["truth_e"].to_numpy().astype(float)),
                    "peaks_median": float(np.nanmedian(pk))}
        ok = ~np.isnan(pk) & ~np.isnan(g["truth_e"].to_numpy().astype(float))
        A = np.column_stack([np.ones(ok.sum()), np.log(pk[ok]), g["truth_e"].to_numpy()[ok]])
        A_std = (A[:, 1:] - A[:, 1:].mean(0)) / A[:, 1:].std(0)
        coef = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), A_std]), gain[ok], rcond=None)[0]
        read3[p]["gain_on_std_logpeaks_and_truth_e"] = [round(float(c), 4) for c in coef[1:]]
        # a peak-count split: the effect in each half at the pool's median
        lo = g.filter(pl.col("peaks") <= np.nanmedian(pk))["gain"].to_numpy()
        hi = g.filter(pl.col("peaks") > np.nanmedian(pk))["gain"].to_numpy()
        read3[p]["gain_sparse_half"], read3[p]["gain_dense_half"] = mean_ci(lo), mean_ci(hi)
    report["3_peaks"] = read3

    # 4. np gain by truth e180-likeness tercile
    nq = q.filter(pl.col("pool") == "np")
    cuts = np.nanquantile(nq["truth_e"].to_numpy().astype(float), [1 / 3, 2 / 3])
    nq = nq.with_columns(tercile=pl.when(pl.col("truth_e") <= cuts[0]).then(pl.lit("low"))
                         .when(pl.col("truth_e") <= cuts[1]).then(pl.lit("mid")).otherwise(pl.lit("high")))
    report["4_np_gain_by_truth_e"] = {k: mean_ci(nq.filter(pl.col("tercile") == k)["gain_own"].to_numpy())
                                      for k in ("low", "mid", "high")}
    report["4_np_gain_by_truth_e"]["cuts"] = [round(float(c), 4) for c in cuts]

    # 5. counterfactuals on np: how much of the gain the query-independent part alone recovers
    others = t.filter(pl.col("pool") != "np")
    b = float((others["Dt"] * others["ec"]).sum() / (others["ec"] ** 2).sum())
    effect = others.group_by("ik14").agg(a=pl.col("Dt").mean())
    npt = (t.filter(pl.col("pool") == "np").join(effect, on="ik14", how="left", maintain_order="left")
           .with_columns(cf_e=pl.col("inv_mean_own") + b * pl.col("e"),
                         cf_a=pl.col("inv_mean_own") + pl.col("a").fill_null(0.0)))
    base = rr25(npt, "inv_mean_own").join(rr25(npt, "inv_mean_qtof"), on="qid")
    base = base.join(rr25(npt, "cf_e"), on="qid").join(rr25(npt, "cf_a"), on="qid")
    total = base["inv_mean_qtof"] - base["inv_mean_own"]
    report["5_counterfactual_np"] = {
        "b_from_other_pools": round(b, 4), "gain_qtof": mean_ci(total.to_numpy()),
        "gain_structure_only_e": mean_ci((base["cf_e"] - base["inv_mean_own"]).to_numpy()),
        "gain_cross_pool_candidate_effect": mean_ci((base["cf_a"] - base["inv_mean_own"]).to_numpy()),
        "rows_with_cross_pool_effect": round(float(npt["a"].is_not_null().mean()), 4)}
    for k in ("gain_structure_only_e", "gain_cross_pool_candidate_effect"):
        report["5_counterfactual_np"][k.replace("gain_", "share_")] = round(
            report["5_counterfactual_np"][k]["mean"] / report["5_counterfactual_np"]["gain_qtof"]["mean"], 4)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print(usage.process(), flush=True)
