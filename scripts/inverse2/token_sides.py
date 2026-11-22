"""Is the served inverse's np gain under a non-timstof token a structure prior or spectrum calibration? (ABLATIONS,
2026-11-22, registered before the read; lead, from the shortcut audit's red team.)

Input: the token rescore (`kaggle_20261122/token/scores.parquet`): W1's v3_frag `inv_mean` on S2o-nbL's shortlist,
every query read under its own, qtof, orbitrap, timstof and unknown tokens.

D(q, c) = inv_mean_qtof - inv_mean_timstof, demeaned within the query (Dt). Structure prior (S): Dt is mostly a
candidate effect a(c), the same for every query and pool, falling with e180-likeness. Calibration (C): Dt depends on
the query's spectrum, so it varies with spectrum statistics (peak count) and does not carry across queries.

Reads (revised after a red team, before any run):
  1. candidate effect: a row's Dt against its candidate's mean Dt over queries of other families (shared candidates
     are mostly same-formula congeners with similar spectra), and over other pools only; ICC(1). A shared component
     is a query-independent shift, whatever its origin; `token_shift.py` measures it directly in embedding space.
  2. within-query association of Dt with e180-likeness and with exact membership (an e180 training structure),
     alone and net of Tanimoto to the truth (a better reading of the spectrum lifts truth-like candidates);
  3. per query with a listed truth: the truth's log-rank change and Dt against the clipped peak count (the model reads
     the top 128), by pool; pub, under one forced token across 8 to 128 clipped peaks, is the natural experiment;
  4. np's qtof - own gain (RR and log rank) by the truth's e180-likeness tercile.
Intervals resample families, as token_read.py does.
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
import scipy.sparse as sp

from casmi import usage
from casmi.chem import MORGAN_BITS, morgan_cache, pack_morgan
from casmi.studies.prior import FOLDS, fold_of

D = Path("/home/marvin/Documents/repositories/casmi/data")
TOKEN = D / "tmp/kaggle_20261122/token/scores.parquet"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"  # S2o-nbL's rows, the rescore's order
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
N_NEG, CHUNK, BOOT = 80_000, 100_000, 1000
rng = np.random.default_rng(0)


class Morgan:
    """Morgan bits of every structure the read touches, read once from the shared cache (AGENTS.md: once per
    structure): CSR rows for LightGBM, packed rows for Tanimoto."""

    def __init__(self, smiles: pl.Series):
        cache = morgan_cache()
        self.rows = cache.rows(smiles, 8)  # aligned with `smiles`
        self.idx, _, self.off = cache.arrays()

    def csr(self, rows: np.ndarray) -> sp.csr_matrix:
        starts, lens = self.off[rows], self.off[rows + 1] - self.off[rows]
        indptr = np.concatenate([[0], np.cumsum(lens)])
        pos = np.arange(int(indptr[-1]), dtype=np.int64) + np.repeat(starts - indptr[:-1], lens)
        indices = np.asarray(self.idx[pos], np.int32)
        return sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(rows), MORGAN_BITS))

    def packed(self, rows: np.ndarray) -> np.ndarray:
        # pack_morgan expands to (rows, MORGAN_BITS) bools: chunked, about 200 MB at a time
        return np.concatenate([pack_morgan(self.idx, self.off, rows[i:i + CHUNK]) for i in range(0, len(rows), CHUNK)])


def rr25(frame: pl.DataFrame, score: str) -> pl.DataFrame:
    best = frame.group_by("qid").agg(t=pl.col(score).filter("is_true").max())
    return (frame.join(best, on="qid").group_by("qid")
            .agg(rank=(pl.col(score) > pl.col("t")).sum() + 1, listed=pl.col("t").is_not_null().first())
            .select("qid", pl.when(pl.col("listed") & (pl.col("rank") <= 25)).then(1 / pl.col("rank"))
                    .otherwise(0.0).alias(score)))


def mean_ci(x: np.ndarray, groups: np.ndarray) -> dict:
    """Mean and 90% interval, resampling families (`groups`), as token_read.py does."""
    ok = ~np.isnan(x)
    x, groups = x[ok], groups[ok]
    _, g = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(g, x), np.bincount(g)
    boot = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(sums), len(sums))
        boot.append(sums[pick].sum() / counts[pick].sum())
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
    cands = t.select("smiles", "formula").unique(maintain_order=True)
    fp = Morgan(pl.concat([train["smiles"], cands["smiles"]]))
    train_rows, cand_rows = fp.rows[:train.height], fp.rows[train.height:]
    X, y = fp.csr(train_rows), train["e180"].to_numpy().astype(np.int8)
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
    cf = cands["formula"].replace_strict(fold_map).to_numpy()
    logit = np.zeros(cands.height)
    for start in range(0, cands.height, CHUNK):
        sl = slice(start, start + CHUNK)
        Xc, f = fp.csr(cand_rows[sl]), cf[sl]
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
    # covariates: e180-likeness, exact membership (an e180 training structure: what the timstof row could have
    # memorised), and Tanimoto to the query's truth (what a better reading of the spectrum lifts)
    e180_keys = structures.filter(pl.col("mol_id").is_in(pos["mol_id"].implode())).select("mol_id")
    e180_keys = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "key"]).join(e180_keys, on="mol_id")
    t = t.with_columns(member=pl.col("ik14").is_in(e180_keys["key"].implode()).cast(pl.Float64))
    fps = fp.packed(cand_rows)
    cand_row = t.join(cands.with_row_index("crow"), on=["smiles", "formula"], how="left", maintain_order="left")["crow"]
    truth_row = (t.with_columns(crow=cand_row).filter("is_true").group_by("qid").agg(trow=pl.col("crow").first()))
    t = t.with_columns(crow=cand_row).join(truth_row, on="qid", how="left", maintain_order="left")
    listed = t["trow"].is_not_null().to_numpy()
    a, b_ = fps[t["crow"].to_numpy()], fps[np.where(listed, t["trow"].fill_null(0).to_numpy(), 0)]
    inter = np.bitwise_count(a & b_).sum(1)
    union = np.bitwise_count(a).sum(1) + np.bitwise_count(b_).sum(1) - inter
    t = t.with_columns(tan=pl.Series(np.where(listed, inter / np.maximum(union, 1), np.nan)))
    del a, b_, fps
    for c in ("e", "member", "tan"):
        t = t.with_columns((pl.col(c) - pl.col(c).mean().over("qid")).alias(f"{c}c"))
    family = pl.read_parquet(QUERIES, columns=["qid", "family"]).with_columns(pl.col("qid").cast(pl.UInt32))
    t = t.join(family, on="qid", how="left", maintain_order="left")
    report = {"probe": probe, "rows": t.height, "queries": int(t["qid"].n_unique()),
              "e180_member_rows": int(t["member"].sum())}

    # 1. candidate effect, leave out every query of the same family (shared candidates are mostly same-formula
    # congeners with similar spectra); ICC(1) of Dt over candidates on two or more families' lists
    fam = t.group_by("ik14", "family").agg(fs=pl.col("Dt").sum(), fc=pl.len())
    tot = fam.group_by("ik14").agg(s=pl.col("fs").sum(), c=pl.col("fc").sum(), nf=pl.len())
    shared = (t.join(fam, on=["ik14", "family"]).join(tot, on="ik14").filter(pl.col("nf") >= 2)
              .with_columns(loo=(pl.col("s") - pl.col("fs")) / (pl.col("c") - pl.col("fc"))))

    def icc(frame: pl.DataFrame) -> float:
        g = frame.group_by("ik14").agg(m=pl.col("Dt").mean(), k=pl.len(), ss=((pl.col("Dt") - pl.col("Dt").mean()) ** 2).sum())
        n, kbar = g.height, frame.height / g.height
        msb = float((g["k"] * (g["m"] - frame["Dt"].mean()) ** 2).sum() / (n - 1))
        msw = float(g["ss"].sum() / (frame.height - n))
        return round((msb - msw) / (msb + (kbar - 1) * msw), 4)

    read1 = {"all": r2(shared["Dt"].to_numpy(), shared["loo"].to_numpy()) | {"icc": icc(shared)}}
    for p in ("np", "e180", "pub"):
        g = shared.filter(pl.col("pool") == p)
        read1[p] = r2(g["Dt"].to_numpy(), g["loo"].to_numpy()) | {
            "share_of_pool_rows": round(g.height / t.filter(pl.col("pool") == p).height, 4)}
        other = t.filter(pl.col("pool") != p).group_by("ik14").agg(a=pl.col("Dt").mean())
        g = t.filter(pl.col("pool") == p).join(other, on="ik14")
        read1[f"{p}_from_other_pools"] = r2(g["Dt"].to_numpy(), g["a"].to_numpy()) | {
            "share_of_pool_rows": round(g.height / t.filter(pl.col("pool") == p).height, 4)}
    report["1_candidate_effect"] = read1

    # 2. within-query association with e180-likeness and membership, alone and net of Tanimoto to the truth
    def within(frame: pl.DataFrame, y: str, xs: list[str]) -> list[float]:
        ok = frame.drop_nulls([y, *xs]).filter(pl.all_horizontal(pl.col(x).is_not_nan() for x in xs))
        X = ok.select(xs).to_numpy()
        X = X / X.std(0)
        return [round(float(v), 4) for v in np.linalg.lstsq(X, ok[y].to_numpy(), rcond=None)[0] / ok[y].std()]

    per_q = t.group_by("qid", "pool", "family").agg(r=pl.corr("Dt", "ec"), ru=pl.corr("Dut", "ec"),
                                                   rm=pl.corr("Dt", "memberc"), rt=pl.corr("Dt", "tanc"))
    read2 = {}
    for p in ("np", "e180", "pub"):
        g, rows = per_q.filter(pl.col("pool") == p), t.filter(pl.col("pool") == p)
        fams = g["family"].to_numpy()
        read2[p] = {"corr_e_qtof": mean_ci(g["r"].to_numpy(), fams), "corr_e_unknown": mean_ci(g["ru"].to_numpy(), fams),
                    "corr_member": mean_ci(g["rm"].to_numpy(), fams), "corr_tan_truth": mean_ci(g["rt"].to_numpy(), fams),
                    "std_slopes_e_member_tan": within(rows, "Dt", ["ec", "memberc", "tanc"]),
                    "member_rows": int(rows["member"].sum())}
    report["2_e180_likeness"] = read2

    # per query (listed truths only: an unlisted truth scores 0 under every token): RRs, the truth's Dt and log
    # rank change, clipped peak count (the model reads the top 128), the truth's e180-likeness
    def ranks(frame: pl.DataFrame, score: str) -> pl.DataFrame:
        best = frame.group_by("qid").agg(tb=pl.col(score).filter("is_true").max())
        return frame.join(best, on="qid").group_by("qid").agg(
            ((pl.col(score) > pl.col("tb")).sum() + 1).alias(f"rank_{score}"))

    rr = rr25(t, "inv_mean_own")
    for sc in ("inv_mean_qtof", "inv_mean_timstof"):
        rr = rr.join(rr25(t, sc), on="qid")
    for sc in ("inv_mean_qtof", "inv_mean_timstof", "inv_mean_own"):
        rr = rr.join(ranks(t, sc), on="qid")
    spectra = pl.read_parquet(D / "splits/queries.parquet", columns=["spectra"]).with_row_index("qid")
    peaks = (spectra.explode("spectra")
             .join(meta.select(pl.col("spec").cast(pl.Int64), "n_peaks"), left_on="spectra", right_on="spec")
             .group_by("qid").agg(peaks=pl.col("n_peaks").clip(upper_bound=128).mean(),
                                  capped=(pl.col("n_peaks") >= 128).mean()))
    truth = t.filter("is_true").group_by("qid").agg(truth_e=pl.col("e").mean(), truth_Dt=pl.col("Dt").max())
    q = (rr.join(peaks, on="qid", how="left").join(truth, on="qid", how="inner")
         .join(t.group_by("qid", "pool", "family").agg(sd=pl.col("Dt").std()), on="qid"))
    q = q.with_columns(gain=pl.col("inv_mean_qtof") - pl.col("inv_mean_timstof"),
                       gain_own=pl.col("inv_mean_qtof") - pl.col("inv_mean_own"),
                       logrank=pl.col("rank_inv_mean_timstof").log() - pl.col("rank_inv_mean_qtof").log(),
                       logrank_own=pl.col("rank_inv_mean_own").log() - pl.col("rank_inv_mean_qtof").log())
    report["rr25_listed"] = {p: {sc: round(float(g[sc].mean()), 4) for sc in ("inv_mean_own", "inv_mean_qtof",
                                                                            "inv_mean_timstof")} | {"n": g.height}
                             for (p,), g in q.group_by("pool")}

    # 3. calibration: does the spectrum's clipped peak count track the effect?
    read3 = {}
    for (p,), g in q.group_by("pool"):
        pk = g["peaks"].to_numpy().astype(float)
        read3[p] = {f"spearman_{y}_peaks": spearman(g[y].to_numpy().astype(float), pk)
                    for y in ("logrank", "truth_Dt", "sd")}
        read3[p] |= {f"spearman_{y}_truth_e": spearman(g[y].to_numpy().astype(float), g["truth_e"].to_numpy().astype(float))
                     for y in ("logrank", "truth_Dt")}
        read3[p] |= {"clipped_peaks_median": float(np.nanmedian(pk)), "share_all_capped": round(float((g["capped"] == 1).mean()), 4)}
        ok = ~np.isnan(pk)
        A = np.column_stack([np.log(pk[ok]), g["truth_e"].to_numpy()[ok]])
        A = (A - A.mean(0)) / A.std(0)
        y = g["logrank"].to_numpy()[ok]
        coef = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), A]), y, rcond=None)[0]
        read3[p]["logrank_on_std_logpeaks_and_truth_e"] = [round(float(c), 4) for c in coef[1:]]
        med = np.nanmedian(pk)
        for half, sel in (("sparse", g["peaks"] <= med), ("dense", g["peaks"] > med)):
            h = g.filter(sel)
            read3[p][f"logrank_{half}_half"] = mean_ci(h["logrank"].to_numpy(), h["family"].to_numpy())
    report["3_peaks"] = read3

    # 4. np gain (qtof - own) by the truth's e180-likeness tercile (listed truths)
    nq = q.filter(pl.col("pool") == "np")
    cuts = np.quantile(nq["truth_e"].to_numpy().astype(float), [1 / 3, 2 / 3])
    nq = nq.with_columns(tercile=pl.when(pl.col("truth_e") <= cuts[0]).then(pl.lit("low"))
                         .when(pl.col("truth_e") <= cuts[1]).then(pl.lit("mid"))
                         .when(pl.col("truth_e").is_not_null()).then(pl.lit("high")))
    report["4_np_gain_by_truth_e"] = {
        k: {"rr": mean_ci(g["gain_own"].to_numpy(), g["family"].to_numpy()),
            "logrank": mean_ci(g["logrank_own"].to_numpy(), g["family"].to_numpy())}
        for k in ("low", "mid", "high") for g in [nq.filter(pl.col("tercile") == k)]}
    report["4_np_gain_by_truth_e"]["cuts"] = [round(float(c), 4) for c in cuts]
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print(usage.process(), flush=True)
