from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.crossfit import ROOT, judge, roster

RUNS = ROOT / "runs/crossfit"
ARMS = ("likelihood", "train_mix", "np78", "np50")
MIXTURES = {"absent39_np78": (0.39, 0.78), "absent39_np50": (0.39, 0.50), "absent39_np20": (0.39, 0.20), "absent20_np78": (0.20, 0.78), "absent20_np20": (0.20, 0.20)}
COVARIATES = ("mass", "scans", "adducts", "protonated", "peaks", "spread")


def covariates(spectra: pl.DataFrame, by: str) -> pl.DataFrame:
    parsed = {a: parse_adduct(a) for a in spectra["adduct"].unique().to_list()}
    neutral = pl.struct("adduct", "precursor_mz").map_elements(lambda r: parsed[r["adduct"]].neutral_mass(r["precursor_mz"]), return_dtype=pl.Float64)
    return spectra.with_columns(neutral=neutral).group_by(by).agg(
        mass=pl.col("neutral").median(), scans=pl.len().cast(pl.Float64), adducts=pl.col("adduct").n_unique().cast(pl.Float64),
        protonated=(pl.col("adduct") == "[M+H]+").mean(), peaks=pl.col("n_peaks").mean(),
        spread=((pl.col("neutral").max() - pl.col("neutral").min()) / pl.col("neutral").median() * 1e6).clip(0, 20))


def test_likeness(table: pl.DataFrame) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict

    test = covariates(pl.read_parquet(ROOT / "data/test/spectra.parquet").drop("mz", "intensity"), "mol_id")
    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet").with_row_index("scan").select(pl.col("scan").cast(pl.UInt32), "adduct", "precursor_mz", "n_peaks")
    ours = covariates(table.select("bag", "scans").explode("scans").join(meta, left_on="scans", right_on="scan"), "bag")
    ours = table.select("bag").join(ours, on="bag", how="left")
    x = np.r_[ours.select(COVARIATES).to_numpy(), test.select(COVARIATES).to_numpy()]
    y = np.r_[np.zeros(ours.height), np.ones(test.height)]
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=0)
    p = cross_val_predict(model, x, y, cv=5, method="predict_proba")[: ours.height, 1].clip(1e-4, 1 - 1e-4)
    return p / (1 - p)


def weighted(clusters: np.ndarray, weight: np.ndarray, rr: dict[str, np.ndarray], draws: int = 4096) -> dict:
    _, group = np.unique(clusters, return_inverse=True)
    n = int(group.max()) + 1
    counts = np.vstack([np.ones(n), np.random.default_rng(judge.SEED).multinomial(n, np.full(n, 1 / n), size=draws)]).astype(np.float64)
    out = {}
    for name, value in rr.items():
        by = np.zeros((n, 2))
        np.add.at(by, group, np.c_[weight * value, weight])
        s = counts @ by
        mean = s[:, 0] / s[:, 1]
        out[name] = [float(mean[0]), *np.quantile(mean[1:], [0.025, 0.975]).tolist()]
    return out


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(np.r_[positive, negative])
    return float((r[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scorer_v1")
    args = ap.parse_args()
    paths = sorted((RUNS / args.run).glob("fold*/oof.parquet"))
    oof = pl.concat([pl.read_parquet(p) for p in paths])
    table = roster.load()
    table = table.with_columns(roster.cell(table)).join(oof, on="bag", how="inner").sort("bag")
    cells, clusters = table["cell"].to_numpy(), table["cluster"].to_numpy()
    listed = table["listed"].to_numpy()
    rr = {a: judge.rr_of(table[f"better_{a}"].to_numpy(), table[f"tied_{a}"].to_numpy(), listed) for a in ARMS}
    extra = {a: judge.rr_of(table[f"better_{a}"].to_numpy(), table[f"tied_{a}"].to_numpy(), np.ones(len(listed), bool)) for a in ARMS}
    declared = {"absent|np|timstof": {a: 0.0 for a in ARMS}}
    mixtures = {k: judge.mixture(*v) for k, v in MIXTURES.items()}
    report = judge.headline(clusters, cells, rr, mixtures, declared, contrasts=(("np78", "likelihood"), ("train_mix", "likelihood")))
    report["folds"] = [p.parent.name for p in paths]
    report["listed_share"] = {r["cell"]: [r["len"], r["listed"]] for r in table.group_by("cell").agg(pl.len(), pl.col("listed").mean()).sort("cell").to_dicts()}
    unlisted = ~listed
    report["truth_as_extra_row"] = judge.headline(clusters[unlisted], cells[unlisted], {a: v[unlisted] for a, v in extra.items()}, {})["cells"]
    held = table.filter(pl.col("withheld_better_likelihood").is_not_null())
    held_rr = {a: judge.rr_of(held[f"withheld_better_{a}"].to_numpy(), held[f"withheld_tied_{a}"].to_numpy(), np.ones(held.height, bool)) for a in ARMS}
    report["withheld_truth_as_extra_row"] = judge.headline(held["cluster"].to_numpy(), held["cell"].to_numpy(), held_rr, {})["cells"]
    tims = table.filter(pl.col("domain") == "timstof")
    ratio = test_likeness(tims)
    tims_rr = {a: v[(table["domain"] == "timstof").to_numpy()] for a, v in rr.items()}
    absent, natural = tims["absent"].to_numpy(), tims["np"].to_numpy()
    report["test_matched"] = {
        "rr": weighted(tims["cluster"].to_numpy(), ratio, tims_rr), "effective_bags": float(ratio.sum() ** 2 / (ratio ** 2).sum()),
        "absent_share": float((ratio * absent).sum() / ratio.sum()), "np_share": float((ratio * natural).sum() / ratio.sum()),
        "ratio_mean_by_cell": {r["cell"]: r["ratio"] for r in tims.with_columns(ratio=pl.Series(ratio)).group_by("cell").agg(pl.col("ratio").mean()).sort("cell").to_dicts()}}
    null = tims["null_logp"].to_numpy()
    with_null = tims["withheld_null_logp"].to_numpy()
    report["not_listed"] = {
        "auc_genuine_absent_vs_present": auc(null[absent], null[~absent]),
        "auc_withheld_vs_plain_present": auc(with_null[~absent], null[~absent]),
        "auc_withheld_np_vs_plain_np": auc(with_null[~absent & natural], null[~absent & natural]) if (~absent & natural).any() else None,
        "mean_p_genuine_absent": float(np.exp(null[absent]).mean()), "mean_p_present": float(np.exp(null[~absent]).mean()),
        "mean_p_withheld": float(np.exp(with_null[~absent]).mean())}
    (RUNS / args.run / "headline.json").write_text(json.dumps(report, indent=1) + "\n")
    with pl.Config(tbl_rows=60, fmt_str_lengths=40, tbl_width_chars=220):
        print(judge.table(report))
    for key in ("listed_share", "truth_as_extra_row", "withheld_truth_as_extra_row", "test_matched", "not_listed", "contrasts"):
        print(key, json.dumps(report[key]))
