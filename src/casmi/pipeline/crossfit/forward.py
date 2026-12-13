from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.metric import expected_rr
from casmi.core.spectra import SpectrumStore
from casmi.models.e2s.isomers import IsomerStore
from casmi.pipeline.crossfit import OUT, ROOT, component, entropy, folds, lists, panel, roster

FORWARD = OUT / f"forward_{panel.PANEL.name}"
LISTS = FORWARD / "lists.parquet"
CONTROLS = FORWARD / "controls_per_bag.parquet"
NEIGHBOURS = 10
SCOPES = ("window", "formula", "neighbours")
BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 16.0)
SEED = 20261212


def publish(bags: np.ndarray, out: Path = LISTS, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    source = lists.Lists(np.zeros(1), table)
    c = source.cat
    names = c.manifest["prior"]
    col = {n: names.index(n) for n in ("log1p_pc_literature", "log1p_pc_patents", "log1p_pc_synonyms", "in_coconut", "in_lotus")}
    bags = np.asarray(bags, np.int64)
    scans, _ = source.view(bags, None)
    mass = np.array([np.median(source.neutral[source.judged_scans[b]]) for b in bags.tolist()])
    parts = []
    for part in source.plan(bags, mass, 128, 300_000):
        b = source.batch(bags[part], scans[part], mass[part])
        prior = b.prior.astype(np.float64)
        base = prior[:, col["log1p_pc_literature"]] + prior[:, col["log1p_pc_patents"]] + 0.5 * prior[:, col["log1p_pc_synonyms"]]
        member = (prior[:, col["in_coconut"]] > 0) | (prior[:, col["in_lotus"]] > 0)
        for i, bag in enumerate(b.bag.tolist()):
            at = np.concatenate([np.arange(b.lo[i, 0], b.hi[i, 0]), np.arange(b.lo[i, 1], b.hi[i, 1])])
            at = at[b.valid[at]]
            both = np.bitwise_count(b.fp[at] & b.truth_fp[i]).sum(1)
            either = np.bitwise_count(b.fp[at] | b.truth_fp[i]).sum(1)
            frame = {"bag": np.full(len(at), bag, np.uint32), "row": b.rows[at].astype(np.int64), "is_truth": at == b.target[i],
                     "same_formula": (b.formula[at] == b.truth_formula[i]).all(1), "tanimoto": (both / np.maximum(either, 1)).astype(np.float32),
                     "prior": base[at].astype(np.float32), "np_member": member[at], "ppm": ((b.row_mass[at] / b.mass[i] - 1) * 1e6).astype(np.float32)}
            if b.target[i] < 0:
                frame = {k: np.concatenate([v, np.array([x], v.dtype)]) for (k, v), x in
                         zip(frame.items(), (bag, -1, True, True, 1.0, 0.0, False, (source.true_mass[bag] / b.mass[i] - 1) * 1e6), strict=True)}
            parts.append(pl.DataFrame(frame))
    got = pl.concat(parts)
    store = IsomerStore(unmasked=True)
    stored = got.filter((pl.col("row") >= 0) & (pl.col("row") < c.n))["row"].unique().sort()
    text = pl.DataFrame({"row": stored, "smiles": store.smiles(stored.to_numpy()), "ik14": [k.decode() for k in np.asarray(store.ik14)[stored.to_numpy()].tolist()]})
    ext = c.ext.with_row_index("row").select(pl.col("row").cast(pl.Int64) + c.n, "smiles", "ik14", pl.col("formula").alias("ext_formula"))
    truth = table.select("bag", pl.col("mol_id")).join(
        pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "formula"]), on="mol_id").select(
        "bag", pl.lit(-1, pl.Int64).alias("row"), pl.col("smiles").alias("truth_smiles"), pl.col("formula").alias("truth_formula"))
    got = (got.join(text, on="row", how="left").join(ext, on="row", how="left", suffix="_ext")
           .join(truth.select("bag", "row", "truth_smiles"), on=["bag", "row"], how="left")
           .join(truth.select("bag", "truth_formula"), on="bag", how="left")
           .with_columns(smiles=pl.coalesce("smiles", "smiles_ext", "truth_smiles"), ik14=pl.coalesce("ik14", "ik14_ext"),
                         formula=pl.when("same_formula").then("truth_formula").otherwise("ext_formula"))
           .drop("smiles_ext", "ik14_ext", "truth_smiles", "truth_formula", "ext_formula"))
    need = got.filter(pl.col("formula").is_null() & pl.col("ik14").is_not_null())["ik14"].unique()
    found = pl.scan_parquet(ROOT / "data/db/structures.parquet").select("ik14", pl.col("formula").alias("db_formula")).filter(pl.col("ik14").is_in(need.implode())).collect().unique("ik14")
    got = got.join(found, on="ik14", how="left").with_columns(formula=pl.coalesce("formula", "db_formula")).drop("db_formula")
    got = got.with_columns(extra=pl.col("row") < 0).with_columns(
        neighbour=pl.col("is_truth") | (pl.when(~pl.col("is_truth")).then(pl.col("tanimoto")).rank("ordinal", descending=True).over("bag") <= NEIGHBOURS))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_lists(got, out)
    return got


def write_lists(frame: pl.DataFrame, path: Path) -> None:
    frame.write_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({"fold_generation": folds.generation(), "bags": int(frame["bag"].n_unique()), "rows": frame.height}))


def published(path: Path = LISTS, bags: pl.Series | None = None) -> pl.DataFrame:
    built = json.loads(path.with_suffix(".json").read_text())["fold_generation"]
    if built != folds.generation():
        raise panel.StalePanel(f"{path} was published under fold generation {built!r}, active generation is {folds.generation()!r}")
    frame = pl.scan_parquet(path)
    return (frame if bags is None else frame.filter(pl.col("bag").is_in(bags.implode()))).collect()


def _places(frame: pl.DataFrame, score: str, scope: pl.Expr, name: str) -> pl.DataFrame:
    own = pl.col(score).filter(pl.col("is_truth")).first()
    inside = frame.filter(scope)
    return inside.group_by("bag").agg(
        covered=pl.col(score).is_not_null().all() & pl.col("is_truth").any(), n=pl.len(),
        better=(pl.col(score) > own).sum(), tied=(pl.col(score) == own).sum() - 1).with_columns(scope=pl.lit(name))


def _measures(p: pl.DataFrame) -> pl.DataFrame:
    rr = expected_rr(p["better"].to_numpy().astype(np.int64), np.maximum(p["tied"].to_numpy(), 0).astype(np.int64))
    return p.with_columns(rr=pl.Series(rr), top1=((pl.col("better") == 0) & (pl.col("tied") <= 0)).cast(pl.Float64),
                          percentile=pl.when(pl.col("n") > 1).then(1 - (pl.col("better") + 0.5 * pl.col("tied")) / (pl.col("n") - 1)))


def _scope(name: str) -> pl.Expr:
    return {"window": pl.lit(True), "formula": pl.col("same_formula"), "neighbours": pl.col("neighbour")}[name]


def per_bag(frame: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    scored = frame.join(scores.select("bag", "row", pl.col("score").cast(pl.Float64)), on=["bag", "row"], how="left")
    return pl.concat([_measures(_places(scored, "score", _scope(s), s)) for s in SCOPES]).filter("covered").select("bag", "scope", "n", "rr", "top1", "percentile")


def base_scores(frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {"prior": frame.select("bag", "row", score=pl.col("prior").cast(pl.Float64)),
            "np-first": frame.select("bag", "row", score=100.0 * pl.col("np_member") + pl.col("prior").cast(pl.Float64))}


def _boot(value: np.ndarray, cluster: np.ndarray, draws: int, rng: np.random.Generator) -> list[float]:
    keep = np.isfinite(value)
    value, cluster = value[keep], cluster[keep]
    if not len(value):
        return [float("nan")] * 3
    ids, inverse = np.unique(cluster, return_inverse=True)
    num, den = np.bincount(inverse, value), np.bincount(inverse).astype(np.float64)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    b = num[pick].sum(1) / den[pick].sum(1)
    return [float(value.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def _zscore(x: str) -> pl.Expr:
    spread = pl.col(x).std().over("bag")
    return pl.when(spread > 0).then((pl.col(x) - pl.col(x).mean().over("bag")) / spread).otherwise(0.0)


def conditional(frame: pl.DataFrame, base: str, fold: dict[int, int], scope: str) -> pl.DataFrame:
    inside = frame.filter(_scope(scope)).with_columns(zb=_zscore(base), zf=_zscore("score"))
    per = []
    for beta in BETAS:
        p = _measures(_places(inside.with_columns(mix=pl.col("zb") + beta * pl.col("zf")), "mix", pl.lit(True), scope)).filter("covered")
        per.append(p.select("bag", pl.col("rr").alias(f"b{beta}")))
    wide = per[0]
    for p in per[1:]:
        wide = wide.join(p, on="bag")
    k = np.array([fold[b] for b in wide["bag"].to_list()])
    table = wide.select([f"b{beta}" for beta in BETAS]).to_numpy()
    chosen = np.zeros(len(k), np.int64)
    for f in np.unique(k):
        rest = k != f
        chosen[k == f] = int(np.argmax(table[rest].mean(0))) if rest.any() else 0
    return wide.select("bag").with_columns(base_rr=pl.Series(table[:, 0]), mixed_rr=pl.Series(table[np.arange(len(k)), chosen]),
                                           beta=pl.Series(np.array(BETAS)[chosen])).with_columns(gain=pl.col("mixed_rr") - pl.col("base_rr"))


def judge_forward(arm: component.Component, scores: pl.DataFrame, base: dict[str, pl.DataFrame] | None = None, lists_path: Path = LISTS,
                  table: pl.DataFrame | None = None, draws: int = 2000) -> dict:
    component.check_generation(arm, require=not arm.exposed)
    table = roster.load() if table is None else table
    assert scores.select("bag", "row").is_unique().all()
    frame = published(lists_path).join(scores.select("bag", "row", pl.col("score").cast(pl.Float64)), on=["bag", "row"], how="left")
    frame = frame.with_columns(np_first=100.0 * pl.col("np_member") + pl.col("prior"))
    bases = ["prior", "np_first"]
    for name, extra in (base or {}).items():
        frame = frame.join(extra.select("bag", "row", pl.col("score").cast(pl.Float64).alias(name)), on=["bag", "row"], how="left")
        bases.append(name)
    t = table.with_columns(roster.cell(table))
    info = t.select("bag", "mol_id", "cell", "cluster", "fold")
    near = folds.nearest().sort("mol_id")
    level = component.exposure(arm.trained)
    judged = frame["bag"].unique()
    mols = info.filter(pl.col("bag").is_in(judged.implode()))["mol_id"].to_numpy()
    name = component.column(arm, mols, level)
    fold = dict(zip(info["bag"].to_list(), info["fold"].to_list(), strict=True))
    rows = [_measures(_places(frame, "score", _scope(s), s)) for s in SCOPES]
    rows += [_measures(_places(frame, b, _scope(s), f"{b}_alone_{s}")) for b in bases for s in ("window", "formula")]
    per = pl.concat(rows).filter("covered").join(info, on="bag")
    mol = per["mol_id"].to_numpy()
    per = per.with_columns(exposure=pl.Series(np.array(component.EXPOSURE)[level[mol]]), nearest=pl.Series(near["nearest_outside_fold"].to_numpy()[mol]).cut(
        list(component.SIMILARITY_BINS[1:-1]), left_closed=True).cast(pl.String))
    gains = pl.concat([conditional(frame, b, fold, s).with_columns(scope=pl.lit(f"{b}_{s}")) for b in bases for s in ("window", "formula")]).join(info, on="bag")
    rng = np.random.default_rng(SEED)

    def table_of(frame: pl.DataFrame, by: list[str], values: list[str]) -> list[dict]:
        out = []
        for key, g in frame.group_by(by, maintain_order=True):
            row = dict(zip(by, key, strict=True)) | {"bags": g.height, "clusters": g["cluster"].n_unique()}
            for v in values:
                row[v] = _boot(g[v].to_numpy().astype(np.float64), g["cluster"].to_numpy(), draws, rng)
            out.append(row)
        return out

    return {"component": arm.name, "column": name, "bags": int(judged.len()),
            "coverage": per.group_by("scope").agg(pl.len().alias("bags")).sort("scope").to_dicts(),
            "cells": table_of(per.sort("scope", "cell"), ["scope", "cell"], ["rr", "top1", "percentile"]),
            "by_exposure": table_of(per.filter(pl.col("scope").is_in(SCOPES)).sort("scope", "exposure", "cell"), ["scope", "exposure", "cell"], ["rr", "percentile"]),
            "by_nearest_training_molecule": table_of(per.filter(pl.col("scope").is_in(SCOPES)).sort("scope", "nearest", "cell"), ["scope", "nearest", "cell"], ["rr", "percentile"]),
            "conditional": table_of(gains.sort("scope", "cell"), ["scope", "cell"], ["base_rr", "mixed_rr", "gain", "beta"])}


def random_scores(frame: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    return frame.select("bag", "row").with_columns(score=pl.Series(np.random.default_rng(seed).random(frame.height)))


def permuted_scores(scores: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    return scores.with_columns(score=pl.col("score").shuffle(seed).over("bag"))


def oracle_scores(frame: pl.DataFrame, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    meta = store.meta
    mol_of = meta["mol_id"].to_numpy()
    order = np.argsort(mol_of, kind="stable")
    start = np.searchsorted(mol_of[order], np.arange(int(mol_of.max()) + 2))
    keys = panel.molecule_keys()
    owner = dict(zip(keys["k"].to_list(), keys["mol_id"].to_list(), strict=True))
    truth_mol = dict(zip(table["bag"].to_list(), table["mol_id"].to_list(), strict=True))
    judged = dict(zip(table["bag"].to_list(), table["scans"].to_list(), strict=True))
    precursor = store.precursor_mz
    cleaned: dict[int, int] = {}
    mzs, its, lens = [], [], []

    def slot(r: int) -> int:
        if r not in cleaned:
            a, b = entropy.clean(*store.peaks(r), precursor[r])
            cleaned[r] = len(lens)
            mzs.append(a)
            its.append(b)
            lens.append(len(a))
        return cleaned[r]

    qs, rs, at = [], [], []
    bag_col, row_col, truth_col, ik = frame["bag"].to_list(), frame["row"].to_list(), frame["is_truth"].to_list(), frame["ik14"].to_list()
    for i, (bag, is_truth, key) in enumerate(zip(bag_col, truth_col, ik, strict=True)):
        mol = truth_mol[bag] if is_truth else owner.get(key)
        if mol is None:
            continue
        mine = set(judged[bag])
        refs = [r for r in order[start[mol]:start[mol + 1]].tolist() if r not in mine]
        for q in judged[bag]:
            for r in refs:
                qs.append(slot(q))
                rs.append(slot(r))
                at.append(i)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    sims = entropy.score_pairs(np.array(qs, np.int64), np.array(rs, np.int64), np.concatenate(mzs), np.concatenate(its), off, entropy.TOL)
    best = np.zeros(frame.height)
    np.maximum.at(best, np.array(at, np.int64), sims)
    has = np.zeros(frame.height, bool)
    has[np.array(at, np.int64)] = True
    out = pl.DataFrame({"bag": bag_col, "row": row_col, "score": best, "is_truth": truth_col, "has": has})
    ok = out.group_by("bag").agg((pl.col("is_truth") & pl.col("has")).any().alias("ok")).filter("ok")["bag"]
    return out.filter(pl.col("bag").is_in(ok.implode())).select("bag", "row", "score")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["publish", "controls"])
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    table = roster.load()
    if args.command == "publish":
        got = publish(panel.bags(table)["bag"].to_numpy(), LISTS, table)
        size = got.group_by("bag").len()["len"]
        print(json.dumps({"bags": got["bag"].n_unique(), "rows": got.height, "median_list": float(size.median()), "max_list": int(size.max()),
                          "same_formula_rows": int(got["same_formula"].sum()), "truth_rows": int(got["is_truth"].sum()), "extra_truths": int(got["extra"].sum()),
                          "formula_null": int(got["formula"].is_null().sum()), "smiles_null": int(got["smiles"].is_null().sum())}))
        return
    frame = published()
    nothing = component.Component("control", "forward", np.zeros(len(folds.load()), bool), fold_generation=folds.generation())
    oracle = oracle_scores(frame, table)
    runs = {"random": random_scores(frame), "oracle": oracle, "oracle_permuted": permuted_scores(oracle)}
    out = {name: judge_forward(nothing, s, table=table, draws=args.draws) for name, s in runs.items()}
    (FORWARD / "controls.json").write_text(json.dumps(out, indent=1))
    pl.concat([per_bag(frame, s).with_columns(system=pl.lit(name)) for name, s in (runs | base_scores(frame)).items()]).write_parquet(CONTROLS)
    CONTROLS.with_suffix(".json").write_text(LISTS.with_suffix(".json").read_text())
    for name, res in out.items():
        for row in res["cells"]:
            if row["scope"] in SCOPES and row["bags"] >= 150:
                print(name, row["scope"], row["cell"], row["bags"], [round(x, 3) for x in row["rr"]], [round(x, 3) for x in row["percentile"]])


if __name__ == "__main__":
    main()
