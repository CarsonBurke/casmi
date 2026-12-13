from __future__ import annotations

import argparse
import dataclasses
import gc
import json

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_keys
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import FOLDS, component, evaluate, folds, forward, lists, panel, roster

OUT = panel.RUNS / "prior_refit"
SEED = 20261212
DEPTH = 60


def training_set(source: lists.Lists, bags: np.ndarray, negatives: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scans, _ = source.view(bags, None)
    mass = np.array([np.median(source.neutral[source.judged_scans[b]]) for b in bags.tolist()])
    kept, x, mask = [], [], []
    for part in source.plan(bags, mass, 128, 300_000):
        b = source.batch(bags[part], scans[part], mass[part])
        for i, bag in enumerate(b.bag.tolist()):
            at = np.concatenate([np.arange(b.lo[i, 0], b.hi[i, 0]), np.arange(b.lo[i, 1], b.hi[i, 1])])
            at = at[b.valid[at]]
            others = at[at != b.target[i]]
            if b.target[i] < 0 or len(others) == len(at) or not len(others):
                continue
            pick = np.sort(rng.choice(others, min(negatives, len(others)), replace=False))
            row = np.zeros((negatives + 1, b.prior.shape[1]), np.float32)
            row[: len(pick) + 1] = b.prior[np.concatenate([[b.target[i]], pick])]
            kept.append(bag)
            x.append(row)
            mask.append(np.arange(negatives + 1) <= len(pick))
    return np.array(kept, np.int64), np.stack(x), np.stack(mask)


def fit(x: np.ndarray, mask: np.ndarray, decay: float) -> dict:
    flat = x[mask]
    mean, spread = flat.mean(0), np.maximum(flat.std(0), 1e-6)
    z = torch.from_numpy((x - mean) / spread)
    keep = torch.from_numpy(mask)
    w = torch.zeros(x.shape[2], requires_grad=True)
    solver = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def loss() -> torch.Tensor:
        solver.zero_grad()
        logits = (z @ w).masked_fill(~keep, -torch.inf)
        value = -torch.log_softmax(logits, 1)[:, 0].mean() + decay * (w * w).sum()
        value.backward()
        return value

    solver.step(loss)
    return {"mean": mean, "spread": spread, "weight": w.detach().numpy().astype(np.float64), "loss": float(loss())}


def score(features: np.ndarray, model: dict) -> np.ndarray:
    return ((features - model["mean"]) / model["spread"]) @ model["weight"]


def withheld_rows(b: pl.DataFrame, cat, table: pl.DataFrame) -> pl.DataFrame:
    gone = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet", columns=["batch", panel.MOLECULE_ARMS["class"]]).rename({panel.MOLECULE_ARMS["class"]: "mol_id"}).explode(
        "mol_id", keep_nulls=False, empty_as_null=False)
    keys = gone.join(table.select("mol_id", "key").unique(), on="mol_id").select("batch", "key").unique()
    rows = cat.ext.with_row_index("row").select(pl.col("row").cast(pl.Int64) + cat.n, pl.col("metric_key").alias("key"))
    return b.select("bag", "batch").join(keys, on="batch").join(rows, on="key").select("bag", "row").unique().with_columns(gone=pl.lit(True))


def issue(frame: pl.DataFrame, column: str, workers: int) -> pl.DataFrame:
    top = frame.filter(pl.col(column).is_not_null() & pl.col("smiles").is_not_null()).with_columns(rank=pl.col(column).rank("ordinal", descending=True).over("bag") - 1).filter(pl.col("rank") < DEPTH)
    smiles = top["smiles"].unique().to_list()
    keys = pl.DataFrame({"smiles": smiles, "key": [k.decode() or None for k in metric_keys(smiles, workers)]}, schema={"smiles": pl.String, "key": pl.String})
    top = top.join(keys, on="smiles", how="left").drop_nulls("key").sort("bag", "rank").unique(["bag", "key"], keep="first", maintain_order=True)
    return top.with_columns(rank=pl.col("rank").rank("ordinal").over("bag") - 1).filter(pl.col("rank") < MAX_RANK).select("bag", "rank", "key")


def refusals(table: pl.DataFrame, trained: dict[int, np.ndarray], issued: pl.DataFrame) -> dict:
    mine = issued.join(table.filter(pl.col("fold") == 0).select("bag"), on="bag", how="semi")
    cases = {"another fold generation": component.Component("stale", "end_to_end", trained[0], fold_generation="s1"),
             "no fold generation": component.Component("untagged", "end_to_end", trained[0]),
             "trained on the fit folds of another judged fold": component.Component("wrong fold", "end_to_end", trained[1], fold_generation=folds.generation())}
    out = {}
    for name, c in cases.items():
        try:
            evaluate.judge_lists({0: c}, mine, table=table, partial=True)
            out[name] = "accepted"
        except (component.FoldGenerationMismatch, component.Exposed) as error:
            out[name] = f"{type(error).__name__}: {error}"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=int, default=6000)
    parser.add_argument("--negatives", type=int, default=255)
    parser.add_argument("--decay", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    source = lists.Lists(np.zeros(1), table)
    cat = source.cat
    names = cat.manifest["prior"]
    rng = np.random.default_rng(SEED)
    pool = roster.judged(table).filter(~pl.col("absent"))["bag"].to_numpy()
    pool = pool[source.usable[pool]]
    bags, x, mask = training_set(source, np.sort(rng.choice(pool, min(args.bags, len(pool)), replace=False)), args.negatives, rng)
    f = folds.load().sort("mol_id")
    fold, buffer = f["fold"].to_numpy(), f["buffer"].to_numpy()
    molecule = table["mol_id"].to_numpy()[bags]
    del source
    gc.collect()
    b = evaluate.bags(table)
    frame = forward.published(bags=b["bag"]).join(b.select("bag", "fold", "class"), on="bag")
    known = (frame["row"] >= 0).to_numpy()
    features = np.zeros((frame.height, len(names)), np.float32)
    rows = frame["row"].to_numpy()[known]
    order = np.argsort(rows)
    features[np.flatnonzero(known)[order]] = np.asarray(cat.prior[rows[order]])
    refit = np.full(frame.height, np.nan)
    models, trained = {}, {}
    list_fold = frame["fold"].to_numpy()
    for k in range(FOLDS):
        use = folds.fit_mask(fold, buffer, (k,))[molecule]
        models[k] = fit(x[use], mask[use], args.decay)
        trained[k] = np.zeros(len(fold), bool)
        trained[k][molecule[use]] = True
        at = known & (list_fold == k)
        refit[at] = score(features[at], models[k])
        print("fold", k, "fit bags", int(use.sum()), "of", len(bags), "loss", round(models[k]["loss"], 4),
              {n: round(float(w), 3) for n, w in zip(names, models[k]["weight"], strict=True)}, flush=True)
    frame = frame.with_columns(refit=pl.Series(refit, nan_to_null=True), fixed=pl.when(pl.col("row") >= 0).then(pl.col("prior").cast(pl.Float64)),
                               np_first=pl.when(pl.col("row") >= 0).then(100.0 * pl.col("np_member") + pl.col("prior").cast(pl.Float64)))
    nothing = np.zeros(len(fold), bool)
    generation = folds.generation()
    systems = {"prior weights refit on the fit folds": ("refit", {k: component.Component(f"prior-refit-fold{k}", "forward", trained[k], fold_generation=generation) for k in range(FOLDS)}),
               "prior, served weights": ("fixed", {k: component.Component("prior-served-weights", "forward", nothing, fold_generation=generation) for k in range(FOLDS)}),
               "np-first, served weights": ("np_first", {k: component.Component("np-first-served-weights", "forward", nothing, fold_generation=generation) for k in range(FOLDS)})}
    gone = withheld_rows(b, cat, table)
    allowed = frame.filter(~pl.col("extra")).join(gone, on=["bag", "row"], how="left").filter(pl.col("gone").is_null()).drop("gone")
    assert allowed.filter(pl.col("is_truth") & (pl.col("row") >= cat.n) & (pl.col("class") > 1)).is_empty(), "a truth outside the database survives the class removal"
    report = {"training": {"bags": len(bags), "negatives": args.negatives, "decay": args.decay, "features": names,
                           "folds": {str(k): {"fit_bags": int(folds.fit_mask(fold, buffer, (k,))[molecule].sum()), "trained_molecules": int(trained[k].sum()), "loss": m["loss"],
                                              "weight": m["weight"].tolist(), "mean": m["mean"].tolist(), "spread": m["spread"].tolist()} for k, m in models.items()}},
              "class_arm_rows_withheld": frame.filter(~pl.col("extra")).height - allowed.height, "forward": {}, "issued": {}}
    issued = {}
    for name, (column, parts) in systems.items():
        scores = frame.filter(pl.col(column).is_not_null()).select("bag", "row", pl.col(column).alias("score"))
        report["forward"][name] = evaluate.judge_scores(parts, scores, table=table, partial=True)
        issued[name] = issue(allowed, column, args.workers)
        report["issued"][name] = evaluate.judge_lists({k: dataclasses.replace(c, role="end_to_end") for k, c in parts.items()}, issued[name], arm="class", table=table,
                                                      answered=b["bag"])
        for role in ("issued", "forward"):
            print(f"== {name} | {role}")
            print("\n".join(evaluate.lines(report[role][name])), flush=True)
    one = {0: dataclasses.replace(systems["prior weights refit on the fit folds"][1][0], role="end_to_end")}
    first = issued["prior weights refit on the fit folds"].join(table.filter(pl.col("fold") == 0).select("bag"), on="bag", how="semi")
    report["issued"]["prior weights refit, fold 0 alone"] = evaluate.judge_lists(one, first, arm="class", table=table, answered=b.filter(pl.col("fold") == 0)["bag"])
    print("== fold 0 alone | issued")
    print("\n".join(evaluate.lines(report["issued"]["prior weights refit, fold 0 alone"])))
    report["refusals"] = refusals(table, trained, issued["prior weights refit on the fit folds"])
    print(json.dumps(report["refusals"], indent=1))
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
