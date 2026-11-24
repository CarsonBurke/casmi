"""Read matched pooled/axial scores on the sealed independent controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.metric import grouped_rr, key_counts
from casmi.receipt import file_digest

KEY = ["qid", "drawing_id"]
ARMS = ("independent_fragment_pooled", "independent_fragment_axial")


def ranks(roster, scores):
    if scores.select(KEY).is_duplicated().any() or scores.select(KEY).join(roster.select(KEY), on=KEY, how="anti").height:
        raise ValueError("Duplicate or unregistered scores on the fixed control roster")
    table = roster.join(scores, on=KEY, how="left", validate="1:1")
    bad = table.filter(~pl.col("score").is_finite().fill_null(False)).select("qid").unique()
    if table.join(bad, on="qid", how="semi").filter(pl.col("score").is_finite()).height:
        raise ValueError("Partially scored control lists would alter candidate-axis support")
    table = table.join(bad, on="qid", how="anti").sort("qid", "drawing_id")
    qid = table["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]]) if len(qid) else np.empty(0, np.int64)
    labels, value = table["is_true"].to_numpy(), table["score"].to_numpy()
    _, better, tied, _ = key_counts(starts, labels, value)
    return pl.DataFrame({"bag_id": table["bag_id"].gather(starts), "better": better, "tied": tied,
                        "rr": grouped_rr(starts, labels, value), "top1": np.where(better == 0, 1 / (tied + 1), 0.)})


def verified_fit(fit, roster_path):
    cfg = json.loads((fit.parent / "config.json").read_text())
    bank_path = Path(cfg["eval"]["bank"]) / "build.json"
    bank = json.loads(bank_path.read_text())
    if bank["roster"] != file_digest(roster_path) or Path(cfg["eval"]["roster"]).resolve() != roster_path.resolve():
        raise ValueError("Scores must use the exact priced control roster")
    used = json.loads((fit / "usage.json").read_text())
    if used["config"] != file_digest(fit.parent / "config.json"):
        raise ValueError("Trained configuration changed after the scoring run")
    stages = [*cfg["train"], cfg["eval"]]
    bindings = [{"bank": file_digest(Path(stage["bank"]) / "build.json"),
                 "roster": file_digest(Path(stage["roster"]))} for stage in stages]
    if cfg.get("fragment_mode") == "full_peak_compare":
        wanted = {(k, f"independent_fragment_pooled{suffix}") for k in range(len(stages))
                  for suffix in ("128", "_full")}
        if cfg.get("token_baseline"):
            wanted.update((k, "independent_token_only") for k in range(len(stages)))
        actual = [(row["stage"], row["arm"]) for row in used["stages"]]
        if set(actual) != wanted or len(actual) != len(wanted):
            raise ValueError("Missing or duplicate full-peak arm stage receipts")
    for row in used["stages"]:
        stage = stages[row["stage"]]
        expected = bindings[row["stage"]]
        if cfg.get("fragment_mode") == "full_peak_compare" and row["arm"] == "independent_fragment_pooled_full":
            expected = {**expected, "bank": file_digest(Path(stage.get("full_bank", stage["bank"])) / "build.json")}
        if any(row[key] != identity for key, identity in expected.items()):
            raise ValueError("A fit stage's bank or roster changed after scoring")
    return cfg, bank_path


def read(fit, roster_path, controls, out, arms=ARMS, reference_fit=None):
    seal_path = controls.with_name("split.json")
    sealed = json.loads(seal_path.read_text())
    if file_digest(controls) != sealed["outputs"][controls.stem]:
        raise ValueError("Control cohort changed after signing")
    cfg, bank_path = verified_fit(fit, roster_path)
    if reference_fit is None:
        reference_fit = fit
    else:
        reference, _ = verified_fit(reference_fit, roster_path)
        settings = ("train", "eval", "pretraining_lists", "vocab", "pair_budget", "edge_budget", "list_budget", "lr")
        if any(cfg.get(key) != reference.get(key) for key in settings):
            raise ValueError("Both fits must use the same train/eval sides and optimizer/batch settings")
    cohort = pl.read_parquet(controls, columns=["bag_id", "e180", "formula"])
    if cohort.height != 64 or cohort["formula"].n_unique() != cohort.height:
        raise ValueError("The fixed control cohort must have 64 distinct formulas")
    roster = pl.read_parquet(roster_path, columns=[*KEY, "bag_id", "is_true", "metric_key"])
    if (roster.select("qid", "metric_key").is_duplicated().any()
            or roster.select("bag_id").join(cohort, on="bag_id", how="anti").height
            or roster.group_by("qid").agg(pl.col("is_true").sum()).filter(pl.col("is_true") != 1).height):
        raise ValueError("Control ranking needs exactly one truth and distinct candidate identities in each signed list")
    paths = [root / "arms" / f"{arm}.parquet" for arm, root in zip(arms, (reference_fit, fit), strict=True)]
    labels = ("pooled", "axial") if arms == ARMS else ("reference", "challenger")
    a, b = (ranks(roster, pl.read_parquet(p)).select("bag_id", "rr", "top1") for p in paths)
    paired = cohort.join(a, on="bag_id", how="left", validate="1:1").join(
        b, on="bag_id", how="left", validate="1:1", suffix="_axial")
    if paired.filter(pl.col("rr").is_null() != pl.col("rr_axial").is_null()).height:
        raise ValueError("The two arms must cover identical controls")
    paired = paired.with_columns(
        supported=pl.col("rr").is_not_null(),
        **{name: pl.col(name).fill_null(0.) for name in ("rr", "rr_axial", "top1", "top1_axial")},
    ).with_columns(delta=pl.col("rr_axial") - pl.col("rr"))
    summary = {}
    for name, rows in (("all64", paired), ("supported", paired.filter("supported")),
                       ("enveda180", paired.filter("e180")), ("other", paired.filter(~pl.col("e180")))):
        x = rows["delta"].to_numpy()
        sampled = np.random.default_rng(0).choice(x, size=(4096, len(x))).mean(axis=1)
        reference, challenger = labels
        summary[name] = {
            "bags": len(rows), "supported": int(rows["supported"].sum()), f"{reference}_rr": rows["rr"].mean(),
            f"{challenger}_rr": rows["rr_axial"].mean(), f"{reference}_top1": rows["top1"].mean(),
            f"{challenger}_top1": rows["top1_axial"].mean(), f"{challenger}_minus_{reference}": float(x.mean()),
            "paired_interval_95": np.quantile(sampled, [.025, .975]).tolist(),
            f"{challenger}_wins_ties_losses": [int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())],
        }
    paired.sort("bag_id").write_parquet(out / "control_rr.parquet")
    bank_paths = [bank_path]
    if "full_bank" in cfg["eval"]:
        bank_paths.append(Path(cfg["eval"]["full_bank"]) / "build.json")
    return {"comparison": dict(zip(labels, arms, strict=True)), "summary": summary, "inputs": {str(p): file_digest(p) for p in (
        roster_path, controls, seal_path, *bank_paths, fit / "usage.json", reference_fit / "usage.json", *paths,
    )}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "roster", "controls", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arms", nargs=2, metavar=("REFERENCE", "CHALLENGER"), default=ARMS)
    parser.add_argument("--reference-fit", type=Path, help="Reuse an already fitted reference arm on identical sides")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = read(args.fit, args.roster, args.controls, args.out, tuple(args.arms), args.reference_fit)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "control_rr.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
