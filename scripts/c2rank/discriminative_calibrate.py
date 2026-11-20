"""Cross-fit the W1+q fusion weight on signed historical formula folds."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.fusion import reordered, z
from casmi.receipt import file_digest

from scripts.c2rank.discriminative import ROOT
from scripts.c2rank.discriminative_read import KEYS, LISTS, PLACEMENT, SLOT_KEYS, listed, slot_scores
from scripts.c2rank.discriminative_report import ARMS, OUT, metrics

FOLDS = Path("data/aligned/c2tables/v1/eval/folds.parquet")
WEIGHTS = np.array([0, .125, .25, .5, .75, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16])
OUT = OUT / "calibration"


def fit_weights(rr, fold, weights):
    """Choose one grid point per held-out fold using complement native RR only."""
    choices = np.empty(int(fold.max()) + 1, dtype=np.int64)
    for f in np.unique(fold):
        fit = fold != f
        scores = rr[:, fit] @ weights[fit] / weights[fit].sum()
        # The incumbent weight breaks exact ties, then the smaller weight.
        candidates = np.flatnonzero(scores >= scores.max() - 1e-14)
        choices[f] = candidates[np.argmin(np.abs(WEIGHTS[candidates] - 2))]
    return choices


def calibrate(rows, slots, roster, queries, arm, issue):
    path = ROOT / f"{arm}_q.parquet"
    q = pl.read_parquet(path)
    if not q.select(KEYS).equals(rows.select(KEYS)):
        raise ValueError(f"Frozen raw row order differs for {arm}")
    t = rows.select("qid", "formula", "w1_score").with_columns(q["q_fp32"])
    zx, zq = t.select(z("w1_score").alias("x"), z("q_fp32").alias("q")).to_numpy().T
    t = t.drop("q_fp32")
    move = slots["score"].cast(pl.Int64).to_numpy()
    lookup = (roster.with_row_index("slot_row").select("slot_row", *SLOT_KEYS)
              .join(slots.with_row_index("export_row").select("export_row", *SLOT_KEYS),
                    on=SLOT_KEYS, validate="m:1").sort("slot_row"))
    slot_row, export_row = lookup.select("slot_row", "export_row").to_numpy().T
    if len(lookup) != len(slots):
        raise ValueError("The two views of the frozen compatible slots disagree")
    qid = roster["qid"].to_numpy()
    old = roster["old_rank"].to_numpy()
    eligible = roster["eligible"].to_numpy()
    truth = roster.join(queries.select("qid", "key"), on="qid", validate="m:1", maintain_order="left")
    truth = np.flatnonzero((truth["metric_key"] == truth["key"]).fill_null(False))
    truth_qids = qid[truth]
    assert len(np.unique(truth_qids)) == len(truth)
    old_reference = pl.read_parquet(OUT.parent / f"placement_{arm}/per_query.parquet").filter(pl.col("arm") == arm)
    old_reference = old_reference.sort("qid")
    fold = queries["fold"].to_numpy()
    weights = queries["judge_weight"].fill_null(0).to_numpy()
    rr = np.zeros((len(WEIGHTS), len(queries)), dtype=np.float64)
    grid_scores = np.empty((len(WEIGHTS), len(slots)), dtype=np.float64)
    match = np.full(len(roster), -1, dtype=np.int64)
    match[slot_row] = np.arange(len(slot_row))
    mapped = match[truth]
    moving = mapped >= 0
    issue_rows = qid[slot_row], old[slot_row], eligible[slot_row]
    for i, w in enumerate(WEIGHTS):
        temporary = t.with_columns(pl.Series("fused", zx + w * zq))
        values = reordered(temporary, ["w1_score"], ["fused"])["w1_score"].to_numpy()[move]
        rank = issue(*issue_rows, values[export_row])
        truth_ranks = old[truth].copy()
        truth_ranks[moving] = rank[mapped[moving]]
        rr[i, truth_qids] = np.divide(1.0, truth_ranks, out=np.zeros(len(truth)), where=truth_ranks <= 25)
        if w == 2:
            np.testing.assert_array_equal(rr[i], old_reference["rr"])
        grid_scores[i] = values
    best = fit_weights(rr, fold, weights)
    choice = best[fold]
    export = slots.select(*SLOT_KEYS).with_columns(
        score=pl.Series(grid_scores[choice[slots["qid"].to_numpy()], np.arange(len(slots))]),
        arm=pl.lit(arm))
    return export, rr[choice, np.arange(len(fold))], best


def run():
    sys.path.insert(0, str(PLACEMENT.resolve()))
    from slots import issue

    queries = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "key", "formula", "judge_weight"])
    folds = pl.read_parquet(FOLDS)
    published = json.loads((PLACEMENT / "binding.json").read_text())
    if file_digest(FOLDS)["sha256"] != published["folds_sha256"]:
        raise ValueError("The registered formula fold seal has changed")
    queries = queries.join(folds, on=["qid", "formula"], how="left", validate="1:1").sort("qid")
    assert not queries["fold"].null_count()
    np.testing.assert_array_equal(queries["qid"], np.arange(len(queries)))
    for group in ("formula", "key"):
        assert queries.group_by(group).agg(pl.col("fold").n_unique())["fold"].max() == 1

    raw = listed()
    slots = slot_scores(raw.with_row_index("raw_row").with_columns(score="raw_row")).sort("qid", "old_rank")
    roster_path = PLACEMENT / "slot_inputs.parquet"
    if file_digest(roster_path)["sha256"] != published["slot_inputs_sha256"]:
        raise ValueError("The registered native slot manifest has changed")
    roster = pl.read_parquet(roster_path, columns=[*SLOT_KEYS, "old_rank", "eligible"])
    inputs = [FOLDS, roster_path, LISTS / "rows.parquet", LISTS / "queries.parquet",
              *[ROOT / f"{arm}_q.parquet" for arm in ARMS]]
    scores, oof, selected = {}, {}, {}
    for arm in ARMS:
        scores[arm], oof[arm], selected[arm] = calibrate(raw, slots, roster, queries, arm, issue)
    OUT.mkdir(exist_ok=False)
    paths = OUT / "scores.parquet"
    pl.concat(list(scores.values())).write_parquet(paths)
    selection = pl.DataFrame({"fold": np.arange(5), **{a: WEIGHTS[selected[a]] for a in ARMS}})
    selection.write_csv(OUT / "fold_weights.tsv", separator="\t")
    dest = OUT / "placement"
    subprocess.run([sys.executable, str(PLACEMENT / "run.py"), "--scores", str(paths),
                    "--out", str(dest)], check=True)
    cells = {}
    issued = pl.read_parquet(dest / "per_query.parquet")
    for arm in ARMS:
        full = issued.filter(pl.col("arm") == arm).sort("qid")
        np.testing.assert_array_equal(full["rr"], oof[arm])
        native = full.filter(pl.col("judge_weight") > 0).with_columns(weight="judge_weight")
        fixed = (pl.read_parquet(OUT.parent / f"placement_{arm}/per_query.parquet")
                 .filter(pl.col("arm") == arm).select("qid", fixed_rr="rr", fixed_rank="new_rank"))
        compared = native.join(fixed, on="qid", validate="1:1").with_columns(
            fixed_delta=pl.col("rr") - pl.col("fixed_rr"))
        cells[arm] = {}
        for cls in ("all", "C1", "C2", "C3"):
            group = compared if cls == "all" else compared.filter(pl.col("cls") == cls)
            cells[arm][cls] = metrics(group)
            matched = group.with_columns(old_rank="fixed_rank")
            cells[arm][cls]["vs_fixed_weight2"] = metrics(matched, "fixed_delta")
    return {"fold_weights": selection.to_dicts(), "grid": WEIGHTS.tolist(), "native": cells,
            "inputs": {str(p): file_digest(p) for p in inputs}}


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result["usage"] = scope.report()
    with (OUT / "report.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}))
