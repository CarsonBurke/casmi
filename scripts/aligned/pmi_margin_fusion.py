"""Replay matched Writer A/B fusion on the archived E2E v7 panels."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.forward.refit import signed
from scripts.iso_unified.evaluate import apply_2q, expected_rr, paired, read_oof

ROOT = Path("data/tmp")
FRONTIER = ROOT / "lead_ideas_20261126"
ANCHOR = ROOT / "kaggle_anchor_v7v4_20261126"
RANKER = ROOT / "ranker_20261121"
KEY = ["qid", "ik14"]
NEURAL = ["e2e", "e2e_ll", "e2e_r"]


def zscore(name: str) -> pl.Expr:
    value = pl.col(name).cast(pl.Float64)
    finite = pl.when(value.is_finite()).then(value)
    scale = finite.std(ddof=0).over("bag_id")
    return pl.when(scale > 0).then((finite - finite.mean().over("bag_id")) / scale).otherwise(0.).fill_null(0.)


def align(rows: pl.DataFrame, path: Path, field: str, name: str, *, full: bool) -> pl.DataFrame:
    scores = pl.read_parquet(path, columns=[*KEY, field]).rename({field: name})
    scores = scores.cast({c: rows.schema[c] for c in KEY})
    if full and (len(scores) != len(rows) or scores.join(rows.select(KEY), on=KEY, how="anti").height):
        raise ValueError(f"{path} does not use the matched full shelf")
    return rows.join(scores, on=KEY, how="left", validate="1:1", maintain_order="left")


def report(queries: pl.DataFrame, rows: pl.DataFrame, names: tuple[str, ...]) -> dict:
    values = expected_rr(queries, rows, names)
    return {"queries": len(values), "mrr25": {k: float(values[k].mean()) for k in names},
            "fused_delta": paired((values["treatment_fused"] - values["parent_fused"]).to_numpy(),
                                  values["family"].to_numpy())}


def w1(parent: Path, model: Path) -> tuple[dict, list[Path]]:
    archive_path = ANCHOR / "full_writer_replay.json"
    calibration_path = ANCHOR / "calibration_w1_queries.parquet"
    replay = json.loads(archive_path.read_text())["w1"]
    stamp = next(s for p, s in replay["inputs"].items() if p.endswith("/submit.py"))
    module_path = Path("kaggle/overlay_s2o/src/casmi/submit.py")
    spec = importlib.util.spec_from_file_location("verified_writer_overlay", signed(module_path, stamp))
    if spec is None or spec.loader is None:
        raise ValueError("the verified rank-slot allocator is unavailable")
    overlay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(overlay)

    bp, wp = (FRONTIER / f"frontier_w1_{name}.parquet" for name in ("bags", "rows"))
    bags = pl.read_parquet(bp)
    gates = pl.read_parquet(calibration_path, columns=["qid", "admit"])
    shelf_path = RANKER / "rows_full.parquet"
    arm = RANKER / "arms/e-m1:mk"
    rows = pl.read_parquet(shelf_path, columns=[*KEY, "mkey", "formula"]).select(
        *KEY, "formula", key=pl.col("mkey").cast(pl.String))
    rows = rows.with_columns(read_oof(rows, arm, "e-m1:mk", "base"))
    rows = align(rows, parent, "q", "parent_q", full=True)
    rows = align(rows, model, "q", "treatment_q", full=True)
    rows = rows.with_columns(apply_2q(rows, "base", "parent_q", "parent_shelf"),
                             apply_2q(rows, "base", "treatment_q", "treatment_shelf")).drop("parent_q", "treatment_q")
    rows = (rows.join(bags.select("qid", "bag_id", "truth_key"), on="qid", validate="m:1", maintain_order="left")
            .drop_nulls("bag_id")
            .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)).drop("truth_key"))
    candidates = pl.read_parquet(wp, columns=[*KEY, "bag_id", "key", *NEURAL])
    window = candidates.join(rows.select(*KEY, "parent_shelf", "treatment_shelf"),
                             on=KEY, how="left", validate="1:1", maintain_order="left")
    families = sorted(bags["family"].unique().to_list())
    fold_table = pl.DataFrame({"family": families, "fold": np.arange(len(families)) % 5})
    windows = (window.join(bags.select("bag_id", "family").join(fold_table, on="family"), on="bag_id", validate="m:1")
               .with_columns(zscore(c).alias(c) for c in (*NEURAL, "parent_shelf", "treatment_shelf")))
    coefficients = pl.DataFrame([{"fold": f["fold"], **{f"w_{k}": v for k, v in f["weights"].items()}}
                                 for f in replay["fits"]])
    windows = windows.join(coefficients, on="fold", validate="m:1")
    windows = windows.with_columns(
        (pl.sum_horizontal(*(pl.col(c) * pl.col(f"w_{c}") for c in NEURAL))
         + pl.col(f"{arm_name}_shelf") * pl.col("w_v4_full")).alias(f"{arm_name}_slot")
        for arm_name in ("parent", "treatment")
    )
    active = gates.filter("admit").select("qid")
    aliases = (rows.join(candidates.select("qid", "key"), on=["qid", "key"], how="semi")
               .group_by("qid", "key").agg(pl.col("ik14").sort().alias("draws")))
    windows = windows.join(active, on="qid", how="semi").join(aliases, on=["qid", "key"], validate="1:1")
    for arm_name in ("parent", "treatment"):
        order = overlay.isoformer_order(rows.select(KEY), rows[f"{arm_name}_shelf"].to_numpy(),
                                        windows.select(*KEY, "draws", pl.col(f"{arm_name}_slot").alias("score")))
        rows = rows.with_columns(pl.Series(f"{arm_name}_fused", order))
    disjoint = bags.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
    if len(disjoint) != 1713:
        raise ValueError("the signed W1 disjoint population changed")
    names = ("base", "parent_shelf", "treatment_shelf", "parent_fused", "treatment_fused")
    scores = report(disjoint, rows, names)
    prior = replay["scopes"]["disjoint_1713"]["mrr"]["v4_iso"]
    if not np.isclose(scores["mrr25"]["parent_fused"], prior, atol=1e-9, rtol=0.):
        raise ValueError("the reference replay did not reproduce the signed v4 slot ranking")
    return scores, [archive_path, calibration_path, module_path, bp, wp, shelf_path, arm / "fit.json", arm / "oof.npy"]


def np500(parent: Path, model: Path) -> tuple[dict, list[Path]]:
    bp, rp = (FRONTIER / f"frontier_np500-k128_{suffix}.parquet" for suffix in ("bags", "rows"))
    weights = ANCHOR / "calibration_replay.json"
    fixed = json.loads(weights.read_text())["w1_coefficients"]["kin2"]
    bags = pl.read_parquet(bp)
    rows = pl.read_parquet(rp, columns=[*KEY, "bag_id", "is_true", "key", "kin2", *NEURAL])
    rows = align(rows, parent, "writer_canon", "parent_q", full=False)
    rows = align(rows, model, "writer_canon", "treatment_q", full=False)
    common = pl.sum_horizontal(*(zscore(k) * fixed[k] for k in ("kin2", *NEURAL)))
    rows = rows.with_columns((common + zscore(f"{arm}_q") * fixed["writer_analog_mixed"]).alias(f"{arm}_fused")
                             for arm in ("parent", "treatment"))
    return report(bags, rows, ("e2e", "parent_q", "treatment_q", "parent_fused", "treatment_fused")), [bp, rp, weights]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("w1", "np500"), required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    values, inputs = (w1 if args.panel == "w1" else np500)(args.parent, args.treatment)
    receipt.write(args.out, receipt.receipt({"scores": [args.parent, args.treatment], "archives": inputs}, values))
    print(json.dumps(values), flush=True)


if __name__ == "__main__":
    main()
