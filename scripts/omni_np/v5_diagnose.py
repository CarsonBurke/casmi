"""Read fixed physical truth–rival pairs and wrong-spectrum controls for Omni V5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, parse_formula
from scripts.omni_np.evaluate import ID, NP500, SIMDATA, frozen_panel, query_rr, summaries
from scripts.omni_np.kin2_audit import FIRST, JOINT, SEALED
from scripts.omni_np.kin2_read import channels
from scripts.setrank import current_w1

V4 = SEALED / "v4-joint/ema_15528.pt"
ARMS = ("kin", "v4")
SCORES = tuple(f"{a}_{head}" for a in ARMS for head in ("ll", "r", "total"))
PANELS = {"np500": (500, 303_162), "w1": (2750, 1_370_803)}


def joined(rows: pl.DataFrame, arm: str, pack: Path, name: str, checkpoint: Path):
    frame, inputs = channels(pack, arm, name, checkpoint)
    frame = frame.select(*ID, *(f"{arm}_{head}" for head in ("ll", "r", "total")))
    if rows.join(frame.select(ID), on=ID, how="anti").height:
        raise ValueError(f"{pack}/{name} omits fixed physical rows")
    return rows.join(frame, on=ID, validate="1:1"), inputs


def physical_pairs(rows: pl.DataFrame, selector: str) -> pl.DataFrame:
    """Pick both physical drawings with one frozen selector and measure both models on those draws."""
    order = rows.sort(["qid", selector, "ik14"], descending=[False, True, False])
    cols = ["qid", "formula", *SCORES]
    truth = order.filter("is_true").unique("qid", keep="first", maintain_order=True).select(cols)
    rival = order.filter(~pl.col("is_true")).unique("qid", keep="first", maintain_order=True).select(cols)
    return truth.join(rival, on="qid", how="inner", suffix="_rival", validate="1:1").with_columns(
        (pl.col("formula") == pl.col("formula_rival")).alias("same_formula"),
        *((pl.col(c) - pl.col(f"{c}_rival")).alias(c) for c in SCORES),
    ).select("qid", "same_formula", *SCORES)


def pair_stats(pairs: pl.DataFrame, queries: pl.DataFrame, masks: dict[str, pl.Expr]) -> dict:
    rows = pairs.join(queries, on="qid", validate="1:1")
    source = {}
    for label, mask in (masks | {"same_formula_rival": pl.col("same_formula")}).items():
        cell = rows.filter(mask)
        if cell.is_empty():
            continue
        result = {"pairs": len(cell), "same_formula": cell["same_formula"].sum()}
        for a in ARMS:
            ll, r, total = (pl.col(f"{a}_{head}") for head in ("ll", "r", "total"))
            result[a] = cell.select(
                ll_median=ll.median(), r_median=r.median(), r_wrong=(r < 0).sum(), r_tied=(r == 0).sum(),
                ll_wrong=(ll < 0).sum(), total_wrong=(total < 0).sum(),
                rescued=((ll < 0) & (total > 0)).sum(), spoiled=((ll > 0) & (total < 0)).sum(),
            ).row(0, named=True)
        result["paired"] = cell.select(
            kin_correct_v4_wrong=((pl.col("kin_r") > 0) & (pl.col("v4_r") < 0)).sum(),
            v4_correct_kin_wrong=((pl.col("v4_r") > 0) & (pl.col("kin_r") < 0)).sum(),
        ).row(0, named=True)
        source[label] = result
    return source


def per_scope(rows: pl.DataFrame, q: pl.DataFrame, masks: dict[str, pl.Expr]) -> dict:
    finite = rows.filter(pl.all_horizontal(pl.col(SCORES).is_finite()))
    extras = tuple(f"{a}_{scale}r" for a in ARMS for scale in ("half", "double"))
    scaled = finite.with_columns(**{
        f"{a}_{scale}r": pl.col(f"{a}_ll") + factor * pl.col(f"{a}_r")
        for a in ARMS for scale, factor in (("half", .5), ("double", 2.))
    })
    rank_pairs = (("v4_r", "kin_r"), ("v4_halfr", "v4_total"), ("v4_doubler", "v4_total"))
    return {
        "rows": len(rows), "common_finite": len(finite),
        "per_query": summaries(query_rr(q, scaled, SCORES + extras), masks, SCORES + extras, rank_pairs),
        "rival_pairs": {c: pair_stats(physical_pairs(finite, c), q, masks) for c in ("v4_ll", "kin_ll")},
    }


def np500(data: Path):
    root = data / NP500
    frozen, roster = frozen_panel(data / SIMDATA / "np500-native")
    meta = root / "query_list.parquet"
    q = pl.read_parquet(meta, columns=["qid", "formula"]).join(
        pl.read_parquet(roster).select("qid"), on="qid", validate="1:1")
    mass = {f: formula_mass(parse_formula(f)) for f in q["formula"].unique()}
    q = q.select("qid", pl.col("formula").replace_strict(mass).alias("mass"))
    decorations = root / "table/table.parquet"
    formulas = pl.read_parquet(decorations, columns=[*ID, "formula"])
    rows = pl.read_parquet(frozen, columns=[*ID, "mkey", "is_true"]).join(formulas, on=ID, validate="1:1")
    if (len(q), len(rows)) != PANELS["np500"]:
        raise ValueError("NP500 frozen coverage changed")
    paths = [frozen, roster, meta, decorations]
    views = {}
    for view, pack in (("right", "table"), ("perm", "table_perm")):
        verified = FIRST / "eval/np500-db" / view
        old = root / pack
        books = [old / "queries.parquet", verified / "queries.parquet"]
        if not pl.read_parquet(books[0]).sort("qid").equals(pl.read_parquet(books[1]).sort("qid")):
            raise ValueError("NP500 acquisition bags differ between the two readers")
        joined_kin, kin_files = joined(rows, "kin", old, "kin2", JOINT / "ema_2822.pt")
        views[view], v4_files = joined(joined_kin, "v4", verified, "omni-v4-clean", V4)
        paths.extend(books + kin_files + v4_files)
    masks = {"all": pl.lit(True), "heavy_ge550": pl.col("mass") >= 550, "heavy_ge650": pl.col("mass") >= 650}
    right, perm = views["right"], views["perm"]
    corrected = (right.join(perm.select(*ID, *(f"{a}_r" for a in ARMS)),
                            on=ID, suffix="_wrong", validate="1:1")
                 .with_columns(**{f"{a}_r_sub": pl.col(f"{a}_r") - pl.col(f"{a}_r_wrong") for a in ARMS}))
    corrected = corrected.with_columns(**{f"{a}_joint_sub": pl.col(f"{a}_ll") + pl.col(f"{a}_r_sub") for a in ARMS})
    where = pl.all_horizontal(pl.col(SCORES + ("kin_r_sub", "v4_r_sub")).is_finite())
    corrected = corrected.filter(where)
    compare = tuple(f"{a}_{c}" for a in ARMS for c in ("r", "r_wrong", "r_sub", "total", "joint_sub"))
    pairs = tuple((f"{a}_{c}_sub", f"{a}_{original}") for a in ARMS for c, original in (("r", "r"), ("joint", "total")))
    masses = q.join(corrected.group_by("qid").agg(
        *(pl.corr(f"{a}_r", f"{a}_r_wrong").alias(a) for a in ARMS)), on="qid", validate="1:1")
    bias = {label: masses.filter(mask).select(*(pl.col(a).filter(pl.col(a).is_finite()).median() for a in ARMS))
            .row(0, named=True) for label, mask in masks.items()}
    return {
        "right": per_scope(right, q, masks), "perm": per_scope(perm, q, masks),
        "paired_wrong_subtraction": summaries(query_rr(q, corrected, compare), masks, compare, pairs),
        "median_within_query_r_right_wrong_pearson": bias,
    }, paths


def strict_w1_copies(data: Path) -> tuple[set[int], Path]:
    exposure = data / "tmp/omni_np_kin2_gap_20261125/exposure.json"
    lineage = json.loads(exposure.read_text())["fit"]
    copies = set(lineage["omni_kin2"]["ancestry"]["w1_copy"]["source"]["queries"])
    copies.update(qid for arm in ("v1", "v2", "v3") for stream in ("solo", "donor")
                  for qid in lineage[arm][stream]["w1_copy"]["source"]["queries"])
    return copies, exposure


def w1(data: Path):
    q, roster, known, _ = current_w1.current_rows(data)
    copies, exposure = strict_w1_copies(data)
    inputs = [*known.values(), exposure]
    parts = []
    for source in current_w1.SOURCES:
        pack = data / "e2s/omni" / source
        rows = roster.filter(pl.col("source") == source).select(*ID, "mkey", "formula")
        selected, kin_files = joined(rows, "kin", pack, current_w1.READER, JOINT / "ema_2822.pt")
        part, v4_files = joined(selected, "v4", pack, "omni-v4-clean", V4)
        parts.append(part)
        inputs.extend(kin_files + v4_files)
    rows = pl.concat(parts).join(q.select("qid", "metric_key"), on="qid", validate="m:1")
    rows = rows.with_columns(is_true=pl.col("mkey") == pl.col("metric_key")).drop("metric_key")
    if (len(q), len(rows)) != PANELS["w1"]:
        raise ValueError("W1 frozen coverage changed")
    truth_formula = rows.filter("is_true").select("qid", "formula").unique()
    masks = {"all": pl.lit(True), "copy_qualified": ~pl.col("qid").is_in(sorted(copies))}
    masks |= {p: pl.col("pool") == p for p in ("pub", "np", "e180")}
    return {
        "all_formulas": per_scope(rows, q, masks),
        "truth_formula": per_scope(rows.join(truth_formula, on=["qid", "formula"], how="semi"), q, masks),
    }, inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", choices=tuple(PANELS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        report, inputs = {"np500": np500, "w1": w1}[args.panel](Path("data"))
        digests = {str(path): receipt.file_digest(path) for path in dict.fromkeys(inputs)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, {"panel": args.panel, "report": report, "inputs": digests, "usage": scope.report()})


if __name__ == "__main__":
    main()
