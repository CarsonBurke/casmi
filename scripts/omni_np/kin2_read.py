"""Read the saved historical and sealed Omni channels on identical W1 and NP500 rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, parse_formula
from scripts.omni_np.evaluate import (
    ID,
    NP500,
    SIMDATA,
    frozen_panel,
    query_rr,
    read_queries,
    score_path,
    summaries,
    w1_copy_flags,
)
from scripts.omni_np.kin2_audit import FIRST, JOINT, KIN, SEALED, THIRD
from scripts.setrank import current_w1

SEALED_SCORES = {
    "v1": ("omni-np", SEALED / "sealed-v1/ema_3209.pt"),
    "v2": ("omni-v2-clean", SEALED / "v2-clean/ema_9627.pt"),
    "v3": ("omni-v3-matched", SEALED / "v3-matched/ema_9627.pt"),
}
PRECURSORS = ("mle", "v4_mle")


def channels(pack: Path, alias: str, name: str, checkpoint: Path) -> tuple[pl.DataFrame, list[Path]]:
    run = pack / "scores" / f"{name}.json"
    table = run.with_name(f"{name}_channels.parquet")
    info = json.loads(run.read_text())
    if alias in PRECURSORS:
        network = info["network"]
        if Path(network["path"]).resolve() != checkpoint.resolve() or network["read_as"] != "omni-control":
            raise ValueError(f"{run}: expected the named likelihood-only parent")
        if name != "kin2ch" and info["precision"] != "float16":
            raise ValueError(f"{run}: the fixed parent read must use fp16")
    else:
        score_path(pack, name, checkpoint)
    cols = ["score", "spec_mean"] if alias in ("routed", "unknown") else ["score", "ll", "r_cell", "r_list", "spec_mean"]
    aliases = {"score": "total", "ll": "ll", "spec_mean": "mean"}
    frame = pl.read_parquet(table, columns=[*ID, *cols])
    direct = [pl.col(c).alias(f"{alias}_{aliases[c]}") for c in cols if c in aliases]
    if alias not in (*PRECURSORS, "routed", "unknown"):
        direct.append((pl.col("r_cell") + pl.col("r_list")).alias(f"{alias}_r"))
    return frame.select(*ID, *direct), [run, table, checkpoint]


def with_swaps(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(**{
        name: sw
        for a in ("v2", "v3", "v4") if f"{a}_ll" in rows.columns
        for name, sw in ((f"{a}_ll_kin_r", pl.col(f"{a}_ll") + pl.col("kin_r")),
                         (f"kin_ll_{a}_r", pl.col("kin_ll") + pl.col(f"{a}_r")))
    })


def comparing(arms: tuple[str, ...]):
    columns = tuple(f"{a}_{c}" for a in arms for c in ("total", "ll", "mean", "r"))
    swaps = ("v2_ll_kin_r", "kin_ll_v2_r", "v3_ll_kin_r", "kin_ll_v3_r")
    pairs = tuple((f"{a}_{c}", f"kin_{c}") for a in arms if a != "kin" for c in ("total", "ll", "mean", "r"))
    return columns + swaps, pairs + (("v2_ll_kin_r", "v2_total"), ("kin_ll_v2_r", "kin_total"),
                                    ("v3_ll_kin_r", "v3_total"), ("kin_ll_v3_r", "kin_total"))


def v4_arms(parent: Path | None, joint: Path | None) -> dict:
    arms = {}
    if parent is not None:
        arms["v4_mle"] = ("omni-v4-mle", parent)
    if joint is not None:
        arms["v4"] = ("omni-v4-clean", joint)
    return arms


def v4_comparisons(additional: dict) -> tuple[tuple, tuple]:
    cols = tuple(f"v4_mle_{c}" for c in ("total", "ll", "mean")) if "v4_mle" in additional else ()
    pairs = (("v4_mle_mean", "mle_mean"), ("v4_mle_mean", "v2_mean")) if cols else ()
    if "v4" in additional:
        cols += ("v4_total", "v4_ll", "v4_mean", "v4_r", "v4_ll_kin_r", "kin_ll_v4_r")
        pairs += (("v4_total", "kin_total"), ("v4_total", "v2_total"), ("v4_r", "kin_r"), ("v4_r", "v3_r"),
                  ("v4_ll_kin_r", "v4_total"), ("kin_ll_v4_r", "kin_total"))
        if "v4_mle" in additional:
            pairs += (("v4_total", "v4_mle_total"), ("v4_mean", "v4_mle_mean"))
    return cols, pairs


def w1(data: Path, exposure: Path | None = None, additional: dict | None = None) -> tuple[dict, list[Path]]:
    additional = additional or {}
    q, roster, known, stale = current_w1.current_rows(data)
    query = data / "splits/queries.parquet"
    meta = data / "corpus/spectra_store/meta.parquet"
    scans = q.select("qid", "scans").explode("scans", empty_as_null=False)
    domains = pl.read_parquet(meta, columns=["domain"])
    flags = scans.with_columns(tims=(domains["domain"].gather(scans["scans"]) == "timstof"))
    instruments = flags.group_by("qid").agg(all_tims=pl.col("tims").all(), n_scans=pl.len())
    q = q.join(instruments, on="qid", how="left", validate="1:1").join(
        read_queries(query).select(pl.col("qid").cast(pl.UInt32), "mass"), on="qid", validate="1:1")
    copy_audit = THIRD / "fit/copy-closure.json"
    copy_flags, copy_input = w1_copy_flags(copy_audit, q)
    q = q.join(copy_flags, on="qid", validate="1:1")
    inputs = [*known.values(), query, meta, copy_audit, copy_input]
    scored = []
    for source in current_w1.SOURCES:
        pack = data / "e2s/omni" / source
        rows = roster.filter(pl.col("source") == source).select(*ID, "mkey", "formula")
        for alias, name, ckpt in (
            ("mle", "kin2ch", KIN / "ema_16400.pt"),
            ("kin", current_w1.READER, JOINT / "ema_2822.pt"),
            ("routed", "omnirow-kin2-fp16-ref", JOINT / "ema_2822.pt"),
            ("unknown", "omnirow-kin2-fp16-dunk", JOINT / "ema_2822.pt"),
            *((alias, *val) for alias, val in (SEALED_SCORES | additional).items()),
        ):
            frame, binding = channels(pack, alias, name, ckpt)
            if rows.join(frame.select(ID), on=ID, how="anti").height:
                raise ValueError(f"{source}/{name} omits a W1 reader key")
            rows = rows.join(frame, on=ID, validate="1:1")
            inputs.extend(binding)
        scored.append(rows)
    rows = with_swaps(pl.concat(scored)).join(q.select("qid", "metric_key"), on="qid", validate="m:1")
    rows = rows.with_columns(is_true=pl.col("mkey") == pl.col("metric_key")).drop("metric_key")
    if (len(rows), len(q)) != (1_370_803, 2750):
        raise ValueError("the W1 physical roster changed")
    cols, pairs = comparing(("kin", *SEALED_SCORES))
    cols += ("mle_total", "mle_ll", "mle_mean", "routed_total", "unknown_total", "routed_mean", "unknown_mean")
    pairs += (("kin_total", "mle_total"), ("kin_mean", "mle_mean"), ("v2_mean", "mle_mean"),
              ("v3_mean", "mle_mean"), ("unknown_total", "routed_total"), ("unknown_mean", "routed_mean"))
    new_cols, new_pairs = v4_comparisons(additional)
    cols += new_cols
    pairs += new_pairs
    masks = {"all": pl.lit(True), "copy_qualified_v2": ~pl.col("exclude_from_strict_w1"), "tims": pl.col("all_tims"),
             "one_or_two_scans": pl.col("n_scans") <= 2, "heavy_ge550": pl.col("mass") >= 550}
    if exposure is not None:
        trained = json.loads(exposure.read_text())["fit"]
        historical_qids = trained["omni_kin2"]["ancestry"]["w1_copy"]["source"]["queries"]
        sealed_qids = {qid for arm in ("v1", "v2", "v3") for stream in ("solo", "donor")
                       for qid in trained[arm][stream]["w1_copy"]["source"]["queries"]}
        held = sorted(set(historical_qids) | sealed_qids)
        masks["copy_qualified_all"] = ~pl.col("qid").is_in(held)
        inputs.append(exposure)
    for pool in ("np", "pub", "e180"):
        masks[pool] = pl.col("pool") == pool
        masks[f"{pool}/C2"] = masks[pool] & (pl.col("cls") == "C2")
    formula = rows.filter("is_true").select("qid", "formula").unique()
    return {label: summaries(query_rr(q, slate, cols), masks, cols, pairs) for label, slate in (
        ("all_formulas", rows), ("truth_formula", rows.join(formula, on=["qid", "formula"], how="semi"))
    )} | {"stale": stale}, inputs


def np500(data: Path, include_parent: bool = False, additional: dict | None = None) -> tuple[dict, list[Path]]:
    additional = additional or {}
    root = data / NP500
    panel, qpath = frozen_panel(data / SIMDATA / "np500-native")
    q = pl.read_parquet(root / "query_list.parquet", columns=["qid", "formula"]).join(
        pl.read_parquet(qpath).select("qid"), on="qid", validate="1:1")
    masses = {f: formula_mass(parse_formula(f)) for f in q["formula"].unique()}
    q = q.with_columns(mass=pl.col("formula").replace_strict(masses))
    roster = pl.read_parquet(panel, columns=[*ID, "mkey", "is_true"])
    inputs = [root / "query_list.parquet", panel, qpath]
    cols, pairs = comparing(("kin", *SEALED_SCORES))
    parent = ()
    if include_parent or "v4_mle" in additional:
        cols += ("mle_total", "mle_mean")
        pairs += (("kin_total", "mle_total"), ("mle_mean", "kin_mean"), ("v2_mean", "mle_mean"))
        parent = (("mle", "kin2-mle-fp16", KIN / "ema_16400.pt"),)
    sealed_checkpoints = tuple((alias, *val) for alias, val in (SEALED_SCORES | additional).items()) + parent
    new_cols, new_pairs = v4_comparisons(additional)
    cols += new_cols
    pairs += new_pairs
    masks = {"all": pl.lit(True), "heavy_ge550": pl.col("mass") >= 550}
    both, reports = [], {}
    for label, original in (("right", "table"), ("perm", "table_perm")):
        archived, sealed = root / original, FIRST / "eval/np500-db" / label
        left, right = archived / "queries.parquet", sealed / "queries.parquet"
        if not pl.read_parquet(left).sort("qid").equals(pl.read_parquet(right).sort("qid")):
            raise ValueError(f"NP500 {label}: acquisition bags differ")
        rows = roster
        for alias, pack, name, ckpt in (
            ("kin", archived, "kin2", JOINT / "ema_2822.pt"),
            *((a, sealed, name, ckpt) for a, name, ckpt in sealed_checkpoints),
        ):
            frame, binding = channels(pack, alias, name, ckpt)
            if rows.join(frame.select(ID), on=ID, how="anti").height:
                raise ValueError(f"NP500 {label}/{name} omits a frozen key")
            rows = rows.join(frame, on=ID, validate="1:1")
            inputs.extend(binding)
        if len(rows) != 303_162 or len(q) != 500:
            raise ValueError(f"NP500 {label}: physical roster changed")
        per = query_rr(q, with_swaps(rows), cols)
        reports[label] = summaries(per, masks, cols, pairs)
        both.append(per.select("qid", "mass", *cols).rename({c: f"{c}_{label}" for c in cols}))
        inputs.extend((left, right))
    wide = both[0].join(both[1].drop("mass"), on="qid", validate="1:1")
    contrasts = tuple(f"{a}_{c}" for a in ("kin", *SEALED_SCORES) for c in ("mean", "ll", "r", "total"))
    # Paired bootstrap of right minus permuted RR, using the same query draw in each arm.
    from scripts.analog_ctx.report import read_summary

    comparisons = tuple((f"{a}_{c}", f"kin_{c}") for a in SEALED_SCORES for c in ("mean", "ll", "r", "total"))
    if parent:
        contrasts += ("mle_mean", "mle_total")
        comparisons += (("mle_mean", "kin_mean"), ("v2_mean", "mle_mean"), ("kin_total", "mle_total"))
    contrasts += new_cols
    comparisons += new_pairs
    wide = wide.select("qid", "mass", *((pl.col(c + "_right") - pl.col(c + "_perm")).alias(c) for c in contrasts))
    reports["right_minus_perm_rr"] = {m: read_summary(wide.filter(v), contrasts, comparisons) for m, v in masks.items()}
    return reports, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("w1", "np500"), required=True)
    parser.add_argument("--exposure", type=Path, help="add the common copy-qualified W1 subset from the exact replay")
    parser.add_argument("--include-parent", action="store_true", help="include the separately scored NP500 MLE parent")
    parser.add_argument("--v4-parent", type=Path, help="add the fixed Omni V4 likelihood-only precursor")
    parser.add_argument("--v4-joint", type=Path, help="add the final Omni V4 native fit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.exposure and args.panel != "w1") or (args.include_parent and args.panel != "np500"):
        parser.error("--exposure applies to W1 and --include-parent applies to NP500")
    data = Path("data")
    additional = v4_arms(args.v4_parent, args.v4_joint)
    with usage.Scope() as scope:
        result, paths = (w1(data, args.exposure, additional) if args.panel == "w1" else
                         np500(data, args.include_parent, additional))
        digests = {str(path): receipt.file_digest(path) for path in dict.fromkeys(paths)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, {"panel": args.panel, "groups": result, "inputs": digests, "usage": scope.report()})


if __name__ == "__main__":
    main()
