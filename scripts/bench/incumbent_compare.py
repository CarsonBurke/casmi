"""Read stage outcomes from a finished fresh shortlist replay without model calls."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

SHORTLIST_CHANNELS = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max",
                      "lib_sim_max", "lib_sim_mean", "lib_frag_max",
                      "ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1")
FORWARD_CHANNELS = ("fwd_ll", "fwd_explained", "fwd_readout")


def issued_rr(bags: pl.DataFrame, issued: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    from casmi.metric import MAX_RANK, rank_of_key

    guesses = issued.explode("smiles", empty_as_null=False).join(
        keys, on="smiles", how="left", validate="m:1", maintain_order="left",
    )
    guesses = guesses.group_by("qid").agg(pl.col("key").head(MAX_RANK).alias("guesses"))
    rows = bags.join(guesses, on="qid", how="left", validate="1:1", maintain_order="left")
    ranks = [rank_of_key(guesses or [], key) for key, guesses in rows.select("key", "guesses").iter_rows()]
    return pl.DataFrame({"qid": rows["qid"], "rank": pl.Series(ranks, dtype=pl.UInt8)})


def compare(args, out, *, with_writer: bool = True, with_forward: bool = True, standalone: bool = False) -> dict:
    from incumbent_projection import np_mass_window, panel_answers

    from casmi.submit import top_answers

    root = args.work
    bags = panel_answers(args.test).filter(pl.col("qid").is_between(args.start, args.stop - 1))
    selected = getattr(args, "query_ids", None)
    if selected is not None:
        bags = bags.filter(pl.col("qid").is_in(selected.implode()))
    stage1 = pl.read_parquet(root / "shortlist/stage1.parquet", columns=["qid", "ik14", "smiles", "score"])
    stage2 = pl.read_parquet(root / "rank-stage2/stage2.parquet", columns=stage1.columns)
    channels = SHORTLIST_CHANNELS if standalone else ()
    shortlist_path = root / "shortlist/shortlist.parquet"
    available = pl.read_parquet_schema(shortlist_path)
    channels = tuple(c for c in channels if c in available)
    shortlist = pl.read_parquet(shortlist_path, columns=["qid", "ik14", "formula", "smiles", *channels])
    keys = ["qid", "ik14"]
    scope = shortlist.join(bags.select("qid", "formula", pl.col("key").alias("truth")), on=["qid", "formula"], how="inner")
    scores = {"F_rr": with_forward, "c2_q_rr": with_writer}
    for enabled, path, field in ((with_forward, "readout/forward-readout.parquet", "fwd_readout"),
                                 (with_writer, "writer/rows.parquet", "writer")):
        if enabled:
            scope = scope.join(pl.read_parquet(root / path, columns=[*keys, field]), on=keys, how="left", validate="1:1")
        else:
            scope = scope.with_columns(pl.lit(None, pl.Float64).alias(field))
    if standalone and with_forward:
        fields = FORWARD_CHANNELS[:-1]
        peaks = pl.read_parquet(root / "stage2/forward.parquet", columns=[*keys, *fields])
        scope = scope.join(peaks, on=keys, how="left", validate="1:1")
        channels += FORWARD_CHANNELS
    stages = {"stage1": top_answers(stage1, "score", args.workers), "stage2": top_answers(stage2, "score", args.workers)}
    if with_writer:
        fused = stage2.update(pl.read_parquet(root / "writer/fused-shortlist.parquet"), on=keys)
        stages["fused"] = top_answers(fused, "score", args.workers)
    stages["issued"] = pl.read_parquet(root / "issue/issued.parquet")
    smiles = pl.concat([scope["smiles"], *(rows["smiles"].explode(empty_as_null=False) for rows in stages.values())])
    smiles = smiles.drop_nulls().unique()
    # Keep the frozen issue order and evaluate it with the benchmark's stereo-free identities.
    source = Path(__file__).resolve().parents[2] / "src"
    resolver = Path(__file__).with_name("incumbent_projection.py")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        drawings, keys_file = Path(tmp) / "smiles.parquet", Path(tmp) / "keys.parquet"
        shortlist_scores, conditional = Path(tmp) / "shortlist.parquet", Path(tmp) / "conditional.parquet"
        smiles.to_frame().write_parquet(drawings)
        scope.write_parquet(shortlist_scores)
        stats = subprocess.check_output([
            sys.executable, str(resolver), str(drawings), str(keys_file), "--workers", str(args.workers),
            "--shortlist", str(shortlist_scores), "--conditional", str(conditional),
            "--data", str(args.test.parents[3]),
            *(("--channels", *channels) if channels else ()),
        ], env={**os.environ, "PYTHONPATH": str(source)}, text=True)
        metric = pl.read_parquet(keys_file)
        conditional_rr = pl.read_parquet(conditional)
    slots = pl.read_parquet(root / "issue/issued-slots.parquet")
    slots.join(metric.rename({"key": "metric_key"}), on="smiles", validate="m:1", maintain_order="left").write_parquet(
        out / "issued-slots.parquet",
    )
    per_query = bags.select("qid", "panel_qid", "molecule_id")
    for name, table in stages.items():
        per_query = per_query.join(issued_rr(bags, table, metric).rename({"rank": f"{name}_rank"}), on="qid", validate="1:1")
    per_query = per_query.join(conditional_rr, on="qid", how="left", validate="1:1")
    per_query = per_query.with_columns(
        *[(1.0 / pl.col(f"{name}_rank")).fill_null(0).alias(f"{name}_rr") for name in stages],
        *(pl.col(f"channel_{c}_rr").fill_nan(0).fill_null(0) for c in channels),
        *(pl.col(f"channel_{c}_truth_scored").fill_null(False) for c in channels),
    ).sort("qid")
    rr_columns = [f"{name}_rr" for name in stages] + [name for name, enabled in scores.items() if enabled]

    def summarize(frame):
        return {"queries": len(frame), "rr": frame.select(pl.col(rr_columns).mean()).row(0, named=True),
                "top1": {name: int((frame[f"{name}_rank"] == 1).sum()) for name in stages},
                "conditional_truth_retrieved": int(frame["F_rr"].is_not_null().sum()),
                "correct_stage1_heads": int((frame["stage1_rank"] == 1).sum()),
                "correct_stage1_heads_retained": int(((frame["stage1_rank"] == 1) & (frame["stage2_rank"] == 1)).sum())}

    result = summarize(per_query) | {"conditional_rows": int(stats.splitlines()[-1])}
    if standalone:
        result["channels"] = list(channels)
        result["channel_scope"] = "truth-formula stage-1 shortlist, every selected query in denominator"
    if selected is not None and args.arm == "np-series":
        window, signature = np_mass_window(args.data)
        per_query = per_query.join(window, on="panel_qid", how="left", validate="1:1", maintain_order="left")
        if per_query["truth_in_window"].null_count():
            raise ValueError("the requested NP development bags lack nominal precursor windows")
        result.update(in_window=summarize(per_query.filter("truth_in_window")), window_source=signature)
    per_query.drop(*(name for name, enabled in scores.items() if not enabled)).write_parquet(out / "per-query.parquet")
    return result
