"""Retrospectively price the sealed union under fixed reader order and canonical slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_core_search.pool import BASE, PANELS, SCRATCH
from scripts.c3_rerank.pool import ID, PORTFOLIO, numeric
from scripts.c3_rerank.report import check, db_scores, get_scores, rr, slot_scores
from scripts.iso_unified.evaluate import paired


def rankings(rows: pl.DataFrame, include_forward: bool) -> tuple[pl.DataFrame, tuple[str, ...]]:
    parts = ["writer", "omni"]
    if include_forward:
        parts.append("forward")
    score = {c: 1. / (10. + pl.col(c).rank("average", descending=True).over("qid")) for c in parts}
    score["writer"] = 1. / (10. + pl.col("writer_rank").rank("ordinal").over("qid"))
    arms = {**{v: pl.col(v) for v in parts}, "writer_omni": score["writer"] + score["omni"]}
    if include_forward:
        arms |= {"writer_forward": score["writer"] + score["forward"],
                 "triple": pl.sum_horizontal(*(score[c].fill_null(0.) for c in parts))}
    return rows.with_columns(*(expr.alias(name) for name, expr in arms.items())), tuple(arms)


def read_orders(rows: pl.DataFrame, meta: pl.DataFrame, db: pl.DataFrame, forward: bool):
    rows, arms = rankings(rows.sort("qid", "writer_rank"), forward)
    keep = ["qid", "key", "writer"]
    pieces = []
    for frame in rows.partition_by("qid", maintain_order=True):
        pieces.append(frame.select("qid", "key", *(
            pl.Series(name, slot_scores(frame, name)) for name in arms)))
    slots = pl.concat(pieces)
    results = {}
    for name in arms:
        generated = rr(rows, meta, name)
        issued = rr(pl.concat([db, slots.select("qid", "key", writer=pl.col(name))]), meta, "writer")
        results[name] = issued
        results[name + "_generated"] = generated
    truth = rows.join(meta.select("qid", "truth_key"), on="qid", validate="m:1").filter(
        pl.col("key") == pl.col("truth_key"))
    results["db_only"] = rr(pl.concat([db, truth.select(keep)]), meta, "writer")
    return results, truth


def verify_forward(root: Path, rows: pl.DataFrame, paths: dict) -> pl.DataFrame:
    source = root / "forward/scores.json"
    prep = root / "forward-prep/preparation.json"
    prep_meta = json.loads(prep.read_text())
    proof = json.loads(source.read_text())
    bound = []
    for panel in PANELS:
        marker = check(root / "forward" / f"{panel}.json", proof["panels"][panel])
        record = json.loads(marker.read_text())
        if any(record["binding"][role] != prep_meta["panels"][panel][role] for role in ("stage", "peaks")):
            raise ValueError("Forward scores address another physical panel")
        result = check(root / "forward" / f"{panel}.parquet", record["output"])
        bound.append(pl.read_parquet(result).select(*ID, forward=numeric(pl.col("forward_v3_ll"))))
        paths[f"forward_{panel}"] = result
    staged = check(root / "forward-prep/fit-seen.parquet", prep_meta["fit_seen"])
    raw = pl.concat(bound).cast(rows.select(ID).schema)
    if raw.select(ID).is_duplicated().any() or raw.join(rows, on=ID, how="anti").height:
        raise ValueError("Forward emitted an unknown generated candidate")
    paths.update(forward_scores=source, forward_preparation=prep, forward_fit_seen=staged)
    return (rows.join(raw, on=ID, how="left", validate="1:1").join(
        pl.read_parquet(staged), on=ID, how="left", validate="1:1"))


def run(root: Path, include_forward: bool):
    directory = root / "pool"
    pool = directory / "pool.json"
    manifest = json.loads(pool.read_text())
    paths = {"pool": pool, "original_results": BASE / "report-omni/report.json"}
    original = json.loads(paths["original_results"].read_text())["results"]
    with usage.Scope() as scope:
        rows, _ = get_scores(
            pl.read_parquet(check(directory / "pool.parquet", manifest["outputs"]["pool.parquet"])),
            [root / "omni"], directory, paths,
        )
        if include_forward:
            rows = verify_forward(root, rows, paths)
        out = root / ("report" if include_forward else "report-omni")
        out.mkdir()
        arrays, results, ordered = [], {}, []
        for panel, (family, _) in PANELS.items():
            labels = Path("data") / PORTFOLIO / f"{panel}_meta.parquet"
            paths[f"{panel}_labels"] = check(labels, manifest["inputs"][f"{panel}_coordinates"])
            meta = (pl.read_parquet(labels).select(pl.col("qid").cast(pl.UInt32), "pool",
                                                    pl.col("key").alias("truth_key")).sort("qid"))
            if panel == "clean_z":
                meta = meta.filter(pool="z_np")
            union_rows = rows.filter(panel=panel)
            prediction, _ = rankings(union_rows, include_forward)
            primary = "triple" if include_forward else "writer_omni"
            ordered.append(prediction.select(pl.lit(family).alias("panel"), "qid", "key", "smiles", "formula",
                                             pl.col("writer").alias("writer_canon"),
                                             pl.col("original_rank").alias("writer_rank"), "core_rank",
                                             pl.col(primary).alias("search_score")))
            pos = union_rows.join(meta, on="qid", validate="m:1").filter(pl.col("key") == pl.col("truth_key"))
            db = db_scores(Path("data"), panel, meta, pos.select("qid"), paths)
            expanded, new = read_orders(union_rows, meta, db, include_forward)
            initial, old = read_orders(union_rows.filter(pl.col("original_rank").is_not_null()), meta, db, include_forward)
            raw_reach_path = (Path("data") / PORTFOLIO / f"{panel}_w0p00_reach.parquet")
            paths[f"{panel}_writer_raw_reach"] = raw_reach_path
            raw = pl.read_parquet(raw_reach_path).cast({"qid": pl.UInt32}).filter(pl.col("rank_cond").is_not_null())
            new_full = new.join(raw.select("qid"), on="qid", how="anti")
            old_seen = np.isin(meta["qid"].to_numpy(), old["qid"].to_numpy())
            full_seen = np.isin(meta["qid"].to_numpy(), new_full["qid"].to_numpy())
            total = len(meta)
            results[family] = {
                "queries": total, "writer_reached": len(old), "union_reached": len(new),
                "union_new_over_512_draws": len(new_full),
                "finite": {v: int(union_rows[v].is_finite().fill_null(False).sum())
                           for v in ("writer", "omni", "forward") if v in union_rows.columns},
                "historical_writer_omni": original[panel]["48"]["all" if panel == "np500" else family]["mrr"]["omni_rrf"],
                "baseline": {k: float(v.mean()) for k, v in initial.items()},
                "union": {k: float(v.mean()) for k, v in expanded.items()},
                "paired": {k: paired(expanded[k] - initial[k], meta["qid"].to_numpy()) for k in expanded},
                "new_full_draw_truth_contribution": float(expanded[primary][full_seen].sum() / total),
                "matched_existing_truth_delta": float((expanded[primary] - initial[primary])[old_seen].sum() / total),
            }
            if include_forward:
                unseen, _ = read_orders(union_rows.filter(~pl.col("fit_seen")), meta, db, include_forward)
                results[family]["candidate_unseen"] = {"removed": int(union_rows["fit_seen"].sum()),
                                                      "mrr": {k: float(v.mean()) for k, v in unseen.items()}}
            arrays.append(meta.select("qid").with_columns(pl.lit(family).alias("panel"),
                *(pl.Series("baseline_" + k, v) for k, v in initial.items()),
                *(pl.Series("union_" + k, v) for k, v in expanded.items())))
        pl.concat(arrays).write_parquet(out / "per-query.parquet")
        pl.concat(ordered).write_parquet(out / "ranked.parquet")
        proof = receipt.receipt(paths, {"scope": scope.report(), "formula": "supplied", "rrf_offset": 10})
        proof["results"] = results
        proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.iterdir()}
        receipt.write(out / "report.json", proof)
    print(json.dumps({p: {k: v for k, v in result.items() if k != "paired"} for p, result in results.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRATCH)
    parser.add_argument("--forward", action="store_true")
    args = parser.parse_args()
    run(args.root, args.forward)


if __name__ == "__main__":
    main()
