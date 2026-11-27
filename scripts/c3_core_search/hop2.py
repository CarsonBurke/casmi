"""Verify exact new second-hop proposals and price them under a fixed slot budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_core_search.pool import CORE, PANELS, SCRATCH
from scripts.c3_core_search.readers import evidence, read
from scripts.c3_rerank import native, score
from scripts.c3_rerank.exposure import OMNI
from scripts.c3_rerank.pool import ID, PORTFOLIO, RAW
from scripts.c3_rerank.report import check, db_scores, get_scores, rr
from scripts.iso_unified.evaluate import paired

WIDTH = 16
PHYSICAL = ("qid", "ik14", "smiles", "formula")


def nominees(decoded: pl.DataFrame, previous: pl.DataFrame) -> pl.DataFrame:
    if (decoded.select("qid", "ik14").is_duplicated().any()
            or decoded.select(*PHYSICAL, "draws", "core_count").null_count().sum_horizontal().item()
            or not decoded["ik14"].str.contains(r"^[A-Z]{14}$").all()
            or (decoded["core_count"] < 1).any() or (decoded["draws"] < decoded["core_count"]).any()):
        raise ValueError("canonical decoder returned an invalid drawing, support or identity")
    return (decoded.join(previous.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
            .sort("qid", "core_count", "draws", "ik14", descending=[False, True, True, False])
            .with_columns(writer_rank=pl.col("ik14").cum_count().over("qid"), key=pl.col("ik14"))
            .filter(pl.col("writer_rank") <= WIDTH).select(*PHYSICAL, "key", "writer_rank", "draws", "core_count"))


def prepare(root: Path, workers: int) -> None:
    union, proof, roster = evidence(root)
    hops, out = root / "hop2", root / "hop2-verification"
    source = check(root / "pool/pool.parquet", union["outputs"]["pool.parquet"])
    previous = pl.read_parquet(source)
    bound = {"archive": source, "acquisitions": root / "pool/queries.parquet",
             "exposure": check(root / "omni-admission.json", read(root / "omni/scores.json")["inputs"]["admission"])}
    bound |= {"formula": root / "hop2-formula/formula.json", "pack": hops / "pack.json",
              "selection": root / "hop2-selection/selection.json", "ranking": root / "report-omni/report.json"}
    formula, pack_card, selection, ranking = (read(bound[k]) for k in ("formula", "pack", "selection", "ranking"))
    formula_path = check(root / "hop2-formula/formulas.parquet", formula["outputs"]["formulas.parquet"])
    if (formula["inputs"]["acquisitions"] != union["outputs"]["queries.parquet"]
            or pack_card["config"] != {"arm": "generated", "format": "c3-core-search-pack-v1"}
            or pack_card["inputs"]["selection"] != receipt.file_digest(bound["selection"])
            or selection["config"]["formula_scope"] != "independent_roster"
            or selection["inputs"]["formula_roster"] != receipt.file_digest(formula_path)
            or selection["inputs"]["ranked"] != ranking["outputs"]["ranked.parquet"]):
        raise ValueError("second-hop input does not bind the independent formula and ranked core selection")
    formulas = pl.read_parquet(formula_path)
    staged = []
    for panel, (family, _) in PANELS.items():
        seal = bound[f"{family}_canonical"] = hops / f"{family}_cands.json"
        canon = read(seal)
        if (canon["config"]["format"] != "c3-hop2-candidates-v1" or canon["config"]["panel"] != family
                or canon["inputs"]["query_roster"] != receipt.file_digest(bound["acquisitions"])
                or canon["inputs"]["pack"] != receipt.file_digest(bound["pack"])
                or canon["inputs"]["draws"] != receipt.file_digest(hops / f"{family}_draws.json")):
            raise ValueError(f"{panel} canonical output cites another generation")
        path = bound[family] = check(hops / f"{family}_cands.parquet", canon["output"])
        rows = pl.read_parquet(path, columns=[*PHYSICAL, "draws", "core_count"]).cast(
            {"qid": previous.schema["qid"]})
        subset = formulas.filter(panel=family).select("qid", "formula")
        if rows.join(subset, on=["qid", "formula"], how="anti").height:
            raise ValueError(f"{panel} returned a drawing outside the measured requests")
        staged.append(nominees(rows, previous.filter(panel=panel)).with_columns(panel=pl.lit(panel)))
    rows = pl.concat(staged)
    selected_queries = roster.join(rows.select("panel", "qid").unique(), on=["panel", "qid"], how="semi")
    pool = out / "pool"
    pool.mkdir(parents=True)
    rows.write_parquet(pool / "pool.parquet")
    selected_queries.write_parquet(pool / "queries.parquet")
    card = receipt.receipt(bound, {"format": "frozen-c3-proposals-v1", "native_width": WIDTH})
    card["outputs"] = {name: receipt.file_digest(pool / name) for name in ("pool.parquet", "queries.parquet")}
    receipt.write(pool / "pool.json", card)
    if not set(rows["panel"].unique()) <= set(proof["config"]["qualified"]["omni"]):
        raise ValueError("second hop exceeds the exposure-qualified reader roster")
    receipt.write(out / "admission.json", receipt.receipt({"omni": OMNI, "pool": pool / "pool.json"}, {
        "qualified": {"omni": [panel for panel in PANELS if panel in rows["panel"]]},
    }))
    for panel in PANELS:
        expected = rows.filter(panel=panel).height
        if expected:
            packed = native.pack(pool, panel, Path("data") / RAW[panel], out / "native" / panel, workers=workers)
            if packed["scored_rows"] != expected or packed["unsupported_scans"]:
                raise ValueError(f"{panel} physical pack dropped a nominated candidate or acquisition")


def fixed_slots(previous: pl.DataFrame, additions: pl.DataFrame) -> pl.DataFrame:
    """Rank with the same finite canonical slots before and after adding new keys."""
    slots = previous.filter(pl.col("omni_ll").is_finite() & pl.col("writer").is_finite()).group_by("qid").agg(
        pl.col("writer").sort(descending=True).alias("slots")).explode("slots", empty_as_null=False).with_columns(
            ordinal=pl.col("slots").cum_count().over("qid"))
    base = previous.filter(pl.col("omni_ll").is_finite() & pl.col("writer").is_finite()).select(
        "qid", "key", "omni_ll")
    retained = (pl.concat([base, additions.select(base.columns).filter(pl.col("omni_ll").is_finite())])
                .sort("qid", "omni_ll", "key", descending=[False, True, False])
                .with_columns(ordinal=pl.col("key").cum_count().over("qid"))
                .join(slots, on=["qid", "ordinal"], validate="1:1"))
    return retained.select("qid", "key", writer=pl.col("slots"))


def labels_and_db(root: Path, panel: str, family: str, joined: pl.DataFrame, paths: dict):
    union = read(root / "pool/pool.json")
    truth = Path("data") / PORTFOLIO / f"{panel}_meta.parquet"
    paths[f"{panel}_truth"] = check(truth, union["inputs"][f"{panel}_coordinates"])
    meta = (pl.read_parquet(truth).select(pl.col("qid").cast(pl.UInt32), "pool",
                                          pl.col("key").alias("truth_key")).sort("qid"))
    if panel == "clean_z":
        meta = meta.filter(pool=family)
    hit = joined.join(meta, on="qid", validate="m:1").filter(pl.col("key") == pl.col("truth_key"))
    rivals = db_scores(Path("data"), panel, meta, hit.select("qid"), paths)
    return meta, hit, rivals


def report(root: Path) -> None:
    verify = root / "hop2-verification"
    paths = {"first": root / "pool/pool.json", "second": verify / "pool/pool.json"}
    first, _ = get_scores(pl.read_parquet(check(root / "pool/pool.parquet",
                                                read(paths["first"])["outputs"]["pool.parquet"])),
                          [root / "omni"], root / "pool", paths)
    late_paths = {}
    second, _ = get_scores(pl.read_parquet(check(verify / "pool/pool.parquet",
                                                 read(paths["second"])["outputs"]["pool.parquet"])),
                           [verify / "omni"], verify / "pool", late_paths)
    paths.update({f"hop2_{name}": path for name, path in late_paths.items()})
    if not second["omni_ll"].is_finite().fill_null(False).all() or second.join(first, on=ID, how="semi").height:
        raise ValueError("second-hop verification is missing a score or repeats a first-hop key")
    results = {}
    with usage.Scope() as scope:
        for panel, (family, _) in PANELS.items():
            before = first.filter(panel=panel)
            extra = second.filter(panel=panel)
            columns = ("qid", "key", "omni_ll")
            expanded = pl.concat([before.select(*columns), extra.select(*columns)])
            meta, hit, rivals = labels_and_db(root, panel, family, expanded, paths)
            writer_path = Path("data") / PORTFOLIO / f"{panel}_w0p00_reach.parquet"
            core_path = CORE / f"{family}_cands.parquet"
            paths[f"{panel}_full_writer"], paths[f"{panel}_full_core"] = writer_path, core_path
            seen_writer = pl.read_parquet(writer_path, columns=["qid", "rank_cond"]).filter(
                pl.col("rank_cond").is_not_null()).select(pl.col("qid").cast(meta.schema["qid"]))
            seen_core = pl.read_parquet(core_path, columns=["qid", "ik14"]).cast({"qid": meta.schema["qid"]}).join(
                meta.select("qid", "truth_key"), left_on=("qid", "ik14"), right_on=("qid", "truth_key"), how="semi"
            ).select("qid")
            old = hit.join(before.select("qid", "key"), on=["qid", "key"], how="semi")
            added = hit.join(old.select("qid", "key"), on=["qid", "key"], how="anti")
            prior_truths = pl.concat([seen_writer, seen_core]).unique()
            novel = added.join(prior_truths, on="qid", how="anti")
            canonical_path = root / "hop2" / f"{family}_cands.parquet"
            canonical_seal = root / "hop2" / f"{family}_cands.json"
            paths[f"{panel}_hop2_canonical_receipt"] = canonical_seal
            paths[f"{panel}_hop2_canonical"] = check(canonical_path, read(canonical_seal)["output"])
            all_hop2_hits = pl.read_parquet(canonical_path, columns=["qid", "ik14"]).cast(
                {"qid": meta.schema["qid"]}
            ).join(meta.select("qid", "truth_key"), left_on=("qid", "ik14"),
                   right_on=("qid", "truth_key"), how="semi")
            before_k16 = all_hop2_hits.join(prior_truths, on="qid", how="anti")
            value0 = rr(pl.concat([rivals, fixed_slots(before, extra.head(0))]), meta, "writer")
            value1 = rr(pl.concat([rivals, fixed_slots(before, extra)]), meta, "writer")
            results[family] = {
                "queries": meta.height, "hopped_queries": extra["qid"].n_unique(), "new_candidates": extra.height,
                "reach_before": old.height, "reach_after_k16_additions": hit.height, "new_truths_neither_full_archive": novel.height,
                "new_truths_before_nomination_cap": before_k16.height,
                "generated_mrr25": [float(rr(t, meta, "omni_ll").mean()) for t in (before, expanded)],
                "fixed_slots_mrr25": [float(value0.mean()), float(value1.mean())],
                "paired": paired(value1 - value0, meta["qid"].to_numpy()),
                "top25_losses": int(np.count_nonzero((value0 > 0) & (value1 == 0))),
                "new_truth_qids": added["qid"].to_list(), "genuinely_new_truth_qids": novel["qid"].to_list(),
            }
        sealed = receipt.receipt(paths, {"scope": scope.report(), "score": "Omni V4 additive likelihood", "width": WIDTH})
        receipt.write(verify / "report.json", sealed | {"results": results})
    print(json.dumps(results), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("prepare", "score", "report"))
    cli.add_argument("--root", type=Path, default=SCRATCH)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    root, verify = args.root, args.root / "hop2-verification"
    if args.operation == "prepare":
        prepare(root, args.workers)
    elif args.operation == "score":
        score.run(verify / "pool", verify / "native", verify / "admission.json", OMNI, "omni", verify / "omni")
    else:
        report(root)


if __name__ == "__main__":
    main()
