"""Audit exact W1 nomination loss and the historical evidence upstream of it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, receipt, usage
from casmi.cache import write_durable
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.setrank_nomination import nominate_many
from scripts.iso_unified.evaluate import apply_2q, attach, expected_rr, read_oof
from scripts.setrank.current_w1 import ID, QUERY_META, ROWS, current_rows
from scripts.setrank.union_w1 import ARCHIVES, CHANNELS, KEYS, prefix

K = 128
EXPANSIONS = (8, 16, 32)
RESERVE = 16
SET = Path("tmp/setrank_20261124")
RANKER = Path("tmp/ranker_20261121")
HELD = Path("tmp/iso_unified_20261124/eval/w1/eval.json")
POOL = Path("eval_v2g/pool.parquet")
POOL_RECEIPT = Path("bench/full_c2_keys/v1/binding.json")
MANIFEST = Path("eval_lists/v1/queries.parquet")
WRITES = Path("tmp/denovo_20261119/per_query.parquet")
FAITHFUL = ("w1_e_m1_2q", "w1_e_m1_noprov_2q")
CATALOGUE_ARRAYS = ("skel", "group_off", "group_formula", "key", "key_rows")


def candidate_arms(rows: pl.DataFrame, base: pl.DataFrame, with_forward: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Forward slots are filled only with finite, unique identities outside the frozen union."""
    base = base.select(*ID, "mkey", "formula", "nomination_rank")
    novel = (rows.filter(pl.col("fwd_ll").is_finite())
             .join(base.select(KEYS), on=KEYS, how="anti")
             .sort(["qid", "fwd_ll", "mkey", "ik14"], descending=[False, True, False, False])
             .unique(KEYS, keep="first", maintain_order=True)
             .group_by("qid", maintain_order=True).head(max(EXPANSIONS))
             .select(*ID, "mkey", "formula")
             .with_columns(nomination_rank=K + pl.col("ik14").cum_count().over("qid")))
    reserved = prefix(novel, RESERVE)
    reserve_counts = reserved.group_by("qid").len(name="_new")
    trimmed = (base.join(reserve_counts, on="qid", how="left")
               .filter(pl.col("nomination_rank") <= K - pl.col("_new").fill_null(0)).drop("_new"))
    return {"union128": base, "five128": with_forward.select(base.columns),
            "reserve16": pl.concat([trimmed, reserved]),
            **{f"append{n}": pl.concat([base, prefix(novel, n)]) for n in EXPANSIONS}}


def sign(path: Path, expected: dict, known: dict[str, dict], name: str) -> None:
    if name not in known:
        known[name] = receipt.file_digest(path)
    if known[name] != expected:
        raise ValueError(f"archived source mismatch for {name}: {path}")


def load(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, pl.DataFrame], dict, dict, dict]:
    """Bind native candidates, replay nomination and reproduce exact frozen draws."""
    queries, rows, inputs, _ = current_rows(data)
    archive = data / SET / "w1-union.json"
    original = json.loads(archive.read_text())
    archived_rows = data / SET / "w1-union-top128-diagnostic.parquet"
    held = json.loads((data / HELD).read_text())
    physical = pl.read_parquet(data / ROWS, columns=ID)
    for name, (p, channels) in ARCHIVES.items():
        source = data / p
        scores = pl.read_parquet(source, columns=[*ID, *channels])
        if not scores.select(ID).equals(physical):
            raise ValueError(f"{name} does not reproduce the native physical order")
        rows = rows.join(scores, on=ID, how="left", validate="1:1")
        inputs[name] = source
    digests = {}
    for name, path in inputs.items():
        sign(path, original["binding"]["inputs"][name], digests, name)
    sign(archived_rows, original["slate"], digests, "union")
    sign(archived_rows, held["inputs"]["union"], digests, "union")
    inputs.update(union=archived_rows, union_receipt=archive, held=data / HELD)
    rows = rows.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in ("anb_wmean", "lib_sim_max"))
    picks = nominate_many(rows, {"base": CHANNELS, "forward": (*CHANNELS, "fwd_ll")})
    ids = [*ID, "mkey", "formula", "source", "row", "nomination_rank"]
    if not picks["base"].select(ids).equals(pl.read_parquet(archived_rows, columns=ids)):
        raise ValueError("the four-reader union did not reproduce its archived physical selection")
    arms = candidate_arms(rows, picks["base"], picks["forward"])
    queries = attach(queries.drop("scans"), pl.read_parquet(data / QUERY_META, columns=[
        "qid", "truth_key", "truth_formula", "member", "smiles"]), ("qid",))
    if not queries["truth_key"].equals(queries["metric_key"]):
        raise ValueError("W1 truth key changed between query manifests")
    return queries, rows, arms, held, inputs, digests


def membership(queries: pl.DataFrame, rows: pl.DataFrame, name: str) -> pl.DataFrame:
    stage = (rows.join(queries.select("qid", "metric_key", "truth_formula"), on="qid", validate="m:1")
             .group_by("qid").agg((pl.col("mkey") == pl.col("metric_key")).any().alias(name + "_hit"),
                                  (pl.col("formula") == pl.col("truth_formula")).any().alias(name + "_formula"),
                                  pl.len().alias(name + "_length")))
    return (queries.join(stage, on="qid", how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col(name + "_hit", name + "_formula").fill_null(False),
                          pl.col(name + "_length").fill_null(0)))


def raw_pool_witness(path: Path, queries: pl.DataFrame) -> pl.DataFrame:
    """Read the archived exact-key labels on the historical pool's same-formula scope."""
    formula = queries.lazy().select("qid", "truth_formula")
    db = pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus").fill_null(False)
    generated = pl.any_horizontal("generated", "guided").fill_null(False)
    hit = pl.col("is_true").fill_null(False)
    data = (pl.scan_parquet(path).select("qid", "formula", "is_true", "generated", "guided", "in_library",
                                       "in_pubchem", "in_coconut", "in_lotus")
            .join(formula, on="qid", how="inner")
            .group_by("qid").agg(
                (pl.col("truth_formula") == pl.col("formula")).any().alias("pool_truth_formula"),
                hit.any().alias("pool_hit"), (hit & db).any().alias("pool_db_hit"),
                (hit & generated).any().alias("pool_gen_hit"),
                (hit & pl.col("in_library").fill_null(False)).any().alias("pool_library_hit"))
            .collect(engine="streaming"))
    return (queries.select("qid").join(data, on="qid", how="left", validate="1:1")
            .with_columns(pl.exclude("qid").fill_null(False)))


def catalogue_witness(queries: pl.DataFrame, store: IsomerStore, workers: int) -> pl.DataFrame:
    """Exact key comparisons only on the store rows sharing a target's cached skeleton."""
    skel = chem.skeletons(queries["smiles"].to_list(), workers)
    target = queries.select("qid", "truth_formula", "truth_key").with_columns(
        skel=pl.Series(skel), wanted_group=pl.Series([_formula_group(store, s) for s in queries["truth_formula"]],
                                                     dtype=pl.Int64))
    wanted = np.unique(skel[skel != 0])
    found: list[np.ndarray] = []
    if len(wanted):
        for lo in range(0, len(store), 1 << 20):
            digest = store.skel[lo:lo + (1 << 20)]
            index = np.searchsorted(wanted, digest).clip(max=len(wanted) - 1)
            found.append(lo + np.flatnonzero(wanted[index] == digest))
    rows = np.concatenate(found) if found else np.empty(0, np.int64)
    keys = store.metric_keys(rows, workers) if len(rows) else np.empty(0, "S14")
    lookup = pl.DataFrame({"skel": store.skel[rows], "truth_key": np.char.decode(keys, "ascii"),
                           "row": rows, "actual_group": store.group_of(rows)})
    hits = (target.filter(pl.col("skel") != 0).join(lookup, on=["skel", "truth_key"])
            .group_by("qid").agg(
                pl.len().alias("catalogue_drawings"), pl.col("row").min().alias("catalogue_first_row"),
                (pl.col("wanted_group") == pl.col("actual_group")).any().alias("catalogue_same_formula")))
    return (target.select("qid", catalogue_checked=pl.col("skel") != 0)
            .join(hits, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("catalogue_drawings").fill_null(0), pl.col("catalogue_same_formula").fill_null(False)))


def _formula_group(store: IsomerStore, formula: str) -> int:
    try:
        return store.group(formula).index
    except KeyError:
        return -1


def attribute(per: pl.DataFrame) -> pl.DataFrame:
    native, pool, f = pl.col("native_hit"), pl.col("pool_hit"), pl.col("native_formula")
    return per.with_columns(
        loss_stage=pl.when(pl.col("union128_hit")).then(pl.lit("retained"))
        .when(native).then(pl.lit("nomination"))
        .when(pool & f).then(pl.lit("historical_pool_truth_under_issued_formula"))
        .when(pool & ~f).then(pl.lit("historical_pool_truth_formula_not_issued"))
        .when(pl.col("catalogue_same_formula")).then(pl.lit("catalogue_same_formula_historical_pool_no_hit"))
        .when(pl.col("catalogue_drawings") > 0).then(pl.lit("catalogue_other_formula_only"))
        .when(pl.col("catalogue_checked")).then(pl.lit("isomer_store_absent_historical_pool_no_hit"))
        .otherwise(pl.lit("catalogue_unresolved")))


def native_scores(data: Path, held: dict, inputs: dict, digests: dict) -> pl.DataFrame:
    rows = pl.read_parquet(data / ROWS, columns=[*ID, "formula"])
    writer = pl.read_parquet(inputs["library_and_forward"], columns=[*ID, "c2_q"])
    if not rows.select(ID).equals(writer.select(ID)):
        raise ValueError("writer evidence is out of native W1 order")
    sign(inputs["library_and_forward"], held["inputs"]["writer_q"], digests, "library_and_forward")
    sign(inputs["rows"], held["inputs"]["oof_rows"], digests, "rows")
    rows = rows.with_columns(writer["c2_q"])
    for arm, name in (("e-m1:mk", "w1_e_m1"), ("e-m1-noprov:mk", "w1_e_m1_noprov")):
        source = data / RANKER / "arms" / arm
        for role, file in (("fit", "fit.json"), ("predictions", "oof.npy")):
            label, path = name + "_" + role, source / file
            sign(path, held["inputs"][label], digests, label)
            inputs[label] = path
        rows = rows.with_columns(read_oof(rows, source, arm, name))
        rows = rows.with_columns(apply_2q(rows, name, "c2_q", name + "_2q"))
    return rows.select(*ID, *FAITHFUL)


def read_ranks(queries: pl.DataFrame, arms: dict, scores: pl.DataFrame) -> pl.DataFrame:
    bags = queries.select(bag_id="qid", truth_key="metric_key")
    out = bags.select(pl.col("bag_id").alias("qid"))
    for name, candidates in arms.items():
        chosen = (candidates.select(*ID, "mkey").join(scores, on=ID, how="left", validate="1:1")
                  .with_columns(bag_id=pl.col("qid"), key=pl.col("mkey"))
                  .join(bags, on="bag_id", validate="m:1")
                  .with_columns(is_true=pl.col("key") == pl.col("truth_key")))
        per = expected_rr(bags, chosen, FAITHFUL).select(pl.col("bag_id").alias("qid"),
                                                        *(pl.col(s).alias(f"{name}_{s}") for s in FAITHFUL))
        out = attach(out, per, ("qid",))
    return out


def aggregate(per: pl.DataFrame, arms: dict) -> dict:
    expressions = [pl.len().alias("queries"), pl.col("native_hit", "native_formula", "union128_hit").sum()]
    anchor = pl.col("union128_hit")
    for name in arms:
        flag = pl.col(name + "_hit")
        if name != "union128":
            expressions.extend([flag.sum(), (flag & ~anchor).sum().alias(name + "_gains"),
                                (~flag & anchor).sum().alias(name + "_losses")])
        expressions.extend([pl.col(name + "_length").sum(), pl.col(name + "_length").max().alias(name + "_max_length"),
                            *[pl.col(f"{name}_{s}").mean() for s in FAITHFUL]])
    return {"all": per.select(*expressions).row(0, named=True),
            "cells": per.group_by("pool", "cls").agg(*expressions).sort("pool", "cls").to_dicts()}


def audit(data: Path) -> tuple[pl.DataFrame, dict]:
    q, rows, arms, held, inputs, digests = load(data)
    per = membership(q, rows, "native")
    for name, candidates in arms.items():
        per = membership(per, candidates, name)
    if (per.height, per["native_hit"].sum(), per["union128_hit"].sum(), per["five128_hit"].sum()) != (2750, 2218, 2107, 2119):
        raise ValueError("archived native/four-/five-reader reach changed")
    if per.filter(pl.col("union128_hit") & ~pl.col("native_hit")).height:
        raise ValueError("union contains a truth not in the native roster")
    for n in EXPANSIONS:
        if per.filter(pl.col("union128_hit") & ~pl.col(f"append{n}_hit")).height:
            raise ValueError("append-only arm removed an incumbent truth")
    scores = native_scores(data, held, inputs, digests)
    per = attach(per, read_ranks(q, arms, scores), ("qid",))
    baseline = held["baseline_rankings"]["primary"]["mrr_at_25_expected_ties"]
    if any(abs(per[f"union128_{s}"].mean() - baseline[s]) > 1e-10 for s in FAITHFUL):
        raise ValueError("archived W1 MRR@25 did not reproduce")
    del rows, scores

    manifest = pl.read_parquet(data / MANIFEST, columns=["qid", "key", "formula", "w1_formula", "pool", "cls"])
    manifest = manifest.rename({"key": "prior_truth_key", "formula": "prior_truth_formula"})
    per = per.join(manifest, on=["qid", "pool", "cls"], how="left", validate="1:1")
    if not per["prior_truth_key"].equals(per["truth_key"]) or not per["prior_truth_formula"].equals(per["truth_formula"]):
        raise ValueError("historical roster truth identities differ from the frozen W1 roster")
    per = per.with_columns(preferred_formula_truth=pl.col("w1_formula") == pl.col("truth_formula"))
    prior = (pl.read_parquet(data / WRITES, columns=["qid", "pool", "cls", "formula", "emitted_truth"])
             .cast({"qid": per.schema["qid"]}).rename({"formula": "truth_formula", "emitted_truth": "archived_writer_emitted"}))
    per = attach(per, prior, ("qid", "pool", "cls", "truth_formula"))
    misses = per.filter(~pl.col("union128_hit"))
    pool_receipt = json.loads((data / POOL_RECEIPT).read_text())
    for name, p in (("pool", POOL), ("historical_manifest", MANIFEST)):
        sign(data / p, pool_receipt["inputs"][str(p)], digests, name)
    raw = raw_pool_witness(data / POOL, misses)
    catalogue_path = data / "e2s/isomers"
    store = IsomerStore(catalogue_path, unmasked=True)
    found = catalogue_witness(misses, store, grant())
    miss_diagnostics = attach(raw, found.drop("catalogue_first_row"), ("qid",)).join(
        found.select("qid", "catalogue_first_row"), on="qid", validate="1:1")
    per = attribute(per.join(miss_diagnostics, on="qid", how="left", validate="1:1"))
    report = aggregate(per, arms)
    miss = per.filter(~pl.col("union128_hit"))
    breakdown = (pl.len().alias("queries"),
                 pl.col("union128_formula", "native_formula", "pool_truth_formula", "pool_hit", "pool_db_hit",
                        "pool_gen_hit", "pool_library_hit", "catalogue_same_formula", "preferred_formula_truth",
                        "archived_writer_emitted").sum(),
                 (pl.col("catalogue_drawings") > 0).sum().alias("catalogue_any_formula"))
    report["misses"] = {
        "native_supported": miss.filter("native_hit").select(*breakdown).row(0, named=True),
        "native_missing": miss.filter(~pl.col("native_hit")).select(*breakdown).row(0, named=True),
        "causes": miss.group_by("loss_stage").agg(*breakdown).sort("loss_stage").to_dicts(),
        "cells": miss.group_by("pool", "cls", "loss_stage").agg(*breakdown).sort("pool", "cls", "loss_stage").to_dicts(),
    }
    inputs.update(pool=data / POOL, pool_receipt=data / POOL_RECEIPT, historical_manifest=data / MANIFEST,
                  archived_writes=data / WRITES, catalogue_meta=catalogue_path / "meta.json")
    inputs.update({f"catalogue_{n}": catalogue_path / f"{n}.npy" for n in CATALOGUE_ARRAYS})
    files = {name: digests[name] if name in digests else receipt.file_digest(path) for name, path in inputs.items()}
    report["binding"] = receipt.receipt({}, {"expansions": EXPANSIONS, "reserve": RESERVE, "incumbent_k": K,
                                             "catalogue_build": store.meta["build"], "pool_label_scope": "truth formula"})
    report["binding"]["inputs"] = files
    return per.drop("smiles", "prior_truth_key", "prior_truth_formula").sort("qid"), report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"the W1 audit is immutable: {args.out}")
    with usage.Scope() as scope:
        rows, report = audit(args.data)
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.out / "queries.parquet"
        rows.write_parquet(path)
        report["output"] = receipt.file_digest(path)
    report["usage"] = scope.report()
    write_durable(json.dumps(report, indent=2) + "\n", args.out / "report.json")
    print(json.dumps({"all": report["all"], "misses": report["misses"]["causes"], "usage": report["usage"]}), flush=True)


if __name__ == "__main__":
    main()
