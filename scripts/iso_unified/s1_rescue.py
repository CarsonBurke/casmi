"""Audit fixed Stage-1 cuts and screen label-free tail reserves on signed parent slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.setrank_nomination import RRF_OFFSET, nominate_many
from scripts.iso_unified.evaluate import paired
from scripts.iso_unified.w1_recovery import HELD, SET, membership, native_scores, read_ranks
from scripts.setrank.current_w1 import ID, QUERY_META, ROWS, current_rows
from scripts.setrank.union_w1 import ARCHIVES, CHANNELS, KEYS

FRONT = Path("tmp/lead_ideas_20261126")
WIDEN = Path("tmp/c3_rerank_20261126/widened-w1/report")
FORMULAS = Path("eval_lists/v1/queries.parquet")
ENDPOINT = "verifier_50_e2e_rrf_at16_guarded"
PICKS = (*ID, "mkey", "formula", "nomination_rank")
ROUTES = ("in_pubchem", "in_coconut", "in_lotus", "generated", "guided")
EXTRA = ("writer", "fwd_ll", "inv_mean", "pc_synonyms", "pc_literature", "ll", "r_cell")
RANK_FIELDS = (*CHANNELS, *EXTRA)


def finite(columns: tuple[str, ...]) -> list[pl.Expr]:
    return [pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in columns]


def with_ranks(rows: pl.DataFrame, fields: tuple[str, ...], by: str | list[str], prefix: str) -> pl.DataFrame:
    return rows.with_columns(
        pl.col(c).rank(method="max", descending=True).over(by).alias(f"{prefix}{c}") for c in fields
    )


def rrf(rows: pl.DataFrame, fields: tuple[str, ...], by: str | list[str], best: str, fused: str) -> pl.DataFrame:
    ranked = with_ranks(rows, fields, by, "_rank_")
    rank = [pl.col(f"_rank_{c}") for c in fields]
    return ranked.with_columns(pl.min_horizontal(*rank).alias(best),
                               pl.sum_horizontal((1. / (RRF_OFFSET + r)).fill_null(0.) for r in rank).alias(fused))


def reserve(base: pl.DataFrame, parent: pl.DataFrame, limit: int, budget: int) -> pl.DataFrame:
    """Reserve label-free tail slots for writer/LL challengers from the first four formulas."""
    signals = ("ll", "writer")
    if not 0 < budget < limit:
        raise ValueError("the reserve must protect the leading baseline slots")
    if any(c not in parent.columns for c in (*PICKS[:-1], *signals)):
        raise ValueError("invalid physical parent inputs")
    formula = (base.group_by("qid", "formula").agg(pl.col("nomination_rank").min().alias("_first"))
               .sort("qid", "_first", "formula").group_by("qid", maintain_order=True).head(4))
    new = (parent.select(*PICKS[:-1], *finite(signals))
           .join(base.select(KEYS), on=KEYS, how="anti").join(formula, on=["qid", "formula"], how="inner"))
    indexed = new.sort("ik14").with_row_index("_row")
    features = (indexed.group_by("qid", "formula", "mkey")
                .agg(*(pl.col(c).max().alias(c) for c in signals),
                     *(pl.col("_row").filter(pl.col(c) == pl.col(c).max()).min().alias(f"_row_{c}") for c in signals),
                     pl.col("_first").first()))
    chosen = (rrf(features, signals, ["qid", "formula"], "_best", "_fusion")
              .drop_nulls("_best").with_columns(
                  _row=pl.coalesce(pl.when(pl.col(f"_rank_{c}") == pl.col("_best")).then(pl.col(f"_row_{c}"))
                                   for c in signals))
              .sort(["qid", "formula", "_best", "_fusion", "mkey"], descending=[False, False, False, True, False])
              .with_columns(_round=pl.col("_row").cum_count().over("qid", "formula"))
              .sort("qid", "_round", "_first", "mkey").unique(KEYS, keep="first", maintain_order=True)
              .group_by("qid", maintain_order=True).head(budget))
    additions = (chosen.select("_row").join(indexed, on="_row", validate="1:1", maintain_order="left")
                 .select(*PICKS[:-1], nomination_rank=limit + pl.col("_row").cum_count().over("qid")))
    counts = additions.group_by("qid").len(name="_n")
    trimmed = (base.join(counts, on="qid", how="left", validate="m:1", maintain_order="left")
               .filter(pl.col("nomination_rank") <= limit - pl.col("_n").fill_null(0)).drop("_n"))
    result = pl.concat([trimmed.select(*PICKS), additions], how="vertical_relaxed").sort("qid", "nomination_rank")
    result = result.with_columns(nomination_rank=pl.col("mkey").cum_count().over("qid"))
    if result.select(KEYS).is_duplicated().any() or not result.group_by("qid").len().sort("qid").equals(
            base.group_by("qid").len().sort("qid")):
        raise ValueError("formula reserve changed capacity or repeated a metric key")
    return result


def load_w1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict, pl.DataFrame, Path]:
    native_queries, rows, inputs, _ = current_rows(data)
    union_receipt = data / SET / "w1-union.json"
    union = json.loads(union_receipt.read_text())
    held_path = data / HELD
    held = json.loads(held_path.read_text())
    expected = union["binding"]["inputs"]
    digests: dict[str, dict] = {}
    for name, path in inputs.items():
        signed(path, expected[name])
        digests[name] = expected[name]
    physical = pl.read_parquet(data / ROWS, columns=ID)
    for name, (relative, fields) in ARCHIVES.items():
        path = signed(data / relative, expected[name])
        extra = (*ROUTES, "inv_mean", "pc_synonyms", "pc_literature", "c2_q") if name == "library_and_forward" else ()
        values = pl.read_parquet(path, columns=[*ID, *fields, *extra])
        if not values.select(ID).equals(physical):
            raise ValueError(f"{name} differs from the native W1 row order")
        rows = rows.join(values, on=ID, validate="1:1", how="left")
        inputs[name], digests[name] = path, expected[name]
    path = data / SET / "w1-union-top128-diagnostic.parquet"
    signed(path, union["slate"])
    if union["slate"] != held["inputs"]["union"]:
        raise ValueError("nomination and held pack use different K128 slates")
    baseline = native_scores(data, held, inputs, digests)
    rows = (rows.rename({"c2_q": "writer"})
            .with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in ("anb_wmean", "lib_sim_max")))
    return native_queries, rows, inputs | {"union": path, "union_receipt": union_receipt, "eval_w1": held_path}, baseline, path


def feature_autopsy(rows: pl.DataFrame, misses: pl.DataFrame, base: pl.DataFrame) -> pl.DataFrame:
    selected = rows.join(misses.select("qid", "truth_key", "truth_formula"), on="qid", how="inner", validate="m:1")
    rank = (selected.select("qid", "mkey", "formula", *finite(RANK_FIELDS)).group_by("qid", "mkey")
            .agg(*(pl.col(c).max() for c in RANK_FIELDS), pl.col("formula").unique().alias("formulas")))
    order = (rrf(rank, CHANNELS, "qid", "_best", "_fusion")
             .sort(["qid", "_best", "_fusion", "mkey"], descending=[False, False, True, False])
             .with_columns(union_rank=pl.col("mkey").cum_count().over("qid")))
    actual = base.join(misses.select("qid"), on="qid", how="semi").sort("qid", "nomination_rank")
    if not order.filter(pl.col("union_rank") <= 128).select(KEYS).equals(actual.select(KEYS)):
        raise ValueError("uncapped W1 order did not reproduce the archived cutoff")
    by_formula = (order.select("qid", "union_rank", "formulas").explode("formulas", empty_as_null=False)
                  .group_by("qid", "formulas").agg(pl.col("union_rank").min().alias("formula_first_rank"))
                  .sort("qid", "formula_first_rank", "formulas")
                  .with_columns(formula_rank=pl.col("formulas").cum_count().over("qid"))
                  .rename({"formulas": "truth_formula"}))
    same = (selected.filter(pl.col("formula") == pl.col("truth_formula")).select("qid", "mkey", *finite(RANK_FIELDS))
            .group_by("qid", "mkey").agg(pl.col(RANK_FIELDS).max()).pipe(with_ranks, RANK_FIELDS, "qid", "within_"))
    raw = (selected.filter(pl.col("mkey") == pl.col("truth_key")).group_by("qid").agg(
                pl.col(ROUTES).fill_null(False).any(), pl.len().alias("truth_draws"))
           .with_columns(catalogue_flag=pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus")))
    rank_cols = [f"rank_{c}" for c in RANK_FIELDS]
    all_features = (order.drop(*(f"_rank_{c}" for c in CHANNELS)).pipe(with_ranks, RANK_FIELDS, "qid", "rank_")
                    .rename({"mkey": "truth_key"}).select("qid", "truth_key", "union_rank", "_best", *RANK_FIELDS, *rank_cols))
    cutoff = (order.filter(pl.col("union_rank") == 128).select("qid", union_cut_best="_best",
                 *(pl.col(c).alias(f"cutoff_{c}") for c in RANK_FIELDS)))
    return (misses.join(all_features, on=["qid", "truth_key"], validate="1:1")
            .join(same.select("qid", pl.col("mkey").alias("truth_key"),
                              *(f"within_{c}" for c in RANK_FIELDS)), on=["qid", "truth_key"], how="left", validate="1:1")
            .join(cutoff, on="qid", validate="1:1")
            .join(raw, on="qid", validate="1:1")
            .join(by_formula, on=["qid", "truth_formula"], how="left", validate="1:1")
            .with_columns((pl.col(c) - pl.col(f"cutoff_{c}")).alias(f"margin_{c}") for c in RANK_FIELDS))


def compact_groups(rows: pl.DataFrame, by: list[str]) -> list[dict]:
    return rows.group_by(by).len(name="queries").sort(by).to_dicts()


def coverage_report(bags: pl.DataFrame, names: tuple[str, ...]) -> dict:
    per = {}
    for scope, frame in (("strict", bags), ("disjoint", bags.filter(~pl.col("any_candidate_identity_donor")))):
        base = frame["base_hit"]
        result = {}
        for name in names:
            hit = frame[f"{name}_hit"]
            a, b = f"{name}_w1_e_m1_2q", f"{name}_w1_e_m1_noprov_2q"
            result[name] = {
                "gains": int((hit & ~base).sum()), "losses": int((base & ~hit).sum()), "truths": int(hit.sum()),
                "scored_slots": int(frame[f"{name}_length"].sum()),
                "restricted_full_2q": frame[a].mean(), "restricted_noprov_2q": frame[b].mean(),
                "restricted_full_delta": paired((frame[a] - frame["base_w1_e_m1_2q"]).to_numpy(), frame["family"].to_numpy()),
            }
        cut = frame.filter(pl.col("parent_hit") & ~pl.col("base_hit"))
        per[scope] = {"queries": len(frame), "end": frame[ENDPOINT].mean(), "base_pruned": len(cut),
                      "cut_top25": int((cut[ENDPOINT] > 0).sum()), "cut_top1": int((cut[ENDPOINT] == 1).sum()),
                      "cut_perfect_ranking_headroom": float((1 - cut[ENDPOINT]).sum() / len(frame)),
                      "arms": result}
    return per


def w1(data: Path, out: Path) -> tuple[dict, dict]:
    queries, full, inputs, scores, archived = load_w1(data)
    options = nominate_many(full.select(*PICKS[:-1], *CHANNELS, "fwd_ll"),
                            {"base": CHANNELS, "forward128": (*CHANNELS, "fwd_ll")})
    base = options["base"].select(*PICKS)
    if not base.equals(pl.read_parquet(archived, columns=PICKS)):
        raise ValueError("W1 physical K128 selection did not reproduce")
    arms = {name: slate.select(*PICKS) for name, slate in options.items()}
    for size in (8, 16):
        arms[f"reserve{size}"] = reserve(base, full, 128, size)

    # Seal the actual physical decisions before applying strict/held outcome flags.
    amendments = []
    for name, slate in arms.items():
        if name != "base":
            for placement, one, other in (("add", slate, base), ("drop", base, slate)):
                amendments.append(one.join(other.select(ID), on=ID, how="anti")
                                  .with_columns(arm=pl.lit(name), placement=pl.lit(placement)))
    delta_path = out / "w1-amendments.parquet"
    pl.concat(amendments).sort("arm", "qid", "placement", "nomination_rank").write_parquet(delta_path)
    receipt.write(out / "w1-nomination.json", receipt.receipt({"amendments": delta_path, "union": archived},
                  {"ordered_arms": list(arms), "fallback": "frozen quartet", "candidate_cap": 128, "labels": False}))

    ledger = data / FRONT / "error_budget_w1.parquet"
    endpoint_path = data / WIDEN / "query.parquet"
    endpoint = pl.read_parquet(endpoint_path, columns=["qid", ENDPOINT])
    panel = pl.read_parquet(ledger, columns=["qid", "full_present", "present", "truth_key", "truth_formula", "mass",
                                             "adducts", "spectra", "any_candidate_identity_donor", "pool", "cls", "family"])
    if (len(panel), panel["qid"].n_unique()) != (2736, 2736) or len(endpoint) != 2736:
        raise ValueError("strict W1 population changed")
    panel = panel.join(endpoint, on="qid", validate="1:1").with_columns(metric_key=pl.col("truth_key"))
    if len(panel) != 2736 or abs(panel[ENDPOINT].mean() - .7116524154560568) > 1e-12:
        raise ValueError("the widened W1 reference did not reproduce")
    panel = membership(panel, full, "parent")
    for name, slate in arms.items():
        panel = membership(panel, slate, name)
    if not panel["full_present"].equals(panel["parent_hit"]) or not panel["present"].equals(panel["base_hit"]):
        raise ValueError("the signed W1 parent or K128 truth reach changed")
    all_ranks = read_ranks(queries, arms, scores)
    panel = panel.join(all_ranks, on="qid", validate="1:1")
    preferred = (pl.read_parquet(data / FORMULAS, columns=["qid", "key", "formula", "w1_formula"])
                 .rename({"key": "truth_key", "formula": "truth_formula"}))
    misses = (panel.filter(pl.col("parent_hit") & ~pl.col("base_hit"))
              .join(preferred, on=["qid", "truth_key", "truth_formula"], how="left", validate="1:1")
              .with_columns(heavy=pl.col("mass") >= 550,
                            preferred_formula_hit=(pl.col("truth_formula") == pl.col("w1_formula")).fill_null(False),
                            acquisitions=pl.col("spectra").list.len()))
    if len(misses) != 111:
        raise ValueError("W1 target miss ledger changed")
    misses = feature_autopsy(full, misses, base)
    misses.write_parquet(out / "w1-misses.parquet")
    panel.drop("spectra").write_parquet(out / "w1-coverage.parquet")
    report = coverage_report(panel, tuple(arms))
    report["misses"] = {
        "cells": compact_groups(misses, ["pool", "cls"]),
        "db_routes": misses.select(pl.col([*ROUTES, "catalogue_flag"]).sum()).row(0, named=True),
        "physical": misses.select(pl.col("base_formula", "heavy", "preferred_formula_hit").sum(),
             pl.col("mass", "acquisitions", "union_rank", "formula_rank", "formula_first_rank", "union_cut_best").median(),
             (pl.col("anb_wmean").is_not_null()).sum().alias("finite_analog"),
             (pl.col("lib_sim_max").is_not_null()).sum().alias("finite_library")).row(0, named=True),
        "adducts": compact_groups(misses.select("qid", "adducts").explode("adducts", empty_as_null=False).unique(),
                                  ["adducts"]),
        "reader_ranks": {c: misses.select(pl.col(c).count().alias("finite"), pl.col(c).median().alias("median"),
                                       (pl.col(c) <= 8).sum().alias("top8")).row(0, named=True)
                         for c in (*[f"rank_{c}" for c in RANK_FIELDS], *[f"within_{c}" for c in RANK_FIELDS])},
        "endpoint_by_pool": misses.group_by("pool").agg(pl.len().alias("cut"),
            (pl.col(ENDPOINT) > 0).sum().alias("endpoint_top25")).sort("pool").to_dicts(),
    }
    return report, inputs | {"reference": [ledger, endpoint_path, data / WIDEN / "report.json", data / FORMULAS],
                             "amendments": delta_path}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--panel", choices=("all", "w1", "held"), default="all")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        config, inputs = {}, {}
        if args.panel in ("all", "w1"):
            config["w1"], files = w1(args.data, args.out)
            inputs.update(files)
        if args.panel in ("all", "held"):
            from scripts.iso_unified.s1_rescue_held import held_audit

            config["held"], files = held_audit(args.data, args.out)
            inputs.update(files)
        report = receipt.receipt(inputs, config)
        report["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(args.out.iterdir())}
    receipt.write(args.out / "report.json", report | {"usage": scope.report()})
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
