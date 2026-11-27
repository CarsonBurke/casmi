"""Audit the independent H1 and NP500 parent-to-window cuts."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi.forward.refit import signed
from scripts.aligned.pmi_margin_eval import nominal_rows
from scripts.iso_unified.evaluate import expected_rr, nominate

EVAL = Path("tmp/iso_unified_20261124/eval")
NP500 = Path("tmp/verifier_20261122/np500")
H1_PARENT = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
BLIND_WRITER = Path("tmp/writer_analog_20261124/eval/analog_v4_24k/blind")
K = 128
DRAW = ("qid", "ik14")
KEY = ("qid", "mkey")
CANDIDATE = (*DRAW, "mkey", "formula")
BAG = ("qid", "bag_id", "truth_key", "truth_formula", "family", "mass", "adducts", "minor_adduct", "spectra")
H1_FEATURES = ("omni_ll", "omni_r_cell", "omni_r_list", "fwd_ll", "fwd_readout", "inv_mean", "joint_mean",
               "anb_wmean", "lib_sim_max", "pc_synonyms", "pc_literature", "pc_sids")
H1_MEMBERSHIP = ("in_pubchem", "in_coconut", "in_lotus", "generated", "guided")


def primary(directory: Path, selector: str, limit: int | None) -> tuple[pl.DataFrame, pl.DataFrame, dict, list[Path]]:
    """Load only primary queries and bind the published physical keys and scores."""
    meta = directory / "eval.json"
    seal = json.loads(meta.read_text())
    expected = (selector if limit is not None else None, limit)
    nomination = seal["nomination"]
    if (nomination["reader"], nomination["limit"]) != expected:
        raise ValueError(f"unexpected held nomination protocol at {directory}")
    files = {name: signed(directory / name, seal["outputs"][name])
             for name in ("bags.parquet", "lists_s3.parquet", "baselines.parquet")}
    raw_bags = pl.read_parquet(files["bags.parquet"]).filter(variant="primary")
    fields = [*BAG, "bag_has_truth", "n_keys"]
    pool = pl.col("pool") if "pool" in raw_bags.columns else pl.lit("h1").alias("pool")
    bags = raw_bags.select(*fields, pool).sort("qid")
    targets = bags.select("bag_id", "qid")
    rows = (pl.read_parquet(files["lists_s3.parquet"]).join(targets, on=["bag_id", "qid"], how="semi")
            .select("bag_id", *DRAW, mkey=pl.col("key"), formula=pl.col("formula"),
                    nomination_rank=pl.col("rank") + 1, physical_row=pl.col("row"), source=pl.col("source"),
                    ok=pl.col("ok")))
    scores = pl.read_parquet(files["baselines.parquet"]).join(targets, on=["bag_id", "qid"], how="semi")
    scored = rows.join(scores, on=["bag_id", *DRAW], validate="1:1")
    if len(scored) != len(scores) or len(scored) != len(rows) or bags["qid"].n_unique() != len(bags):
        raise ValueError(f"incomplete or mismatched physical baseline at {directory}")
    if not rows["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError(f"unsigned metric keys at {directory}")
    return bags, scored, seal, [meta, *files.values()]


def with_features(data: Path, panel: str, parent: pl.DataFrame, seal: dict) -> tuple[pl.DataFrame, list[str], list[Path]]:
    """Add physical-row diagnostics and the blind writer used by the reserve."""
    if panel == "h1":
        path = signed(data / H1_PARENT, seal["inputs"]["stage2"])
        names = [*H1_FEATURES, *H1_MEMBERSHIP]
        legacy = pl.read_parquet(path, columns=[*DRAW, "formula", "score", *names]).rename(
            {"score": "historical_stage1"})
        names = ["historical_stage1", *names]
        joined = parent.join(legacy, on=[*DRAW, "formula"], how="left", validate="1:1")
        matched = parent.join(legacy.select(*DRAW, "formula"), on=[*DRAW, "formula"], how="semi")
        if len(matched) != len(parent):
            raise ValueError("H1 historical stage-1 rows do not match the signed parent")
        inputs = [path]
        contrasts = ["historical_stage1", *H1_FEATURES]
        ll = "omni_ll"
    else:
        source = data / NP500
        path = signed(source / "table/scores/kin2_channels.parquet", seal["inputs"]["kin2"])
        inv = source / "inverse.parquet"
        prior = source / "prior_np.parquet"
        analog = data / "tmp/analog_ctx_20261124/scores/np500.parquet"
        columns = ["ll", "r_cell", "r_list", "prior"]
        archive = pl.read_parquet(path, columns=[*DRAW, "score", *columns])
        joined = parent.join(archive, on=DRAW, how="left", validate="1:1")
        if not joined["kin2"].equals(joined["score"]):
            raise ValueError("NP500 archived reader decomposition disagrees with the sealed baseline")
        joined = (joined.drop("score")
                  .join(pl.read_parquet(inv, columns=[*DRAW, "inv_mean", "joint_mean"]),
                        on=DRAW, how="left", validate="1:1")
                  .join(pl.read_parquet(prior, columns=[*DRAW, "np_score"]), on=DRAW, how="left", validate="1:1")
                  .join(pl.read_parquet(analog, columns=[*DRAW, "mkey", "formula", "anb_wmean"]),
                        on=CANDIDATE, how="left", validate="1:1"))
        inputs = [path, inv, prior, analog]
        contrasts = [*columns, "inv_mean", "joint_mean", "np_score", "anb_wmean"]
        ll = "ll"

    writer = data / BLIND_WRITER / ("h1.parquet" if panel == "h1" else "np500_db.parquet")
    native = pl.read_parquet(writer, columns=[*DRAW, "formula", "writer_canon", "writer_pmi"])
    joined = joined.join(native, on=[*DRAW, "formula"], how="left", validate="1:1")
    if ll != "ll":
        joined = joined.with_columns(ll=pl.col(ll))
    return joined, [*contrasts, "writer_canon", "writer_pmi"], [*inputs, writer]


def hit(queries: pl.DataFrame, arm: pl.DataFrame, name: str) -> pl.DataFrame:
    truth = queries.select("qid", pl.col("truth_key").alias("mkey"))
    present = arm.select(KEY).join(truth, on=KEY, how="semi").select("qid").unique().with_columns(pl.lit(True).alias(name))
    return (queries.join(present, on="qid", how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col(name).fill_null(False)))


def contrast_ranks(rows: pl.DataFrame, queries: pl.DataFrame, evidence: list[str]) -> pl.DataFrame:
    """Rank one truth identity per query and score. Ties take the worst rank."""
    labels = queries.select("qid", "truth_formula", pl.col("truth_key").alias("mkey"))
    results = queries.select("qid")
    score = [pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name) for name in evidence]
    measured = rows.select(*KEY, "formula", *score)
    same = measured.join(labels.select("qid", pl.col("truth_formula").alias("formula")), on=["qid", "formula"], how="semi")
    for name, table in (("whole", measured), ("same_formula", same)):
        keyed = table.group_by(KEY).agg(pl.col(evidence).max())
        ranks = keyed.with_columns(*(pl.col(c).rank("max", descending=True).over("qid").alias(f"{c}_{name}_rank")
                                     for c in evidence))
        ranks = ranks.join(labels.select(KEY), on=KEY, how="semi").drop("mkey")
        ranks = ranks.rename({c: f"{c}_{name}_truth" for c in evidence})
        results = results.join(ranks, on="qid", how="left", validate="1:1")
    return results


def ranked_truth(order: pl.DataFrame, parent: pl.DataFrame, queries: pl.DataFrame, selector: str) -> pl.DataFrame:
    """Track exact nomination positions and each formula's first candidate in the full order."""
    labels = queries.select("qid", pl.col("truth_key").alias("mkey"), "truth_formula")
    truth_order = (order.select(*KEY, "nomination_rank").join(labels.select(KEY), on=KEY, how="semi")
                   .drop("mkey").rename({"nomination_rank": "stage1_rank"}))
    formulas = (order.select(*KEY, "formula", "nomination_rank").filter(pl.col("formula").is_not_null())
                .group_by("qid", "formula").agg(pl.col("nomination_rank").min().alias("first_formula_slot"))
                .with_columns(stage1_formula_rank=pl.col("first_formula_slot").rank("ordinal").over("qid"))
                .rename({"formula": "truth_formula"}))
    # Restrict the physical input first, then apply the very same ranking rule.
    same = parent.join(labels.select("qid", pl.col("truth_formula").alias("formula")), on=["qid", "formula"], how="semi")
    same_order = (nominate(same.rename({"mkey": "key"}), selector, len(same)).rename({"key": "mkey"})
                  .with_columns(stage1_same_formula_rank=pl.col("ik14").cum_count().over("qid"))
                  .join(labels.select(KEY), on=KEY, how="semi").select("qid", "stage1_same_formula_rank"))
    return (labels.select("qid", "truth_formula").join(truth_order, on="qid", how="left", validate="1:1")
            .join(formulas, on=["qid", "truth_formula"], how="left", validate="1:1")
            .join(same_order, on="qid", how="left", validate="1:1").drop("truth_formula"))


def frozen_ranks(queries: pl.DataFrame, rows: pl.DataFrame, arm: pl.DataFrame, names: tuple[str, ...],
                 tag: str) -> pl.DataFrame:
    scores = (arm.select(DRAW).join(rows.select(*DRAW, "bag_id", "mkey", *names), on=DRAW, validate="1:1")
              .join(queries.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
              .with_columns(is_true=pl.col("mkey") == pl.col("truth_key")).rename({"mkey": "key"}))
    if len(scores) != len(arm):
        raise ValueError(f"{tag} moved outside the signed held roster")
    return expected_rr(queries.select("qid", "bag_id"), scores, names).select(
        "qid", *(pl.col(n).alias(f"{tag}_{n}_rr") for n in names))


def strata(ledger: pl.DataFrame, arm_names: tuple[str, ...]) -> dict:
    measurements = (pl.len().alias("queries"), pl.col("parent_hit", "k128_hit", *arm_names).sum(),
                    (pl.col("parent_hit") & ~pl.col("k128_hit")).sum().alias("k128_prunes"),
                    *((pl.col(name) & ~pl.col("k128_hit")).sum().alias(f"{name}_gains") for name in arm_names),
                    *((~pl.col(name) & pl.col("k128_hit")).sum().alias(f"{name}_losses") for name in arm_names))
    frame = ledger.with_columns(heavy_550=pl.col("mass") >= 550)
    adducts = frame.select("qid", "adducts", "parent_hit", "k128_hit", *arm_names).explode(
        "adducts", empty_as_null=False).rename({"adducts": "adduct"})
    return {"all": frame.select(*measurements).row(0, named=True),
            "mass": frame.group_by("heavy_550").agg(*measurements).sort("heavy_550").to_dicts(),
            "pool": frame.group_by("pool").agg(*measurements).sort("pool").to_dicts(),
            "adduct": adducts.group_by("adduct").agg(*measurements).sort("adduct").to_dicts()}


def audit_panel(data: Path, out: Path, panel: str) -> tuple[dict, list[Path]]:
    from scripts.iso_unified.s1_rescue import reserve

    selector = "kin2" if panel == "np500" else "omni_total"
    full, parent, full_seal, inputs = primary(data / EVAL / f"{panel}-full", selector, None)
    held, base, held_seal, held_files = primary(data / EVAL / f"{panel}-k128", selector, K)
    if not full.select(BAG).equals(held.select(BAG)) or full_seal["inputs"] != held_seal["inputs"]:
        raise ValueError(f"{panel} full and K128 use different acquisition or target inputs")
    parent, contrasts, feature_inputs = with_features(data, panel, parent, full_seal)
    order = (nominate(parent.select(*CANDIDATE, selector).rename({"mkey": "key"}), selector, len(parent))
             .rename({"key": "mkey"}).with_columns(nomination_rank=pl.col("ik14").cum_count().over("qid")))
    baseline = base.select(*CANDIDATE, "nomination_rank").sort("qid", "nomination_rank")
    head = order.filter(pl.col("nomination_rank") <= K).select(baseline.columns)
    if not baseline.equals(head):
        raise ValueError(f"{panel} recomputed primary K128 differs in physical selection or order")

    novel = parent.select(*CANDIDATE, "ll", writer=pl.col("writer_canon"))
    arms = {f"reserve{n}": reserve(baseline, novel, limit=K, budget=n) for n in (8, 16)}
    extra = []
    if panel == "np500":
        path = data / NP500 / "table"
        slab, score = path / "table.parquet", path / "scores/kin2.parquet"
        draw_k64 = nominal_rows(slab, score)
        legacy = draw_k64.join(parent.select(CANDIDATE), on=DRAW, validate="1:1")
        if len(legacy) != len(draw_k64):
            raise ValueError("legacy NP500 K64 is outside the exact physical parent")
        arms["legacy_draw_k64"] = legacy
        extra = [slab, score]

    # No target keys, query metadata, flags, prior or downstream score enters the reserve call above.
    ledger = hit(hit(full.drop("bag_has_truth"), parent, "parent_hit"), baseline, "k128_hit")
    reach = (len(full), int(ledger["parent_hit"].sum()), int(ledger["k128_hit"].sum()))
    if reach != {"h1": (154, 145, 126), "np500": (500, 500, 480)}[panel]:
        raise ValueError(f"{panel} truth reaches changed: {reach}")
    if not ledger["parent_hit"].equals(full["bag_has_truth"]) or not ledger["k128_hit"].equals(held["bag_has_truth"]):
        raise ValueError(f"{panel} published and exact-key reach disagree by query")
    for tag, arm in arms.items():
        ledger = hit(ledger, arm, tag)
    formula = full.select("qid", pl.col("truth_formula").alias("formula"))
    available = (baseline.join(formula, on=["qid", "formula"], how="semi").group_by("qid")
                 .len(name="k128_truth_formula_slots"))
    writer_coverage = (parent.filter(pl.col("writer_canon").is_finite()).group_by("qid")
                       .len(name="writer_scored_rows"))
    ledger = (ledger.join(available, on="qid", how="left", validate="1:1")
              .join(writer_coverage, on="qid", how="left", validate="1:1")
              .with_columns(pl.col("k128_truth_formula_slots", "writer_scored_rows").fill_null(0))
              .join(ranked_truth(order, parent.select(*CANDIDATE, selector), full, selector),
                    on="qid", how="left", validate="1:1")
              .join(contrast_ranks(parent, full, [selector, *contrasts]), on="qid", validate="1:1"))
    if panel == "h1":
        flags = (parent.select(*KEY, *H1_MEMBERSHIP).join(
            full.select("qid", pl.col("truth_key").alias("mkey")), on=KEY, how="semi")
                 .group_by("qid").agg(pl.col(H1_MEMBERSHIP).any()))
        ledger = ledger.join(flags, on="qid", how="left", validate="1:1")
    names = (selector,) if panel == "np500" else (selector, "stage2_score", "h1_release_stage2_2q")
    for tag, arm in {"parent": parent, "k128": baseline, **arms}.items():
        ledger = ledger.join(frozen_ranks(full, parent, arm, names, tag), on="qid", validate="1:1")
    ledger = ledger.sort("qid")
    path = out / f"{panel}-per-query.parquet"
    ledger.write_parquet(path)
    report = strata(ledger, tuple(arms))
    pruned = ledger.filter(pl.col("parent_hit") & ~pl.col("k128_hit"))
    report["prune_autopsy"] = {
        "queries": len(pruned),
        "truth_formula_retained": int((pruned["k128_truth_formula_slots"] > 0).sum()),
        "writer_scored_queries": int((pruned["writer_scored_rows"] > 0).sum()),
        "truth_with_positive_analog": int((pruned["anb_wmean_whole_truth"] > 0).sum()),
        "median_mass": pruned["mass"].median(),
        "median_stage1_rank": pruned["stage1_rank"].median(),
        "median_stage1_same_formula_rank": pruned["stage1_same_formula_rank"].median(),
        "median_formula_rank": pruned["stage1_formula_rank"].median(),
        "median_comparative_ranks": pruned.select(pl.col("^.*_(whole|same_formula)_rank$").median()).row(0, named=True),
        "full_incumbent_top25": int((pruned[f"parent_{names[-1]}_rr"] > 0).sum()),
        "full_incumbent_rank_one_slack": float((1 - pruned[f"parent_{names[-1]}_rr"]).sum() / len(ledger)),
    }
    if panel == "h1":
        report["prune_autopsy"]["truth_with_positive_library"] = int((pruned["lib_sim_max_whole_truth"] > 0).sum())
    report["frozen_restricted_mrr"] = ledger.select(pl.col("^.*_rr$").mean()).row(0, named=True)
    report["writer_queries_with_finite_rows"] = int((ledger["writer_scored_rows"] > 0).sum())
    report["selector"] = selector
    return report, [*inputs, *held_files, *feature_inputs, *extra, path]


def held_audit(data: Path, out: Path) -> tuple[dict, dict]:
    """Read held shortlist loss and label-blind reserves on both frozen panels."""
    reports, inputs = {}, {}
    for panel in ("h1", "np500"):
        reports[panel], inputs[panel + "_audit"] = audit_panel(data, out, panel)
    return reports, inputs
