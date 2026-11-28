"""Read the H1 release ranker and the W1 C3 placement qualification without fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.c3_s2_router import pct_rank
from casmi.aligned.c3_v7_placement import V7Placement
from casmi.chem import keys_sharing, metric_keys
from casmi.compile_cache import grant
from casmi.data.splits import CLASS_MIX
from casmi.forward.refit import signed
from casmi.isoformer.c3_router import acquisition_guard
from casmi.metric import MAX_RANK, place_expr
from casmi.queries import read_queries
from casmi.stage2_v5.serve import Stage2V5Ranker
from scripts.aligned import export_v7_placement as qualification
from scripts.editsearch.c3_w1_oof_placement import exact_geometry
from scripts.four_engine_regime import inputs as regime
from scripts.frontier_autopsy import sources as frontier
from scripts.frontier_autopsy.ranking import Layout
from scripts.modifinder_align.panels import _check
from scripts.stage2_v5 import panels as stage2
from scripts.subspec.panels import H1_SPECTRA, _wide_panel

BUNDLE = Path("tmp/stage2_v53_e2e_v10_2_bundle")
ROUTE = Path("tmp/kaggle_c3_live_20261126/h1")
W1_PARENT = Path("tmp/codex_v7_c3_portfolio_20261127/db")
W1_STAGE2 = Path("tmp/stage2_v6_20261127/control/rr-w1-disjoint-shelf.parquet")
W1_NOVEL_DONORS = Path("tmp/iso_rag_20261125/wide-donors/w1-input/input.json")
H1_LIVE = Path("tmp/kaggle_v8_20261128/h1")


def h1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    name = "h1-k128"
    panel = _check(_wide_panel(data, name, 154, data / H1_SPECTRA))
    tc_keys, tc_proof = frontier.treecross_fit(data)
    writer_scope, writer_proof = frontier.writer_fit(data, tc_keys)
    writer, writer_src, _ = frontier.writer_h1(data, panel)
    blocked = set().union(*(writer_scope[role] for role in ("measured", "synthetic", "formula_prior")))
    allowed = panel.queries.filter(~pl.col("truth_key").is_in(sorted(blocked))).select("qid")
    physical, _, acquisition_sources = regime.acquisition_features(panel)
    two_cut, two_cut_sources = regime.two_cut_features(panel, data)
    queries = panel.queries.join(physical, on="qid", validate="1:1")
    rows = panel.rows.join(two_cut, on=stage2.DRAW, validate="1:1").join(
        writer.join(allowed, on="qid", how="semi"), on=stage2.DRAW, how="left", validate="1:1"
    )
    rows, e2e_sources = stage2._attach_e2e(rows, queries, name, data / "tmp/e2e_v10_2_20261127/eval")
    rows, fwd_source = stage2._attach_forward(rows, name, data / stage2.DEFAULT_FWD_DIR)
    rows, tc_source = stage2._attach_treecross(rows, queries, name, data / stage2.DEFAULT_TC_DIR)
    rows, writer_v5_source = stage2._attach_writer_v5(rows, name, data / stage2.DEFAULT_WRITER_V5_DIR)
    queries = queries.join(
        rows.group_by("qid").agg(
            max_forward_explained=pl.col("fwd_explained").filter(pl.col("fwd_explained").is_finite()).max(),
            max_two_cut_hit=pl.col("two_cut_hit").max(),
        ), on="qid", validate="1:1",
    )
    meta_path = data / stage2.H1_STAGE2_META
    meta = pl.read_parquet(meta_path, columns=[*stage2.DRAW, *stage2.META_COLS, *stage2.S1_MAP]).rename(stage2.S1_MAP)
    rows = stage2._attach_curated_flags(rows.join(meta, on=stage2.DRAW, validate="1:1"), data)
    rows = rows.with_columns(in_k128=pl.lit(1.0))
    bundle_summary = data / BUNDLE / "export_summary.json"
    release = read(bundle_summary)["bundles"]["capped_prior_shelf_s1"]
    manifest = signed(data / BUNDLE / "capped_prior_shelf_s1/stage2_v5.json", release["manifest_digest"])
    ranker = Stage2V5Ranker(manifest.parent)
    rows = rows.with_columns(pl.Series("score", ranker.score_frame(rows, queries)))
    ledger, rivals = rank_ledger(
        queries.select("qid", "family", "truth_key", "truth_formula", pl.col("physical_neutral_mass").alias("mass"),
                       pl.col("physical_adducts").alias("adducts"), "spectra"),
        rows.select("qid", "ik14", "key", "formula", "score"),
    )
    h1_reference = release["h1_verification"]
    parity = {
        "eval_mrr": ledger["rr"].mean(),
        "eval_top1": (ledger["loss"] == "top1").mean(),
        "eval_heavy550": ledger.filter(pl.col("mass") >= 550.)["rr"].mean(),
    }
    if len(rows) != 19703 or any(round(value, 5) != h1_reference[key] for key, value in parity.items()):
        raise ValueError(f"H1 release verification changed: {ledger['rr'].mean()}")
    route_receipt = data / ROUTE / "route.json"
    route_spec = read(route_receipt)
    path = signed(data / ROUTE / "route.parquet", route_spec["output"])
    route_source = signed(panel.spectra.parent / "queries.parquet", route_spec["inputs"]["roster"])
    route_rows = read_queries(route_source).select("qid", "spectra").sort("qid")
    if (pl.scan_parquet(path).select(pl.len()).collect().item() != 0
            or route_spec["config"]["admitted"] != 0
            or not route_rows.equals(ledger.select("qid", "spectra").sort("qid"))
            or acquisition_guard(route_rows, panel.spectra)["admit"].any()):
        raise ValueError("archived H1 C3 bypass is not bound to this roster")
    # The run is the fixed H1 K128 release verification; H1 has no registered board class assignment.
    ledger = ledger.with_columns(cls=pl.lit(None, dtype=pl.String))
    score_sources = [Path(fwd_source), Path(tc_source), Path(writer_v5_source)]
    e2e_path = Path(e2e_sources.split(" [", 1)[0])
    score_sources.extend(e2e_path / f for f in ("h1-k128.parquet", "h1-k128-norag.parquet")
                         if (e2e_path / f).is_file())
    return ledger, rivals, [
        *panel.inputs, *tc_proof, *writer_proof, *writer_src, *acquisition_sources,
        *two_cut_sources, meta_path, data / stage2.CURATED_FLAGS, *score_sources, manifest,
        manifest.with_name("model.txt"), bundle_summary, route_receipt, route_source, path,
    ]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rank_ledger(queries: pl.DataFrame, scored: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep each metric key's best score and all rival keys at or above the truth."""
    queries = queries.sort("qid")
    scored = (scored.join(queries.select("qid", "truth_key", "truth_formula"), on="qid", validate="m:1")
              .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)))
    rr, first, last, proposed = Layout.from_rows(scored, queries).read(scored["score"].to_numpy())
    ledger = queries.with_columns(
        pl.Series("proposed", proposed),
        pl.Series("better", np.where(proposed, first - 1, 0)),
        pl.Series("tied", np.where(proposed, last - first, 0)),
        pl.Series("rr", rr),
    ).with_columns(
        loss=pl.when(~pl.col("proposed")).then(pl.lit("missing_ranked_key"))
        .when(pl.col("better") > 0).then(pl.lit("strict_rank_loss"))
        .when(pl.col("tied") > 0).then(pl.lit("top_tie"))
        .otherwise(pl.lit("top1")))
    keys = (scored.filter(pl.col("score").is_finite())
            .join(ledger.filter(pl.col("loss").is_in(["strict_rank_loss", "top_tie"])).select("qid", "loss"),
                  on="qid", how="inner", validate="m:1")
            .with_columns(unkeyed=pl.when(pl.col("key").is_null()).then("ik14"))
            .sort("score", descending=True, maintain_order=True)
            .unique(["qid", "key", "unkeyed"], keep="first")
            .with_columns(truth_score=pl.col("score").filter("is_true").max().over("qid")))
    above, tied = place_expr(pl.col("score"), pl.col("truth_score"))
    rivals = keys.filter(~pl.col("is_true") & (above | ((pl.col("loss") == "top_tie") & tied))).select(
        "qid", rival_key="key", same_formula=pl.col("formula") == pl.col("truth_formula")
    )
    return ledger, rivals


def w1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    q = qualification
    replay = q.DATA / "s2_router_replay_20261127"
    bags = pl.read_parquet(q.BAGS_P).filter("guarded").with_columns(pl.col("qid").cast(pl.Int64))
    parent_path = data / W1_PARENT / "w1.parquet"
    parent_proof = parent_path.with_name("report.json")
    parent_digest = read(parent_proof)["outputs"]["w1.parquet"]
    parent = pl.read_parquet(signed(parent_path, parent_digest),
                            columns=["qid", "ik14", "key", "formula", "is_true", "parent_score"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).rename({"parent_score": "legacy_2q"}).join(bags.select("qid"), on="qid", how="semi")
    geometry = exact_geometry(parent, bags)
    v5_path = q.DATA / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet"
    e2e_path = data / "tmp/e2e_v10_2_20261127/eval/w1.parquet"

    def db_top(path: Path, col: str, name: str) -> pl.DataFrame:
        return (pl.scan_parquet(path).select(pl.col("qid").cast(pl.Int64), col)
                .filter(pl.col(col).is_finite()).group_by("qid").agg(pl.col(col).max().alias(name)).collect())

    db_v5 = db_top(v5_path, "q", "db_v5_top")
    db_v4 = db_top(q.DEFAULT_FR_W1, "writer_analog_mixed", "db_v4_top")
    e2e = (pl.scan_parquet(e2e_path).select(pl.col("qid").cast(pl.Int64), "p_absent")
           .group_by("qid").agg(pl.col("p_absent").first().alias("e2e_p_abs")).collect())
    mw = (bags.select("qid", "mass").join(e2e, on="qid", how="left")
          .join(db_v5, on="qid", how="left").join(db_v4, on="qid", how="left"))
    mass = np.clip(mw["mass"].to_numpy().astype(np.float64), 50.0, None)
    p_abs = sum(pct_rank(col) for col in (
        mw["e2e_p_abs"].to_numpy(), -mw["db_v5_top"].to_numpy() / mass, -mw["db_v4_top"].to_numpy() / mass,
    )) / 3.0
    req_path = replay / "s2_router_q549.parquet"
    requests = (pl.read_parquet(req_path, columns=["qid", "admit"]).with_columns(pl.col("qid").cast(pl.Int64))
                .join(mw.select("qid").with_columns(pl.Series("p_absent", p_abs)), on="qid", validate="1:1")
                .join(bags.select("qid", "fold_family"), on="qid", validate="1:1")
                .join(geometry.select("qid", *(f"gap_{s}" for s in q.SLOTS)), on="qid", validate="1:1").sort("qid"))
    if len(requests) != 549:
        raise ValueError("W1 C3 replay lost requests from the signed 20% prefix")
    scored_path = replay / "scores/s2_router_k16_scored.parquet"
    capped = (
        pl.read_parquet(scored_path).join(requests.select("qid", "p_absent"), on="qid", validate="m:1")
        .join(db_v5, on="qid", how="left", validate="m:1")
        .join(db_v4, on="qid", how="left", validate="m:1")
        .with_columns(v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
                      v4_gap=pl.col("v4_canon") - pl.col("db_v4_top"))
        .filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
        .sort("qid", "key")
    )
    placement = replay / "placement_v7_s2router_export"
    models = placement / "models/k16_3eng/omni_only"
    plans, model_files = [], []
    for fold, held in requests.partition_by("fold_family", as_dict=True).items():
        path = models / f"fold-{fold[0]}-risk1.json"
        plans.append(V7Placement.load(path).plan(capped.join(held.select("qid"), on="qid", how="semi"), held))
        model_files.append(path)
    plan = pl.concat(plans)
    ranked = apply_actions(parent, plan, geometry, capped)
    ledger, rivals = rank_ledger(bags.select("qid", "family", "cls", "truth_key", "truth_formula", "mass", "adducts"),
                                ranked)
    verified = (capped.join(requests.filter("admit").select("qid"), on="qid", how="semi")
                .select("qid", pl.col("key").alias("truth_key")).unique()
                .with_columns(verified_prefix_truth=pl.lit(True)))
    ledger = (ledger.join(bags.select("qid", "any_candidate_identity_donor"), on="qid", validate="1:1")
              .join(verified, on=["qid", "truth_key"], how="left", validate="1:1")
              .with_columns(pl.col("verified_prefix_truth").fill_null(False))
              .with_columns(loss=pl.when((pl.col("loss") == "missing_ranked_key") & pl.col("verified_prefix_truth"))
                            .then(pl.lit("verified_truth_omitted")).otherwise("loss")))
    disjoint = ledger.filter(~pl.col("any_candidate_identity_donor")).drop("any_candidate_identity_donor")
    proof = placement / "qualification.json"
    expected = read(proof)["pools"]["k16_3eng"]["arms"]["omni_only"]["policies"]["risk1"]
    if not (len(disjoint) == 1713 and np.isclose(disjoint["rr"].mean(), expected["disjoint_mrr"], atol=1e-10)
            and np.isclose(ledger["rr"].mean(), expected["strict_mrr"], atol=1e-10)):
        raise ValueError(f"W1 C3 qualification changed: {disjoint['rr'].mean()}, {ledger['rr'].mean()}")
    return disjoint, rivals.join(disjoint.select("qid"), on="qid", how="semi"), [
        q.BAGS_P, req_path, parent_path, parent_proof, scored_path, v5_path, q.DEFAULT_FR_W1, e2e_path,
        *model_files, proof,
    ]


def apply_actions(parent: pl.DataFrame, plan: pl.DataFrame, geometry: pl.DataFrame,
                  generated: pl.DataFrame) -> pl.DataFrame:
    parent_order = (parent.filter(pl.col("legacy_2q").is_finite())
                    .with_columns(unkeyed=pl.when(pl.col("key").is_null()).then("ik14"))
                    .sort("legacy_2q", descending=True, maintain_order=True)
                    .unique(["qid", "key", "unkeyed"], keep="first")
                    .with_columns(level=pl.col("legacy_2q").rank("min", descending=True).over("qid")))
    levels = geometry.unpivot(on=[f"gap_{s}" for s in qualification.SLOTS], index="qid",
                              variable_name="slot", value_name="gap").with_columns(
        pl.col("slot").str.strip_prefix("gap_").cast(pl.Int32))
    inserts = (plan.explode("keys", "slots", empty_as_null=False)
               .rename({"keys": "key", "slots": "slot"}).filter(pl.col("key").is_not_null())
               .join(levels, on=["qid", "slot"], how="left", validate="m:1", maintain_order="left")
               .with_columns(order=pl.int_range(1, pl.len() + 1).over("qid", "gap"),
                             size=pl.len().over("qid", "gap")))
    if (inserts["gap"].null_count() or inserts.select("qid", "key").is_duplicated().any()
            or inserts.join(parent_order.select("qid", "key"), on=["qid", "key"], how="semi").height):
        raise ValueError("C3 plan contains an unbound slot, repeated key or existing shelf key")
    if "formula" in generated.columns:
        forms = generated.select("qid", "key", "formula").unique()
        inserts = inserts.join(forms, on=["qid", "key"], how="left", validate="1:1", maintain_order="left")
    else:
        inserts = inserts.with_columns(formula=pl.lit(None, dtype=pl.String))
    cols = ["qid", "ik14", "key", "formula", "score"]
    return pl.concat([
        parent_order.with_columns(score=-pl.col("level").cast(pl.Float64)).select(cols),
        inserts.with_columns(ik14=pl.col("key"), score=-pl.col("gap") + 1 - pl.col("order") / (1 + pl.col("size")))
        .select(cols),
    ], how="vertical_relaxed")


CATEGORIES = (
    "top1", "top_tie", "missing_ranked_key", "verified_truth_omitted",
    "replicate_scale_separated", "replicate_scale_overlap", "cross_formula", "unresolved",
)


def classify(ledger: pl.DataFrame, rivals: pl.DataFrame, evidence: pl.DataFrame) -> pl.DataFrame:
    joined = rivals.join(evidence, on=["qid", "rival_key"], how="left", validate="m:1")
    pair = pl.col("replicate_scale_status")
    result = joined.group_by("qid").agg(
        (pair == "separated").fill_null(False).any().alias("separated"),
        (pair == "overlap").fill_null(False).all().alias("overlap"),
        (~pl.col("same_formula")).fill_null(False).all().alias("cross_formula"),
    )
    return ledger.join(result, on="qid", how="left", validate="1:1").with_columns(
        loss=pl.when(pl.col("loss") != "strict_rank_loss").then("loss")
        .when("separated").then(pl.lit("replicate_scale_separated"))
        .when("overlap").then(pl.lit("replicate_scale_overlap"))
        .when("cross_formula").then(pl.lit("cross_formula"))
        .otherwise(pl.lit("unresolved"))
    ).drop("separated", "overlap", "cross_formula")


def loss_rates(rows: pl.DataFrame, *, mix: dict[str, float] | None = None) -> dict:
    if rows.is_empty():
        return {"n": 0}
    _, family = np.unique(rows["family"].to_numpy(), return_inverse=True)
    categories = rows["loss"].to_numpy()
    flags = np.column_stack([categories == label for label in CATEGORIES])
    rr = rows["rr"].to_numpy()
    values = np.column_stack([flags, rr, np.ones(len(rr))])
    n_families = family.max() + 1
    rng = np.random.default_rng(20261128)
    weights = rng.multinomial(n_families, np.full(n_families, 1 / n_families), size=2000)
    strata = {name: rows["cls"].to_numpy() == name for name in mix} if mix else {"all": np.ones(len(rr), bool)}
    point = np.zeros(values.shape[1] - 1)
    samples = np.zeros((len(weights), len(point)))
    boundary = 0.0
    for name, mask in strata.items():
        if not mask.any():
            return {"n": len(rows), "missing_class": name}
        contribution = np.zeros((n_families, values.shape[1]))
        np.add.at(contribution, family[mask], values[mask])
        totals = weights @ contribution
        use = mix[name] if mix else 1.0
        boundary += use * 1.959964**2 / (np.unique(family[mask]).size + 1.959964**2)
        point += use * values[mask, :-1].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            samples += use * (totals[:, :-1] / totals[:, -1:])
    intervals = np.nanquantile(samples, [.025, .975], axis=0).T
    intervals[point == 0, 1] = boundary
    intervals[point == 1, 0] = 1 - boundary
    lost_n = int((categories != "top1").sum())
    return {
        "n": len(rows), "families": int(n_families), "loss_n": lost_n,
        "rates": {
            name: {"estimate": float(value), "ci95": intervals[i].tolist(),
                   **({"count": int(flags[:, i].sum())} if i < len(CATEGORIES) else {})}
            for i, (name, value) in enumerate(zip((*CATEGORIES, "rr"), point, strict=True))
        },
    }


def loss_composition(rows: pl.DataFrame, fields: tuple[str, ...]) -> dict:
    """Shares of each kind of loss across strata, conditional on the loss kind."""
    _, families = np.unique(rows["family"].to_numpy(), return_inverse=True)
    n = np.unique(families).size
    rng = np.random.default_rng(20261128)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    categories = rows["loss"].to_numpy()
    output = {}
    for field in fields:
        labels, groups = np.unique(rows[field].cast(pl.String).fill_null("unclassified").to_numpy(), return_inverse=True)
        output[field] = {label: {} for label in labels}
        for case in CATEGORIES[1:]:
            selected = categories == case
            if not selected.any():
                continue
            counts = np.zeros((n, len(labels)))
            np.add.at(counts, (families[selected], groups[selected]), 1)
            observed = counts.sum(axis=0)
            samples = weights @ counts
            totals = samples.sum(axis=1)
            ci = np.quantile(samples[totals > 0] / totals[totals > 0, None], [.025, .975], axis=0)
            family_count = np.unique(families[selected]).size
            boundary = 1.959964**2 / (family_count + 1.959964**2)
            ci[1, observed == 0] = boundary
            ci[0, observed == selected.sum()] = 1 - boundary
            for i, label in enumerate(labels):
                output[field][label][case] = {
                    "estimate": float(observed[i] / selected.sum()), "ci95": ci[:, i].tolist()
                }
    return output


def with_strata(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        adduct=pl.when(pl.col("adducts").list.len() == 1).then(pl.col("adducts").list.first())
        .when(pl.col("adducts").list.len() > 1).then(pl.lit("mixed")).otherwise(pl.lit("unknown")),
        mass_bin=pl.when(pl.col("mass").is_null()).then(pl.lit("unknown"))
        .when(pl.col("mass") < 350).then(pl.lit("<350"))
        .when(pl.col("mass") < 550).then(pl.lit("350–549"))
        .otherwise(pl.lit("≥550")),
    )


def stratum_rates(ledger: pl.DataFrame) -> dict:
    dimensions = ("adduct", "mass_bin", "cls")
    shares = loss_composition(ledger, dimensions)
    tables = {}
    for field in dimensions:
        tables[field] = {}
        for (key,), group in ledger.partition_by(field, as_dict=True).items():
            label = str(key or "unclassified")
            tables[field][label] = {**loss_rates(group), "share_of_panel_loss_type": shares[field][label]}
    return tables


def w1_copy_roles(data: Path) -> tuple[pl.DataFrame, list[Path]]:
    manifest = data / W1_NOVEL_DONORS
    role = read(manifest)["tables"]["donors"]
    donor_path = signed(manifest.parent / role["path"], role["digest"])
    parent = qualification.PREFIX_PRIOR
    labels = qualification.BAGS_P
    misses = (pl.read_parquet(parent, columns=["qid", "bag_id", "parent_hit"])
              .filter(~pl.col("parent_hit"))
              .join(pl.read_parquet(labels, columns=["qid", "bag_id", "truth_key"]), on=["qid", "bag_id"],
                    validate="1:1"))
    donors = (pl.read_parquet(donor_path, columns=["bag_id", "key", "exact_eligible"])
              .filter("exact_eligible").select("bag_id", truth_key="key"))
    flagged = misses.join(donors, on=["bag_id", "truth_key"], how="semi").select("qid")
    return flagged.with_columns(c3_copy_exposed=pl.lit(True)), [manifest, donor_path, parent, labels]


def summarize(data: Path, out: Path) -> None:
    pair_path = out / "identifiability_pairs.parquet"
    pair_tape = pl.read_parquet(pair_path, columns=["panel", "qid", "rival_key", "replicate_scale_status"])
    binding_path = out / "identifiability_queries.parquet"
    binding = pl.read_parquet(binding_path, columns=["panel", "qid", "truth_key"])
    report = {}
    flagged, copy_sources = w1_copy_roles(data)
    inputs = {"identifiability_pairs": pair_path, "identifiability_roster": binding_path, "w1_copy": copy_sources}
    for name, lane in (("w1", "w1"), ("h1", "h1-k128")):
        query_path = out / f"{name}-loss-queries.parquet"
        rival_path = out / f"{name}-loss-rivals.parquet"
        inputs[name] = [query_path, rival_path]
        ledger, rivals = pl.read_parquet(query_path), pl.read_parquet(rival_path)
        ids = ["qid", "truth_key"]
        bound = binding.filter(panel=lane).select(ids).cast({"qid": ledger.schema["qid"]}).sort(ids)
        if not bound.equals(ledger.select(ids).sort(ids)):
            raise ValueError(f"{name}: rank and replicate truth rosters differ")
        evidence = pair_tape.filter(panel=lane).drop("panel").cast({"qid": ledger.schema["qid"]})
        ledger = with_strata(classify(ledger, rivals, evidence))
        if name == "w1":
            ledger = ledger.join(flagged.cast({"qid": ledger.schema["qid"]}), on="qid", how="left", validate="1:1")
            ledger = ledger.with_columns(pl.col("c3_copy_exposed").fill_null(False))
            if ledger["c3_copy_exposed"].sum() != 21:
                raise ValueError("W1 C3 exact-donor sensitivity does not match the 21 known queries")
        ledger.write_parquet(out / f"{name}-loss-attribution.parquet")
        tables = {"overall": loss_rates(ledger), "board_mix": loss_rates(ledger, mix=CLASS_MIX)}
        if name == "w1":
            tables["novel_copy_closed"] = loss_rates(ledger.filter(~pl.col("c3_copy_exposed")))
        report[name] = tables | stratum_rates(ledger)
    receipt.write(out / "loss-summary.json", receipt.receipt(inputs, report))


def archived_w1_stage2(data: Path, out: Path) -> None:
    scores = data / W1_STAGE2
    roster = data / "tmp/c3_open_20261126/issuance/full-read/blind-per-query.parquet"
    parent = data / W1_PARENT / "w1.parquet"
    table = pl.read_parquet(scores, columns=["qid", "family", "capped_prior"]).rename({"capped_prior": "rr"})
    labels = pl.read_parquet(roster, columns=["qid", "family", "cls", "adducts", "mass", "parent_hit"])
    table = table.join(labels, on=["qid", "family"], validate="1:1")
    truth = (pl.scan_parquet(parent).select("qid", "is_true").filter("is_true")
             .select("qid").unique().collect())
    if (len(table) != 1713 or not table["parent_hit"].equals(table["qid"].is_in(truth["qid"].implode()))
            or table.filter((pl.col("rr") > 0) & ~pl.col("parent_hit")).height):
        raise ValueError("W1 Stage2 OOF rows differ from the archived truth-support witness")
    table = table.with_columns(loss=pl.when(pl.col("rr") == 1).then(pl.lit("top1"))
                               .when(~pl.col("parent_hit")).then(pl.lit("missing_ranked_key"))
                               .otherwise(pl.lit("unresolved")))
    query_tape = out / "w1-stage2-oof.parquet"
    table.write_parquet(query_tape)
    scope_names = {"top1": "unique_top1", "missing_ranked_key": "catalogue_parent_miss",
                   "unresolved": "proposed_without_unique_top1", "rr": "rr"}
    summaries = {}
    for name, mix in (("overall", None), ("board_mix", CLASS_MIX)):
        result = loss_rates(table, mix=mix)
        result["rates"] = {label: result["rates"][key] for key, label in scope_names.items()}
        summaries[name] = result
    receipt.write(out / "w1-stage2-oof.json", receipt.receipt(
        {"scores": scores, "labels": roster, "parent": parent, "output": query_tape},
        {**summaries,
         "scope": "W1 held-family capped-prior Stage2 control on its fixed parent, before C3"},
    ))


def live_h1(data: Path, out: Path) -> None:
    """Decompose the published-kernel H1 replay once its signed answer tape is available."""
    home = data / H1_LIVE
    active = home / "tree/v7/work/active-v7"
    pipeline = active / "pipeline.json"
    proof = read(pipeline)
    conf = proof["config"]
    if conf["n_queries"] != 154 or conf["c3_fell_back"] or conf["c3"]["requests"]:
        raise ValueError("published-kernel H1 replay must cover all owners with C3 bypass")
    answers_path = signed(active / "answers.parquet", proof["inputs"]["answers"])
    bundle = home / "input/package-v7/casmi-c3-v7.json"
    signed(bundle, proof["inputs"]["bundle"])
    parent_path = active / "v7-parent.parquet"
    query_path = home / "tree/data/test/queries.parquet"
    truths_path = home / "truths.parquet"
    fixed = data / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet"
    frozen = pl.read_parquet(fixed).filter(variant="primary").rename({"qid": "archive_qid"})
    truth_columns = ["molecule_id", "truth_key"]
    roster = (read_queries(query_path).select("qid", "molecule_id", "spectra")
              .join(pl.read_parquet(truths_path), on="molecule_id", validate="1:1")
              .join(frozen.select(*truth_columns, "archive_qid", "truth_smiles", "truth_formula", "mass", "adducts",
                                  "family", archive_scans=pl.col("spectra").list.len()),
                    on=truth_columns, validate="1:1"))
    if len(roster) != 154 or not roster["archive_scans"].equals(roster["spectra"].list.len(), check_names=False):
        raise ValueError("published-kernel H1 replay uses a different acquisition roster")
    parent = pl.read_parquet(parent_path, columns=["qid", "smiles", "formula", "score"]).filter(pl.col("score").is_finite())
    qtype = roster.schema["qid"]
    parent = parent.with_columns(pl.col("qid").cast(qtype))
    keys = keys_sharing(parent["smiles"].to_list(), roster["truth_smiles"].to_list(), workers=grant(),
                        groups=parent["qid"].to_numpy(), target_groups=roster["qid"].to_numpy())
    hits = (parent.select("qid").with_columns(pl.Series("truth_key", keys.astype(str)))
            .join(roster.select("qid", "truth_key"), on=["qid", "truth_key"], how="semi").unique())
    issued = pl.read_parquet(answers_path, columns=["qid", "smiles"]).with_columns(pl.col("qid").cast(qtype))
    if not issued.select("qid").sort("qid").equals(roster.select("qid").sort("qid")):
        raise ValueError("issued H1 lists do not cover the registered roster")
    issued = (issued.explode("smiles", empty_as_null=False)
              .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid")))
    if (issued["rank"] > MAX_RANK).any():
        raise ValueError("issued H1 list exceeds the release cutoff")
    distinct = issued["smiles"].unique().drop_nulls()
    keyed = pl.DataFrame({"smiles": distinct, "key": metric_keys(distinct.to_list(), workers=grant()).astype(str)})
    count_issued = len(issued)
    issued = (issued.join(keyed, on="smiles", how="left", validate="m:1")
              .join(roster.select("qid", "truth_key", "truth_formula"), on="qid", validate="m:1")
              .join(parent.select("qid", "smiles", "formula").unique(), on=["qid", "smiles"], validate="m:1"))
    if count_issued != len(issued) or issued["key"].null_count():
        raise ValueError("an issued H1 drawing does not correspond to a scored parent row")
    rank = (issued.with_columns(truth_rank=pl.col("rank").filter(pl.col("key") == pl.col("truth_key")).min().over("qid"))
            .group_by("qid").agg(pl.col("truth_rank").first(),
                                 same_formula_rival=((pl.col("formula") == pl.col("truth_formula")) &
                                                     (pl.col("rank") < pl.col("truth_rank").fill_null(MAX_RANK + 1))).any()))
    if rank.join(hits, on="qid", how="anti")["truth_rank"].is_not_null().any():
        raise ValueError("issued truth key is missing from the scored H1 parent")
    ledger = (roster.join(rank, on="qid", how="left", validate="1:1")
              .join(hits.select("qid", proposed=pl.lit(True)), on="qid", how="left", validate="1:1")
              .with_columns(pl.col("proposed").fill_null(False), rr=(1.0 / pl.col("truth_rank")).fill_null(0.0))
              .with_columns(loss=pl.when(~pl.col("proposed")).then(pl.lit("missing_ranked_key"))
                            .when(pl.col("truth_rank") == 1).then(pl.lit("top1"))
                            .when(~pl.col("same_formula_rival")).then(pl.lit("cross_formula"))
                            .otherwise(pl.lit("unresolved"))))
    ledger = with_strata(ledger.with_columns(cls=pl.lit(None, dtype=pl.String)))
    ledger_path = out / "h1-live-losses.parquet"
    ledger.drop("truth_smiles").write_parquet(ledger_path)
    receipt.write(out / "h1-live-losses.json", receipt.receipt(
        {"pipeline": pipeline, "bundle": bundle, "answers": answers_path, "parent": parent_path,
         "queries": query_path, "truths": truths_path, "frozen": fixed, "ledger": ledger_path},
        {"overall": loss_rates(ledger), **stratum_rates(ledger),
         "scope": "H1 issued orders and scored parent for the published active-v7 kernel"},
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--live-h1", action="store_true")
    args = parser.parse_args()
    if args.live_h1:
        live_h1(args.data.resolve(), args.out)
        return
    if args.archive_only:
        archived_w1_stage2(args.data.resolve(), args.out)
        return
    if args.summary_only:
        summarize(args.data.resolve(), args.out)
        return
    for name, run in (("h1", h1), ("w1", w1)):
        with usage.Scope() as scope:
            ledger, rivals, inputs = run(args.data.resolve())
            paths = [args.out / f"{name}-loss-{suffix}.parquet" for suffix in ("queries", "rivals")]
            ledger.write_parquet(paths[0])
            rivals.write_parquet(paths[1])
        receipt.write(args.out / f"{name}-loss-replay.json", receipt.receipt(
            {"tapes": list(dict.fromkeys(inputs)), "outputs": paths}, {"n": len(ledger), "mrr": ledger["rr"].mean(),
                                                                      "usage": scope.report()}))


if __name__ == "__main__":
    main()
