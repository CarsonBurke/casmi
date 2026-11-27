"""Read the LOTUS prior on signed frozen spectra and matched synthetic cohort batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.compset_align.read import _rhos
from scripts.frontier_autopsy.ranking import Layout, values
from scripts.frontier_autopsy.sources import forward, forward_fit
from scripts.iso_unified.evaluate import paired
from scripts.lotus_eb import cohorts, posterior, rehearsal, taxonomy
from scripts.lotus_eb.posterior import Catalogue, MARGIN, RANK_WEIGHTS, RankContext, rerank, tie_positions
from scripts.multistep_tic.inputs import lanes

ROOT = Path("data/tmp/codex_lotus_eb_20261126")
PANELS = {"h1-k128", "np500-table", "np500-table_perm", "w1-disjoint"}
ID = ("panel", "qid")
ARMS = ("native", "eb")


def prepare(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    seal, inputs = forward_fit(data)
    query_tables, candidate_tables = [], []
    for panel in lanes(data, PANELS):
        score, sides = forward(data, panel, seal)
        identity = ["qid", "ik14"] if panel.name.startswith("np500-") else ["bag_id", "qid", "ik14"]
        rows = (panel.rows.select(*identity, "formula", "key", "is_true")
                .join(score.select(*identity, native="forward"), on=identity, validate="1:1")
                .with_columns(qid=pl.col("qid").cast(pl.Int64), panel=pl.lit(panel.name)))
        if len(rows) != len(panel.rows) or not rows["native"].is_finite().all():
            raise ValueError(f"{panel.name}: unexpected physical likelihood support")
        # For cohort taxonomy use a known unique archived truth drawing if it exists.
        drawing = rows.filter("is_true").group_by("qid").agg(
            truth_ik14=pl.when(pl.col("ik14").n_unique() == 1).then(pl.col("ik14").first()),
        )
        cls = pl.col("cls") if "cls" in panel.queries.columns else pl.lit(None, pl.String).alias("cls")
        queries = (panel.queries.select("qid", "truth_key", "pool", cls,
                                       family=pl.concat_str(pl.lit(panel.name), "family", separator="/"))
                   .with_columns(qid=pl.col("qid").cast(pl.Int64), panel=pl.lit(panel.name))
                   .join(drawing, on="qid", how="left", validate="1:1"))
        # An unkeyed drawing remains a rival under the held scorer's established rule.
        rows = (rows.with_columns(key=pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")))
                .sort(*ID, "native", "ik14", descending=[False, False, True, False])
                .unique([*ID, "key"], keep="first", maintain_order=True))
        query_tables.append(queries)
        candidate_tables.append(rows.select(*ID, "key", "ik14", "formula", "native", "is_true"))
        inputs.extend([*panel.inputs, *sides])
    return pl.concat(query_tables).sort(ID), pl.concat(candidate_tables), list(dict.fromkeys(inputs))


def anchor_rows(rows: pl.DataFrame) -> pl.DataFrame:
    if rows.select(*ID, "key").is_duplicated().any():
        raise ValueError("anchor inputs must be one drawing per competition key")
    return (rows.sort(*ID, "native", "ik14", descending=[False, False, True, False])
            .group_by(ID).agg(pl.col("ik14", "key").first(), n=pl.len(),
                              gap=pl.col("native").first() - pl.col("native").get(1, null_on_oob=True))
            .filter((pl.col("n") >= 2) & (pl.col("gap") > MARGIN) & ~pl.col("key").str.starts_with("!"))
            .sort(ID))


def score_batches(rows: pl.DataFrame, assignments: pl.DataFrame, catalogue: Catalogue) -> tuple[pl.DataFrame, pl.DataFrame]:
    if set(rows.columns) != {*ID, "key", "ik14", "formula", "native"} or set(assignments.columns) != {*ID, "batch"}:
        raise ValueError("taxonomy inference requires label-free candidate scores and opaque assignments")
    bound = rows.join(assignments, on=ID, how="inner", validate="m:1")
    out, diagnostics = [], []
    for group in bound.partition_by("batch", maintain_order=False):
        ordered = group.sort(*ID, "native", "ik14", descending=[False, False, True, False])
        anchors = (anchor_rows(ordered).sort("gap", *ID, descending=[True, False, False])
                   .unique("key", keep="first", maintain_order=True))
        ids = anchors.select("key", "ik14").rows()
        context = {rank: RankContext.fit(ids, catalogue.annotations[rank], catalogue.p0[rank])
                   for rank in RANK_WEIGHTS}
        scores = ordered["native"].to_numpy()
        updated = scores.copy()
        panels, qids = ordered["panel"].to_numpy(), ordered["qid"].to_numpy()
        keys, formulas = ordered["key"].to_numpy(), ordered["formula"].to_numpy()
        drawings = ordered["ik14"].to_list()
        bounds = np.r_[0, np.flatnonzero((qids[1:] != qids[:-1]) | (panels[1:] != panels[:-1])) + 1, len(scores)]
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            eligible = tie_positions(scores[a:b], formulas[a:b])
            new, active, n_supported = rerank(scores[a:b], drawings[a:b], eligible,
                                            keys[a], context, catalogue.annotations)
            updated[a:b] = new
            diagnostics.append({
                "panel": panels[a], "qid": int(qids[a]),
                "tie": len(eligible) >= 2, "tie_keys": len(eligible),
                "supported": n_supported >= 2, "active_ranks": sum(v[0] for v in active.values()),
                "changed": bool(np.any(scores[a:b] != new)),
                "leader_changed": bool(np.argmax(new) != 0), "context_keys": len(ids),
            })
        out.append(ordered.select(*ID, "key").with_columns(eb=pl.Series(updated)))
    if not out:
        return rows.select(*ID, "key").head(0).with_columns(pl.lit(None, pl.Float64).alias("eb")), pl.DataFrame()
    return pl.concat(out), pl.DataFrame(diagnostics)


def score_read(
    queries: pl.DataFrame, candidates: pl.DataFrame, assignments: pl.DataFrame, catalogue: Catalogue, view: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    delta, diagnostics = score_batches(candidates.drop("is_true"), assignments, catalogue)
    joined = candidates.join(delta, on=[*ID, "key"], how="inner", validate="1:1")
    if joined.height != candidates.join(assignments, on=ID, how="semi").height:
        raise ValueError("the taxonomic score changed the supported slate")
    outcomes = []
    for q in queries.join(assignments, on=ID, how="inner", validate="1:1").partition_by("panel"):
        q = q.sort("qid")
        r = joined.filter(pl.col("panel") == q["panel"][0])
        layout = Layout.from_rows(r, q)
        outcomes.append(q.select(*ID, "family", "pool", "cls", "batch").with_columns(
            *(pl.Series(name, layout.rr(values(r, name))) for name in ARMS),
        ))
    if not outcomes:
        return pl.DataFrame(), joined
    return (pl.concat(outcomes).join(diagnostics, on=ID, how="left", validate="1:1")
            .with_columns(pl.col("tie", "supported", "changed", "leader_changed").fill_null(False),
                          pl.col("tie_keys", "active_ranks", "context_keys").fill_null(0), view=pl.lit(view))), joined


def summary(frame: pl.DataFrame) -> dict:
    if not len(frame):
        return {"queries": 0}
    return {
        "queries": len(frame), **{f"mrr_{a}": frame[a].mean() for a in ARMS},
        "delta": paired((frame["eb"] - frame["native"]).to_numpy(), frame["family"].to_numpy()),
        **{f"{name}_queries": int(frame[name].sum())
           for name in ("tie", "supported", "changed", "leader_changed")},
        "any_active_rank_queries": int((frame["active_ranks"] > 0).sum()),
        "rank_wins": int((frame["eb"] > frame["native"]).sum()),
        "rank_losses": int((frame["eb"] < frame["native"]).sum()),
    }


def evaluate(data: Path, index: Path, out: Path) -> dict:
    with usage.Scope() as scope:
        index_receipt = index / "taxonomy.json"
        recorded = json.loads(index_receipt.read_text())
        table_path = signed(index / "taxonomy.parquet", recorded["outputs"]["taxonomy.parquet"])
        table = pl.read_parquet(table_path)
        queries, candidates, inputs = prepare(data)
        anchor_tape = anchor_rows(candidates)
        visible_anchors, visible, public_sources = rehearsal.anchors(data)
        catalogue = Catalogue(table, pl.concat([candidates["ik14"], visible_anchors["ik14"]]).unique())
        census = {
            **{p["panel"][0]: catalogue.census(p, table) for p in anchor_tape.partition_by("panel")},
            "public-rehearsal": visible | catalogue.census(visible_anchors, table),
        }
        for name in PANELS:
            if name not in census:
                census[name] = catalogue.census(anchor_tape.head(0), table)

        natural_assignment = queries.select(*ID, batch=pl.col("panel"))
        natural, native_rows = score_read(queries, candidates, natural_assignment, catalogue, "natural")
        panels = {p["panel"][0]: summary(p) for p in natural.partition_by("panel")}
        w1 = natural.filter(panel="w1-disjoint")
        w1_cells = {f"{p['pool'][0]}/{p['cls'][0]}": summary(p) for p in w1.partition_by("pool", "cls")}
        rho, _ = _rhos(native_rows.filter(panel="np500-table"), native_rows.filter(panel="np500-table_perm"),
                       ARMS, queries.filter(panel="np500-table"))

        assign, cohort = cohorts.group_cohorts(queries.filter(pl.col("panel") != "np500-table_perm"), table)
        focused, _ = score_read(queries, candidates, assign.select(*ID, batch=pl.col("single_batch")), catalogue,
                                "single-family")
        mixed, _ = score_read(queries, candidates, assign.select(*ID, batch=pl.col("mix_batch")), catalogue,
                              "uniform-mix")
        cohort["single_family_read"] = summary(focused)
        cohort["uniform_mix_read"] = summary(mixed)
        if len(focused):
            same = focused.sort(ID)
            diffuse = mixed.sort(ID)
            if not same.select(*ID, "native").equals(diffuse.select(*ID, "native")):
                raise ValueError("single-family and mixed allocations use different spectral baselines")
            cohort["focus_minus_mix"] = paired((same["eb"] - diffuse["eb"]).to_numpy(), same["family"].to_numpy())
            for name, frame in (("single_family_batches", focused), ("uniform_mix_batches", mixed)):
                cohort[name] = {str(x["batch"][0]): summary(x) for x in frame.partition_by("batch")}
        out.mkdir(parents=True, exist_ok=True)
        tape = out / "query-rr.parquet"
        pl.concat([x for x in (natural, focused, mixed) if len(x)], how="vertical_relaxed").sort(
            "view", *ID).write_parquet(tape)
        report = receipt.receipt(
            {"index": [index_receipt, table_path], "scores": inputs, "public_rehearsal": public_sources,
             "code": [Path(x.__file__) for x in (cohorts, posterior, rehearsal, taxonomy)]},
            {
                "format": "lotus-eb-frozen-taxonomy-v1", "panels": panels, "census": census, "w1_cells": w1_cells,
                "rank_weights": RANK_WEIGHTS, "pseudokeys": posterior.STRENGTH,
                "minimum_annotated_context": posterior.MIN_ANCHORS, "margin": MARGIN,
                "rank_activation_se": posterior.ACTIVATION_SE,
                "cohorts": cohort, "np500_right_swap_spearman": rho,
                "gates": {
                    "uniform_mix_delta_ge_minus_0p002": (
                        cohort["uniform_mix_read"]["delta"]["delta"] >= -.002 if cohort["control_valid"] else None
                    ),
                    "synthetic_family_delta_ge_0p03": None if not len(focused) else cohort["single_family_read"]["delta"]["delta"] >= .03,
                    "np500_swap_mrr_le_0p100": panels["np500-table_perm"]["mrr_eb"] <= .100,
                },
            },
        )
        report["outputs"] = {tape.name: receipt.file_digest(tape)}
    report["usage"] = scope.report()
    receipt.write(out / "report.json", report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("index", "read"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.step == "index":
        with usage.Scope() as scope:
            result = taxonomy.build(args.data, args.out / "index")
        print(json.dumps({"census": result["census"], "usage": scope.report()}))
    else:
        result = evaluate(args.data, args.out / "index", args.out / "read")
        print(json.dumps({
            **{k: result["config"][k] for k in ("panels", "gates")},
            "cohorts": {k: result["config"]["cohorts"][k] for k in ("single_family_read", "uniform_mix_read")},
            "usage": result["usage"],
        }))


if __name__ == "__main__":
    main()
