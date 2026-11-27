"""Replay the active Omni K16 C3 policy on matched archival V2 and v7 routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.c3_placement import ACTIONS, SLOTS, WIDTHS, decide, positions, top_candidates
from casmi.aligned.c3_wide_placement import WidePlacement, feature_arrays
from casmi.forward.refit import signed
from casmi.metric import MAX_RANK
from scripts.c3_rerank import w1
from scripts.c3_rerank.active_v6_calibration import plan
from scripts.c3_rerank.report import blend
from scripts.c3_rerank.widen_report import read_scores, routes
from scripts.editsearch.c3_w1_oof_placement import exact_geometry, placements
from scripts.editsearch.c3_w1_writer_issue import read, sources
from scripts.four_engine_regime.route import TAPE, TAPE_SHA
from scripts.four_engine_regime.route_inputs import parent_scope, route_guard
from scripts.frontier_autopsy.sources import pinned
from scripts.iso_unified.evaluate import expected_rr, paired

BUDGETS = (20, 30, 50)
SYSTEM = 2750
PREFIX_COUNT = SYSTEM * 20 // 100
V7 = Path("tmp/gemini_20261125/e2e_v7")
NATIVE = Path("tmp/iso_rag_20261125/wide-donors/w1-input/input.json")
WIDE = Path("tmp/c3_rerank_20261126/widened-w1")
PREFIX = WIDE.parent / "physical-k16"
ACTIVE = Path("tmp/kaggle_c3_live_20261126/active-v6-calibration-parity")
RELEASE = Path("tmp/kaggle_c3_live_20261126/package-v4-r5")
PREFIX_RR = "omni_rrf_at16_guarded"
POLICY = "omni_only_ridge_risk2"
ACT = {a: i for i, a in enumerate(ACTIONS)}
STATE = {"skip": 0, "prefix80": 1, "suffix512": 2}


def router_ranks(probability: np.ndarray, qid: np.ndarray) -> np.ndarray:
    """Rank finite probabilities before projecting to the strict outcome cohort."""
    finite = np.isfinite(probability)
    if len(probability) != len(qid) or len(np.unique(qid)) != len(qid) or (
            (probability[finite] < 0) | (probability[finite] > 1)).any():
        raise ValueError("route requires unique queries and calibrated probabilities")
    active = np.flatnonzero(finite)
    order = active[np.lexsort((qid[finite], -probability[finite]))]
    result = np.full(len(qid), len(qid) + 1, dtype=np.int32)
    result[order] = np.arange(1, len(active) + 1)
    return result


def v7_probabilities(data: Path, bags: pl.DataFrame, files: dict) -> pl.DataFrame:
    score_receipt = data / V7 / "w1.receipt.json"
    summary = data / V7 / "e2e-v7-summary.json"
    stamp = read(score_receipt)
    if (stamp["inputs"]["checkpoint"] != read(summary)["checkpoint"]
            or stamp["config"]["library_ablated"] is not False or stamp["config"]["candidates"] != 128):
        raise ValueError("W1 route needs the signed full-context v7 C3 probability")
    score = signed(data / V7 / "w1.parquet", stamp["output"])
    geometry = data / NATIVE
    native = read(geometry)
    for name in ("bags", "candidates"):
        if native["tables"][name]["digest"] != stamp["inputs"][name]:
            raise ValueError("v7 gate uses a different W1 acquisition or candidate roster")
        files[f"v7_{name}"] = signed(geometry.parent / native["tables"][name]["path"], stamp["inputs"][name])
    physical = pl.read_parquet(files["v7_bags"]).sort("bag_id")
    if not physical.select("bag_id", "spectra").equals(bags.select("bag_id", "spectra").sort("bag_id")):
        raise ValueError("v7 scored different physical W1 scans")
    ids = ["bag_id", "qid", "ik14"]
    raw = pl.read_parquet(score, columns=[*ids, "p_absent"])
    canonical = pl.read_parquet(files["v7_candidates"], columns=ids)
    if (len(raw) != 351632 or raw.select(ids).is_duplicated().any()
            or not raw.select(ids).sort(ids).equals(canonical.sort(ids))):
        raise ValueError("v7 probabilities differ from signed native K128 rows")
    collapsed = raw.group_by("bag_id", "qid").agg(
        pl.col("p_absent").filter(pl.col("p_absent").is_finite()).first().alias("p_v7"),
        pl.col("p_absent").filter(pl.col("p_absent").is_finite()).n_unique().alias("finite_values"),
    )
    if (collapsed["finite_values"] > 1).any():
        raise ValueError("one W1 bag produced conflicting v7 probabilities")
    result = bags.select("bag_id", "qid").join(collapsed.drop("finite_values"),
              on=["bag_id", "qid"], how="left", validate="1:1", maintain_order="left")
    if result["p_v7"].is_finite().sum() < SYSTEM // 2:
        raise ValueError("signed v7 route cannot fill the 50% request budget")
    files.update(v7_score=score, v7_score_receipt=score_receipt, v7_summary=summary, v7_input=geometry)
    return result.select("qid", "p_v7")


def prefix_actions(data: Path, calibration: dict, files: dict) -> tuple[pl.DataFrame, Path]:
    archive_root, archive, feature, _ = w1._archives(data)
    writer_plan = signed(archive_root / "oof_final/writer-multi-guarded.parquet",
                         calibration["inputs"]["writer_prefix_guarded_plan"])
    prefix_report = signed(data / PREFIX / "report/report.json", calibration["inputs"]["prefix_report"])
    prefix_query = signed(prefix_report.with_name("query.parquet"), calibration["inputs"]["prefix"])
    spec = signed(data / PREFIX / "scores/scores.json", read(prefix_report)["inputs"]["scores"])
    omnis = signed(spec.with_name("omni.parquet"), read(spec)["outputs"]["omni.parquet"])
    pool = w1.candidate_pool(data).select(*w1.ID, "writer_rank")
    physical = pool.filter(pl.col("writer_rank") <= 16)
    omni = pl.read_parquet(omnis, columns=[*w1.ID, "omni"])
    bound = physical.join(omni, on=w1.ID, validate="1:1")
    if len(bound) != len(physical) or len(bound) != len(omni):
        raise ValueError("physical Omni prefix changed writer drawings")
    fused, _ = blend(bound, ("omni",))
    scored = pool.join(fused.select(*w1.ID, "omni_rrf"), on=w1.ID, how="left", validate="1:1").sort("qid", "writer_rank")
    by_qid = {qid: (frame["key"].to_numpy(), frame["omni_rrf"].to_numpy())
             for (qid,), frame in scored.group_by("qid")}
    archived = pl.read_parquet(writer_plan, columns=["qid", "keys", "slots"]).sort("qid")
    output = []
    for qid, keys, slots in archived.iter_rows():
        order, weights = by_qid.get(qid, (np.empty(0, dtype=str), np.empty(0)))
        if len(keys) != len(slots) or order[:len(keys)].tolist() != keys:
            raise ValueError("archived prefix disagrees with its frozen candidate order")
        output.append(w1.rerank_prefix(order, weights, 16)[:len(keys)].tolist())
    files.update(prefix_manifest=prefix_report, prefix_query=prefix_query, prefix_omni=omnis,
                 prefix_score_manifest=spec, prefix_plan=writer_plan, prefix_features=feature,
                 prefix_oof=archive_root / "oof_final/report.json",
                 prefix_candidates=feature.with_name("candidates.parquet"), prefix_requests=feature.with_name("requests.parquet"),
                 prefix_writer_scores=archive_root / "oof_final/writer-scores.parquet")
    return archived.with_columns(pl.Series("keys", output, dtype=pl.List(pl.String)),
                                  pl.col("slots").cast(pl.List(pl.Int32))), prefix_query


def chosen_actions(req: pl.DataFrame, rows: pl.DataFrame, fit: Path, active: dict, files: dict,
                   mode: str) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Use each held family's own risk-2 calibration and export its pre-action outputs."""
    rows = rows.drop("p_absent") if "p_absent" in rows.columns else rows
    if mode == "v7":
        req = req.with_columns(pl.col("p_v7").alias("p_absent"))
    req = req.sort("qid")
    rows = (rows.join(req.filter("admit").select("qid", "p_absent"), on="qid", validate="m:1")
            .sort("qid", "key"))
    actions, logits, prices = [], [], []
    for fold in sorted(req["fold_family"].unique()):
        model_name = f"models/omni_only/fold-{fold}-risk2.json"
        ckpt = signed(fit.parent / model_name, active["outputs"][model_name])
        files[f"fold_{fold}_model"] = ckpt
        model = WidePlacement.load(ckpt)
        q = req.filter(pl.col("fold_family") == fold)
        x = rows.join(q.select("qid"), on="qid", how="semi", maintain_order="left")
        owner = np.searchsorted(q["qid"].to_numpy(), x["qid"].to_numpy())
        cx, qx = feature_arrays(x, q, model.readers)
        p, cost, log_z = model.predict(cx, owner, qx)
        top, probs, counts = top_candidates(x["key"].to_numpy(), owner, p, len(q))
        gaps = q.select(*(f"gap_{s}" for s in SLOTS)).to_numpy()
        predicted = decide(probs, positions(gaps), model.risk * cost, counts, q["admit"].to_numpy())
        actions.append(plan(top, predicted, q))
        with np.errstate(divide="ignore"):
            logit = np.log(p) + log_z[owner]
        logits.append(x.select("qid", "key").with_columns(p_hit=pl.Series(p), logit=pl.Series(logit)))
        prices.append(q.select("qid", "p_absent", "admit", "fold_family", *(f"gap_{s}" for s in SLOTS))
                      .with_columns(cost=pl.Series((model.risk * cost).tolist(), dtype=pl.List(pl.Float64)),
                                    p_none=pl.Series(np.exp(-log_z))))
    return tuple(pl.concat(x).sort("qid") for x in (actions, logits, prices))


def load_suffix(data: Path, all_bags: pl.DataFrame, guarded: pl.DataFrame, geometry: pl.DataFrame,
                fit: Path, files: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    arch = read(fit)
    widen = data / WIDE
    pkg = data / RELEASE / "casmi-c3-local.json"
    manifest = read(pkg)
    installed = signed(pkg.parent / manifest["widened"]["placement"]["manifest"],
                       manifest["files"][manifest["widened"]["placement"]["manifest"]])
    final = signed(fit.parent / "models/omni_only/final-risk2.json",
                   arch["outputs"]["models/omni_only/final-risk2.json"])
    if receipt.file_digest(installed) != receipt.file_digest(final):
        raise ValueError("the active R5 bundle uses another calibration")
    meta = signed(widen / "pool/pool.json", arch["inputs"]["pool"])
    scans = signed(meta.with_name("queries.parquet"), arch["inputs"]["pool_queries"])
    candidates = signed(meta.with_name("pool.parquet"), arch["inputs"]["pool_rows"])
    veto = signed(widen / "writer-s1-decoys.parquet", arch["inputs"]["writer_s1_decoys"])
    paths, _ = sources(data)
    requests, _ = routes(paths, pl.read_parquet(scans).filter(panel="w1"), guarded)
    excluded = pl.read_parquet(veto, columns=["qid"]).sort("qid")
    if len(excluded) != 15 or len(requests) != 822:
        raise ValueError("qualified K16 calibration changed its route or selection-veto populations")
    requests = (requests.join(excluded, on="qid", how="anti")
                .join(all_bags.select("qid", "p_v7", "admit"), on="qid", validate="1:1")
                .join(geometry.select("qid", *(f"gap_{s}" for s in SLOTS)), on="qid", validate="1:1").sort("qid"))
    if not requests["p_v7"].is_finite().fill_null(False).all():
        # Nonreadable v7 bags cannot reach its route. The old fold model sees the
        # same rows in its own replay and the alternative assigns no new issues.
        requests = requests.with_columns(pl.when(pl.col("p_v7").is_finite()).then(pl.col("p_v7"))
                                         .otherwise(pl.col("p_absent")).alias("p_v7"))
    if len(requests) != 807:
        raise ValueError("active calibration no longer binds 807 suffix queries")
    rows, paths = read_scores(widen, pl.read_parquet(candidates).filter(panel="w1"), meta)
    for name, path in paths.items():
        signed(path, arch["inputs"][name])
    files.update(suffix_manifest=meta, suffix_queries=scans, suffix_rows=candidates,
                 selection_veto=veto, final_active_model=final, active_package=pkg, installed_model=installed, **paths)
    return requests, rows, excluded


def action_rr(actions: pl.DataFrame, truth: np.ndarray, base: np.ndarray, rank: np.ndarray,
              damage: np.ndarray) -> np.ndarray:
    ix = np.asarray([ACT[tuple(s)] for s in actions["slots"]], dtype=np.int32)
    positions_ = rank[np.arange(len(base)), ix]
    hit = np.zeros(positions_.shape, dtype=bool)
    for i, keys in enumerate(actions["keys"].to_list()):
        for j, key in enumerate(keys):
            hit[i, j] = key == truth[i]
    reward = np.divide(hit, positions_, out=np.zeros_like(positions_, dtype=float),
                       where=(positions_ > 0) & (positions_ <= MAX_RANK)).sum(axis=1)
    return base - damage[np.arange(len(base)), ix] + reward


def build_plan(strict: pl.DataFrame, prefix: pl.DataFrame, suffix: pl.DataFrame, veto: pl.DataFrame,
               budget: int, router: str) -> pl.DataFrame:
    order = "v2_rank" if router == "v2" else "v7_rank"
    count = SYSTEM * budget // 100
    route = strict.select("qid", "admit", pl.col(order).alias("route_rank"))
    route = route.with_columns(
        tier=pl.when(pl.col("route_rank") <= PREFIX_COUNT).then(pl.lit("prefix80"))
        .when(pl.col("route_rank") <= count).then(pl.lit("suffix512")).otherwise(pl.lit("skip")),
    )
    candidates = pl.concat([prefix.with_columns(tier=pl.lit("prefix80")),
                            suffix.with_columns(tier=pl.lit("suffix512"))]).with_columns(available=pl.lit(True))
    route = (route.join(candidates, on=["qid", "tier"], how="left", validate="1:1")
             .join(veto.with_columns(selection_veto=pl.lit(True)), on="qid", how="left", validate="1:1")
             .with_columns(pl.col("available", "selection_veto").fill_null(False)))
    permit = pl.col("admit") & ~pl.col("selection_veto")
    return route.with_columns(
        router=pl.lit(router), budget=pl.lit(budget, dtype=pl.Int32),
        keys=pl.when(permit).then(pl.col("keys")).fill_null(pl.lit([], dtype=pl.List(pl.String))),
        slots=pl.when(permit).then(pl.col("slots")).fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
    ).sort("qid")


def by_scope(strict: pl.DataFrame, value: pl.DataFrame, base: np.ndarray, after: np.ndarray,
             adverse: np.ndarray, right_rr: np.ndarray, prior: pl.DataFrame) -> dict:
    route = value["tier"].to_numpy() != "skip"
    prefix = value["tier"].to_numpy() == "prefix80"
    old = prior["tier"].to_numpy()
    support = value["available"].to_numpy()
    admit = value["admit"].to_numpy() & ~value["selection_veto"].to_numpy()
    unknown = route & admit & ~support
    pa = ~strict["has_parent"].to_numpy()
    known_reach = strict["blind_rank"].is_between(1, 512).fill_null(False).to_numpy()
    issued = value["keys"].list.len().to_numpy() > 0
    report = {}
    for name, mask in (("strict", np.ones(len(strict), bool)),
                       ("disjoint", ~strict["any_candidate_identity_donor"].to_numpy())):
        req = mask & route
        report[name] = {
            "selected": int(req.sum()), "prefix": int((req & prefix).sum()),
            "shared_route": int((req & (old != "skip")).sum()),
            "shared_tier": int((req & (old == value["tier"].to_numpy())).sum()),
            "cross_tier": int((req & (old != "skip") & (old != value["tier"].to_numpy())).sum()),
            "matching_tape": int((req & support).sum()),
            "unseen_admitted": int((mask & unknown).sum()),
            "unseen_absent_admitted": int((mask & unknown & pa).sum()),
            "selected_parent_absent": int((req & pa).sum()),
            "selected_parent_absent_blind_512": int((req & pa & known_reach).sum()),
            "admitted_parent_absent_blind_512": int((req & pa & known_reach & admit).sum()),
            "issued_queries": int((mask & issued).sum()),
            "top25_evictions": int((mask & (base > 0) & (after == 0)).sum()),
            "c1_c2_evictions": int((mask & (base > 0) & (after == 0) & np.isin(strict["cls"], ["C1", "C2"])).sum()),
            "mrr": float(after[mask].mean()),
            "delta_vs_base": paired((after - base)[mask], strict["family"].to_numpy()[mask]),
            "delta_vs_v2": paired((after - right_rr)[mask], strict["family"].to_numpy()[mask]),
            "mrr_bounds": [float(np.where(unknown, adverse, after)[mask].mean()),
                           float(np.where(unknown & pa, 1., after)[mask].mean())],
        }
    return report


def run(data: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    fit = data / ACTIVE / "report.json"
    active = read(fit)
    files = {"active_calibration": fit}
    with usage.Scope() as scope:
        bags, shelf, parent_files = parent_scope(data)
        permit, guard_files = route_guard(data, bags)
        files["parent_sources"], files["guard_sources"] = parent_files, guard_files
        v7 = v7_probabilities(data, bags, files)
        bags = bags.join(permit, on="qid", validate="1:1").join(v7, on="qid", validate="1:1").sort("qid")
        qids = bags["qid"].to_numpy()
        bags = bags.with_columns(v2_rank=pl.Series(router_ranks(bags["p_absent"].to_numpy(), qids)),
                                  v7_rank=pl.Series(router_ranks(bags["p_v7"].to_numpy(), qids)))
        strict = bags.filter("guarded")
        shelf = shelf.join(strict.select("qid"), on="qid", how="semi")
        geometry = exact_geometry(shelf, strict).sort("qid")
        direct = expected_rr(strict.drop("legacy_2q"), shelf, ("legacy_2q",)).sort("qid")
        base = strict["legacy_2q"].to_numpy()
        if not np.array_equal(direct["legacy_2q"].to_numpy(), base):
            raise ValueError("the intact full W1 parent score changed")
        rank, damage = placements(geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
                                   geometry["truth_level"].fill_null(0).to_numpy(), geometry["truth_width"].to_numpy(), base)
        truth = strict["truth_key"].to_numpy()

        prefix, prefix_ref = prefix_actions(data, active, files)
        if not prefix.select("qid").equals(strict.filter(pl.col("v2_rank") <= PREFIX_COUNT).select("qid")):
            raise ValueError("physical Omni prefix does not match V2's strict gate")
        requests, rows, veto = load_suffix(data, bags, strict, geometry, fit, files)
        if not np.array_equal(requests["route_rank"].to_numpy(),
                bags.join(requests.select("qid"), on="qid", how="semi")["v2_rank"].to_numpy()):
            raise ValueError("calibrated suffix has a different V2 route rank")

        suffix = {}
        candidate, pricing = [], []
        for mode in ("v2", "v7"):
            suffix[mode], probs, cost = chosen_actions(requests, rows, fit, active, files, mode)
            candidate.append(probs.with_columns(router=pl.lit(mode)))
            pricing.append(cost.with_columns(router=pl.lit(mode)))
        original = signed(fit.with_name(f"{POLICY}-actions.parquet"), active["outputs"][f"{POLICY}-actions.parquet"])
        files["active_original_actions"] = original
        if not suffix["v2"].equals(pl.read_parquet(original).sort("qid")):
            raise ValueError("held v2 risk-2 fold predictions did not reproduce archived actions")

        reach = pinned(data / TAPE / "blind_top1_reach.parquet", TAPE_SHA["blind_top1_reach.parquet"])
        files["blind_writer_reach"] = reach
        seen = pl.read_parquet(reach, columns=["qid", "rank_cond"]).cast({"qid": strict.schema["qid"]})
        strict = strict.join(seen.rename({"rank_cond": "blind_rank"}), on="qid", how="left", validate="1:1",
                             maintain_order="left")
        if int(strict.filter(~pl.col("has_parent") & pl.col("blind_rank").is_between(1, 512)).height) != 399:
            raise ValueError("the archived blind-writer reach comparator changed")
        reports, plans, scores = {}, [], []
        for budget in BUDGETS:
            baseline_plan, reference = None, None
            arms = {}
            for mode in ("v2", "v7", "v7_rank_only"):
                current = build_plan(strict, prefix, suffix["v7" if mode == "v7" else "v2"], veto, budget, mode)
                if not current["qid"].equals(strict["qid"]):
                    raise ValueError("an action plan lost strict query identity")
                after = action_rr(current, truth, base, rank, damage)
                if mode == "v2":
                    baseline_plan, reference = current, after
                adverse = base - damage[:, ACT[(1, 1, 1)]]
                arms[mode] = by_scope(strict, current, base, after, adverse, reference, baseline_plan)
                plans.append(current)
                scores.append(current.select("router", "budget", "qid").with_columns(rr=pl.Series(after)))
                if (budget, mode) == (20, "v2"):
                    expected = pl.read_parquet(prefix_ref, columns=["qid", PREFIX_RR]).sort("qid")
                    if not expected["qid"].equals(strict["qid"]) or not np.allclose(
                            expected[PREFIX_RR].to_numpy(), after, atol=1e-14, rtol=0.):
                        raise ValueError("the full old Omni prefix did not reproduce")
            reports[str(budget)] = arms
        old = reports["50"]["v2"]
        if abs(old["strict"]["mrr"] - .709353) > .0000007 or abs(old["disjoint"]["mrr"] - .683187) > .0000007:
            raise ValueError("active v6 historical comparator did not reproduce")

        pl.concat(plans).write_parquet(out / "actions.parquet")
        pl.concat(scores).write_parquet(out / "scores.parquet")
        pl.concat(candidate).write_parquet(out / "suffix-probabilities.parquet")
        pl.concat(pricing).write_parquet(out / "suffix-costs.parquet")
        bags.select("qid", "guarded", "admit", "p_absent", "p_v7", "v2_rank", "v7_rank").write_parquet(out / "router.parquet")
        proof = receipt.receipt(files, {
            "budgets": BUDGETS, "routed_requests": SYSTEM, "counts": [SYSTEM * b // 100 for b in BUDGETS],
            "replay": "counted 80/512 tier matched, historical Omni prefix decisions frozen",
            "p_absent": {"v2": "Stage 3 V2 no-RAG", "v7": "IsoFormer E2E v7 with RAG",
                         "v7_rank_only": "v7 routes; Stage 3 V2 probability in held suffix calibration"},
            "summaries": reports,
        })
        proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}
    receipt.write(out / "report.json", proof | {"usage": scope.report()})
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
