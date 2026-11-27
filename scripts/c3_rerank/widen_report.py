"""Cross-fit issuance on a score-routed W1 suffix while retaining the frozen prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from casmi.metric import MAX_RANK
from scripts.c3_rerank import w1
from scripts.c3_rerank.report import check
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_w1_oof_placement import (
    ACTIONS,
    CAP,
    SLOTS,
    WIDTHS,
    choose,
    exact_geometry,
    expected_cost,
    placements,
    posterior,
    standardize,
)
from scripts.editsearch.c3_w1_writer_issue import baseline, sources
from scripts.iso_unified.evaluate import expected_rr, paired

PANEL_SIZE = 2750
BUDGETS = (20, 35, 50)
WIDTH = 16
RISK_DIAGNOSTICS = (2., 4.)
READERS = ("omni", "e2e")
PREFIX = Path("tmp/c3_rerank_20261126/physical-k16/report")
PREFIX_ARMS = ("writer_guarded", "e2e_rrf_at16_guarded")
DOMAIN_SUPPORT = ("timstof", "qtof")
ID = w1.ID


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def routes(paths: dict[str, Path], query: pl.DataFrame, bags: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    """Check score-only membership before joining evaluation metadata."""
    source = pl.read_parquet(paths["gate_rows"], columns=["qid", "p_absent"])
    if source.height != PANEL_SIZE or source["qid"].is_duplicated().any():
        raise ValueError("incorrect size or repeated query in signed W1 ABSENT roster")
    ends = [PANEL_SIZE * pct // 100 for pct in BUDGETS]
    gate = (
        source.filter(pl.col("p_absent").is_finite())
        .sort("p_absent", "qid", descending=[True, False]).head(ends[-1])
        .with_row_index("route_rank", offset=1)
        .filter(pl.col("route_rank") > ends[0])
    )
    strict = gate.join(bags.select("qid"), on="qid", how="semi", maintain_order="left")
    required = ["qid", "route_rank", "spectra"]
    if missing := set(required).difference(query.columns):
        raise ValueError(f"widened route ledger lacks {sorted(missing)}")
    if set(query.columns).intersection({"truth", "truth_key", "truth_formula", "is_true", "cohort"}):
        raise ValueError("score-routed input contains evaluation labels")
    query = query.cast(gate.select("qid", "route_rank").schema).sort("route_rank")
    actual = query.select("qid", "route_rank")
    if actual.equals(gate.select(actual.columns)):
        scope = "full-825"
    elif actual.equals(strict.select(actual.columns)):
        scope = "exposure-qualified-strict-projection"
    else:
        raise ValueError("widening must cover the exact signed score-ranked suffix, including present queries")
    physical = pl.read_parquet(paths["physical"])
    bound = query.select(*required).join(physical.rename({"spectra": "all_spectra"}), on="qid", validate="1:1")
    if bound.height != query.height or any(
        not kept or kept != scans[:9]
        for kept, scans in bound.select("spectra", "all_spectra").iter_rows()
    ):
        raise ValueError("suffix changed W1 physical measurements or the frozen first-nine scan policy")
    if "p_absent" in query.columns:
        observed = query.select(pl.col("p_absent").cast(pl.Float64))["p_absent"]
        canonical = gate.join(actual.select("qid"), on="qid", how="semi", maintain_order="left")["p_absent"]
        if not observed.equals(canonical):
            raise ValueError("suffix changes the gate probability")
    aligned = query.select(*required).join(gate, on=["qid", "route_rank"], validate="1:1")
    strict_queries = aligned.join(
        bags.select("qid", "truth_key", "family", "fold_family", "legacy_2q"),
        on="qid", validate="1:1",
    ).sort("qid")
    if strict_queries.height != strict.height:
        raise ValueError("strict suffix is incomplete")
    return strict_queries, scope


def acquisition_guard(query: pl.DataFrame, receipt_path: Path) -> tuple[np.ndarray, dict[str, Path]]:
    spec = read(receipt_path)["stores"]["query_store"]
    store = Path(spec["path"])
    meta = check(store / "meta.parquet", spec["files"]["meta.parquet"])
    ce_path = check(store / "ce.npy", spec["files"]["ce.npy"])
    ce = np.load(ce_path, mmap_mode="r", allow_pickle=False)
    scans = query.select("qid", pl.col("spectra").alias("scan")).explode("scan", empty_as_null=False)
    idx = scans["scan"].to_numpy()
    if not len(idx) or (idx < 0).any() or (idx >= len(ce)).any():
        raise ValueError("suffix physical scan does not exist in the signed guard store")
    domains = pl.scan_parquet(meta).with_row_index("scan").select("scan", "domain")
    known = (scans.with_columns(pl.col("scan").cast(pl.UInt32),
                               pl.Series("measured", np.isfinite(ce[idx]).any(axis=1))).lazy()
             .join(domains, on="scan", validate="m:1").collect())
    if known.height != scans.height:
        raise ValueError("suffix scans lack acquisition metadata")
    admit = known.group_by("qid").agg(admit=pl.col("measured").any() |
                                      pl.col("domain").is_in(DOMAIN_SUPPORT).fill_null(False).all())
    permit = query.select("qid").join(admit, on="qid", how="left", validate="1:1", maintain_order="left")
    return permit["admit"].fill_null(False).to_numpy(), {"guard_ce": ce_path, "guard_metadata": meta}


def guard_h1(data: Path, archive_root: Path, archive: dict) -> tuple[dict, dict[str, Path]]:
    path = check(archive_root / "oof_h1/guard.json", archive["inputs"]["guard_receipt"])
    original = read(path)
    inputs = {"original_guard": path}
    result = {}
    physical = data / "tmp/iso_rag_20261125/wide-donors/h1-k128-input/input.json"
    for panel in ("h1-full", "h1-k128"):
        source = check(data / f"tmp/iso_unified_20261124/eval/{panel}/bags.parquet",
                       original["inputs"][f"{panel}_bags"])
        route = check(path.with_name(f"{panel}-routes.parquet"), original["outputs"][f"{panel}-routes.parquet"])
        check(physical, original["inputs"][f"{panel}_physical_receipt"])
        q = (pl.read_parquet(source, columns=["variant", "qid", "spectra"]).filter(variant="primary")
             .select("qid", pl.col("spectra").list.head(9)).sort("qid"))
        witness = pl.read_parquet(route, columns=["qid", "admit"]).sort("qid")
        allowed, provenance = acquisition_guard(q, physical)
        if q.height != 154 or not q["qid"].equals(witness["qid"]) or allowed.any() or witness["admit"].any():
            raise ValueError(f"{panel} violates the signed H1 acquisition no-op")
        result[panel] = {"bags": q.height, "admitted": int(allowed.sum())}
        inputs |= {f"{panel}_bags": source, f"{panel}_original_guard": route,
                   **{f"{panel}_{k}": v for k, v in provenance.items()}}
    return result, inputs | {"h1_physical": physical}


def read_scores(root: Path, rows: pl.DataFrame, pool_meta: Path) -> tuple[pl.DataFrame, dict[str, Path]]:
    folder = root / "scores"
    stamp = folder / "scores.json"
    meta = read(stamp)
    if (meta["config"]["format"] != "c3-w1-widen-scores-v1" or meta["config"]["width"] != WIDTH
            or meta["config"]["e2e_library"] != "none" or meta["config"]["omni_precision"] != "fp16"
            or meta["inputs"]["pool"] != receipt.file_digest(pool_meta)
            or meta["inputs"]["candidates"] != read(pool_meta)["outputs"]["pool.parquet"]):
        raise ValueError("suffix scores were made on a different physical K16 pool")
    audit_path = check(root / "exposure.json", meta["inputs"]["admission"])
    audit = read(audit_path)
    if (audit["config"]["format"] != "c3-w1-widen-exposure-v1" or audit["config"]["width"] != WIDTH
            or any(audit["config"]["overlap"].values())
            or any(audit["inputs"][k] != meta["inputs"][k] for k in ("pool", "candidates"))
            or any(audit["config"]["qualified"][r] != ["w1"] or meta["inputs"][r] != audit["inputs"][r]
                   for r in READERS)):
        raise ValueError("widened readers are not the fixed exposure-qualified W1 endpoints")
    inputs = {"suffix_score_receipt": stamp, "suffix_admission": audit_path}
    for reader in READERS:
        name = f"{reader}.parquet"
        path = check(folder / name, meta["outputs"][name])
        data = pl.read_parquet(path).select(*ID, pl.col(reader).cast(pl.Float64)).cast(rows.select(ID).schema)
        if not data.select(ID).sort(ID).equals(rows.select(ID).sort(ID)):
            raise ValueError(f"{reader} suffix differs from the frozen physical drawings")
        rows = rows.join(data, on=ID, how="left", validate="1:1").with_columns(
            pl.when(pl.col(reader).is_finite()).then(pl.col(reader)).alias(reader),
        )
        inputs[f"suffix_{reader}"] = path
    return rows, inputs


def feature_arrays(rows: pl.DataFrame, req: pl.DataFrame, *, spectral: bool) -> tuple[np.ndarray, np.ndarray]:
    score_cols = ("writer", *READERS) if spectral else ("writer",)
    qid = "qid"
    draw_total = pl.col("draw_count").sum().over(qid)
    rows = rows.with_columns((pl.col("draw_count") / draw_total).alias("draw_share"))
    q_summary = [pl.len().alias("num_candidates"),
                 (-pl.col("draw_share") * pl.col("draw_share").log()).sum().alias("draw_entropy"),
                 pl.col("draw_share").max().alias("draw_peak")]
    cand_features = ["p_absent", pl.col("draw_count").log1p(), "draw_share"]
    for name in score_cols:
        score = pl.col(name)
        center = score.mean().over(qid)
        scale = score.std(ddof=0).over(qid).clip(lower_bound=1e-8)
        count = score.count().over(qid)
        rank = score.rank(method="average", descending=True).over(qid)
        cand_features.extend([((score - center) / scale).alias(f"{name}_z"),
                              ((count - rank) / (count - 1).clip(lower_bound=1)).alias(f"{name}_rank")])
        top = score.sort(descending=True, nulls_last=True)
        q_summary.extend([top.first().alias(f"{name}_top"),
                          (top.first() - top.get(1, null_on_oob=True)).alias(f"{name}_gap")])
    agg = req.select("qid", "p_absent").join(rows.group_by(qid).agg(*q_summary),
                                            on=qid, how="left", validate="1:1", maintain_order="left")
    return rows.select(*cand_features).to_numpy(), agg.drop(qid).to_numpy()


def calibration(x, owner, truth, train, weights, probabilities) -> np.ndarray:
    """Proper categorical scores with a zero-logit none-of-the-nominees state."""
    held = ~train[owner]
    q = owner[held]
    z = np.column_stack((np.ones(len(x)), standardize(x, train[owner])))[held]
    logits = z @ np.asarray(weights)
    shift = np.zeros(len(train))
    np.maximum.at(shift, q, logits)
    denom = np.exp(-shift) + np.bincount(q, weights=np.exp(logits - shift[q]), minlength=len(train))
    log_z = shift + np.log(denom)
    p_none = np.exp(-log_z)
    matched = truth[held]
    present = np.bincount(q[matched], minlength=len(train)).astype(bool)
    log_target = np.bincount(q[matched], weights=logits[matched], minlength=len(train)) - log_z
    p = probabilities[held]
    if not np.allclose(p_none + np.bincount(q, weights=p, minlength=len(train)), 1., rtol=0., atol=1e-12):
        raise ValueError("candidate posterior and stable null do not normalize")
    squared_mass = p_none ** 2 + np.bincount(q, weights=p ** 2, minlength=len(train))
    brier = squared_mass + 1. - 2. * np.exp(log_target)
    return np.column_stack((p_none, -log_target, brier, (p_none - ~present) ** 2, ~present))


def crossfit(rows: pl.DataFrame, req: pl.DataFrame, damage: np.ndarray, *, spectral: bool):
    owner = np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy())
    folds = req["fold_family"].to_numpy()
    target = req["truth_key"].to_numpy()
    truth = rows["key"].to_numpy() == target[owner]
    cx, qx = feature_arrays(rows, req, spectral=spectral)
    probs = np.empty(len(rows))
    costs = np.empty_like(damage)
    actual = np.empty((req.height, 5))
    detail = []
    for fold in np.unique(folds):
        train = folds != fold
        p, status = posterior(cx, owner, truth, train)
        probs[~train[owner]] = p[~train[owner]]
        costs[~train] = expected_cost(qx, damage, train)
        actual[~train] = calibration(cx, owner, truth, train, status["weights"], p)[~train]
        detail.append(status | {"fold": int(fold), "train": int(train.sum()), "held": int((~train).sum())})
    if not all(np.isfinite(x).all() for x in (probs, costs, actual)):
        raise ValueError("suffix calibration has unassigned or nonfinite predictions")
    counts = np.bincount(owner, minlength=req.height)
    starts = np.r_[0, np.cumsum(counts)]
    top = np.full((req.height, CAP), None, dtype=object)
    top_p = np.zeros((req.height, CAP))
    keys = rows["key"].to_numpy()
    for i, (a, b) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        pick = a + np.argsort(-probs[a:b], kind="stable")[:CAP]
        top[i, :len(pick)] = keys[pick]
        top_p[i, :len(pick)] = probs[pick]
    held = req.select("qid", "route_rank", "fold_family").with_columns(*(
        pl.Series(name, actual[:, i])
        for i, name in enumerate(("p_none", "nll", "brier", "none_brier", "target_none"))
    ))
    return top, top_p, costs, counts, probs, held, detail


def scope_table(bags: pl.DataFrame, after: np.ndarray, ref: np.ndarray, true_issue: np.ndarray) -> dict:
    scopes = {
        "strict": np.ones(bags.height, dtype=bool),
        "disjoint": ~bags["any_candidate_identity_donor"].to_numpy(),
        **{c: (bags["cls"] == c).to_numpy() for c in ("C1", "C2", "C3")},
    }
    base = bags["legacy_2q"].to_numpy()
    result = {}
    for name, keep in scopes.items():
        delta = (after - ref)[keep]
        result[name] = {
            "n": int(keep.sum()), "mrr": float(after[keep].mean()),
            "vs_prefix": paired(delta, bags["family"].to_numpy()[keep]),
            "vs_parent": float((after - base)[keep].mean()),
            "gains": int((delta > 1e-12).sum()), "losses": int((delta < -1e-12).sum()),
            "suffix_true_issues": int(true_issue[keep].sum()),
            "suffix_evictions": int(((ref[keep] > 0) & (after[keep] == 0)).sum()),
            "total_evictions": int(((base[keep] > 0) & (after[keep] == 0)).sum()),
        }
    return result


def exact_draw_reach(raw: pl.DataFrame, query: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    """Read all-draw target reach only after the blinded K16 nomination is sealed."""
    targets = (bags.select("qid", "truth_smiles", "truth_formula", "truth_key")
               .join(query.select("qid", "formula"), on="qid", validate="1:1")
               .filter(pl.col("truth_formula") == pl.col("formula")))
    eligible = raw.join(targets.select("qid"), on="qid", how="semi", maintain_order="left")
    found = keys_sharing(eligible["smiles"], targets["truth_smiles"], grant(),
                         groups=eligible["qid"], target_groups=targets["qid"])
    return (eligible.select("qid").with_columns(key=pl.Series(found.astype(str)))
            .join(targets.select("qid", pl.col("truth_key").alias("key")), on=["qid", "key"], how="semi")
            .unique().with_columns(writer_rank=pl.lit(WIDTH + 1, dtype=pl.UInt32)))


def oracle_reach(novel: pl.DataFrame, req: pl.DataFrame, parent_has_truth: np.ndarray,
                 admit: np.ndarray) -> dict:
    """Count exact keys before and after nomination, exclusively as a held diagnostic."""
    true_rank = (req.select("qid", "truth_key").join(
        novel, left_on=["qid", "truth_key"], right_on=["qid", "key"],
        how="left", validate="1:1", maintain_order="left",
    )["writer_rank"].fill_null(0).to_numpy())
    base = req["legacy_2q"].to_numpy()
    has16 = (true_rank > 0) & (true_rank <= WIDTH)
    has_any = true_rank > 0
    result = {}
    for pct in BUDGETS[1:]:
        active = req["route_rank"].to_numpy() <= PANEL_SIZE * pct // 100
        slices = {"routed": active, "guarded": active & admit,
                  "parent_absent": active & ~parent_has_truth,
                  "guarded_parent_absent": active & admit & ~parent_has_truth}
        result[str(pct)] = {}
        for name, mask in slices.items():
            result[str(pct)][name] = {
                "requests": int(mask.sum()), "k16_exact_reach": int((mask & has16).sum()),
                "full_novel_exact_reach": int((mask & has_any).sum()),
                "k16_rank1_oracle_rr_sum_gain": float((1. - base[mask & has16]).sum()),
                "full_novel_rank1_oracle_rr_sum_gain": float((1. - base[mask & has_any]).sum()),
            }
    return result


def calibration_summary(held: pl.DataFrame, admit: np.ndarray) -> dict:
    fields = ["p_none", "nll", "brier", "none_brier", "target_none"]
    route = held["route_rank"].to_numpy()
    return {
        str(pct): {
            name: frame.select(pl.len().alias("queries"), *(pl.col(k).mean() for k in fields)).row(0, named=True)
            for name, use in (("routed", route <= PANEL_SIZE * pct // 100),
                              ("guarded", (route <= PANEL_SIZE * pct // 100) & admit))
            if (frame := held.filter(pl.Series(use))).height
        }
        for pct in BUDGETS[1:]
    }


def writer_exposure(root: Path, req: pl.DataFrame, bags: pl.DataFrame, label_path: Path,
                    deck: dict) -> tuple[pl.DataFrame, dict, dict[str, Path]]:
    receipt_path = root / "writer-s1-decoys.json"
    note = read(receipt_path)
    cfg = note["config"]
    if cfg["format"] != "w1-widened-writer-s1-decoys-v1" or cfg["all_negative"] is not True:
        raise ValueError("unqualified writer selection-negative audit")
    lineage_path = check(root / "writer-lineage.json", note["inputs"]["lineage"])
    lineage = read(lineage_path)
    plan = check(root / "plan/requests.json", deck["inputs"]["plan"])
    check(plan, lineage["inputs"]["request_plan"])
    requests_path = check(plan.with_name("requests.parquet"), note["inputs"]["requests"])
    check(label_path, note["inputs"]["w1_strict_labels"])
    for name in ("requests", "w1_strict_labels", "s1_selection"):
        if note["inputs"][name] != lineage["inputs"][name]:
            raise ValueError(f"writer selection evidence changed: {name}")
    tally = lineage["config"]
    if (tally["queries"] != req.height or tally["raw_scans_ROLE_TRAIN"]
            or any(tally["S1_truth_key_selection"].values())
            or any(tally["truth_keys_measured_train_eligible"].values())
            or tally["truth_raw_key_eligible_prior"]["C3"]
            or tally["truth_raw_key_completed_synth_target_inventory"]["C3"]
            or any(tally["library_eval_context"][k] for k in ("same_raw_key", "same_metric_key", "forbidden", "non_clean"))):
        raise ValueError("writer lineage fails the registered measured/C3 exclusions")
    veto_path = check(root / "writer-s1-decoys.parquet", note["outputs"]["writer-s1-decoys.parquet"])
    veto = pl.read_parquet(veto_path)
    identities = ["qid", "truth_key", "route_rank", "cls"]
    allowed = req.select("qid", "truth_key", "route_rank").join(
        bags.select("qid", "cls"), on="qid", validate="1:1",
    )
    if (veto.height != cfg["queries"] or veto["qid"].is_duplicated().any()
            or not (veto["s1_true_rows"] == 0).all() or not (veto["s1_rows"] > 0).all()
            or veto.select(identities).cast(allowed.schema).join(allowed, on=identities, how="anti").height
            or dict(veto.group_by("cls").len().iter_rows()) != tally["S1_rank_distraction_raw_key"]):
        raise ValueError("signed writer S1 validation-decoy qids differ from the measured audit")
    return veto, tally, {
        "writer_lineage": lineage_path, "writer_s1_decoys": veto_path,
        "writer_s1_decoy_receipt": receipt_path, "writer_request_plan": plan, "writer_requests": requests_path,
    }


def fit_scope(rows: pl.DataFrame, req: pl.DataFrame, bags: pl.DataFrame, prefix_rows: pl.DataFrame,
              ranks: np.ndarray, damage: np.ndarray, admit: np.ndarray, out: Path, *, stem: str = "",
              fallback: tuple[pl.DataFrame, pl.DataFrame, np.ndarray] | None = None) -> dict:
    """Keep policy fitting identical across audit populations."""
    parent = bags["legacy_2q"].to_numpy()
    indices = np.searchsorted(bags["qid"].to_numpy(), req["qid"].to_numpy())
    ordinal = np.arange(req.height)
    route_rank = req["route_rank"].to_numpy()
    target = req["truth_key"].to_numpy()
    comparison = bags.select("qid", "bag_id", "family", "fold_family", "cls", "pool", "legacy_2q")
    comparison = comparison.hstack(prefix_rows.select(PREFIX_ARMS))
    full_comparison = None
    if fallback is not None:
        all_bags, all_prefix, keep = fallback
        if not all_bags.filter(pl.Series(keep))["qid"].equals(bags["qid"]):
            raise ValueError("fallback cohort no longer projects to the qualified rows")
        full_comparison = all_bags.select("qid", "bag_id", "family", "fold_family", "cls", "pool", "legacy_2q")
        full_comparison = full_comparison.hstack(all_prefix.select(PREFIX_ARMS))
    result = {}
    for arm in ("writer", "verifier"):
        top, top_p, cost, counts, probs, held, fold_receipts = crossfit(rows, req, damage, spectral=arm == "verifier")
        rows.select(*ID).with_columns(pl.Series("p_hit", probs)).write_parquet(out / f"{stem}{arm}-oof.parquet")
        held.write_parquet(out / f"{stem}{arm}-calibration.parquet")
        calibration_read = calibration_summary(held, admit)
        for risk in (1., *RISK_DIAGNOSTICS) if arm == "verifier" else (1.,):
            action = choose(top_p, ranks, cost, counts, CAP, risk)
            label = arm if risk == 1. else f"{arm}_risk{int(risk)}"
            result[label] = {"risk": risk, "folds": fold_receipts, "calibration": calibration_read, "policies": {}}
            for pct in BUDGETS[1:]:
                routed = route_rank <= PANEL_SIZE * pct // 100
                used = np.where(admit & routed, action, 0)
                width = WIDTHS[used]
                issued = [top[i, :n].tolist() for i, n in enumerate(width)]
                plan = req.select("qid", "route_rank", pl.col("fold_family").alias("fold")).with_columns(
                    pl.Series("admit", admit), pl.Series("keys", issued),
                    pl.Series("slots", [list(ACTIONS[a]) for a in used]),
                )
                plan.write_parquet(out / f"{stem}{label}-at{pct}-actions.parquet")
                rank = ranks[ordinal, used]
                hit = (top == target[:, None]) & (np.arange(CAP)[None, :] < width[:, None])
                reward = np.divide(hit, rank, out=np.zeros(rank.shape), where=(rank > 0) & (rank <= MAX_RANK)).sum(1)
                after_suffix = parent[indices] - damage[ordinal, used] + reward
                true_issue = np.zeros(bags.height, dtype=bool)
                true_issue[indices] = hit.any(1)
                stat = {"suffix_requested": int(routed.sum()), "suffix_admitted": int((admit & routed).sum()),
                        "suffix_acted": int((used > 0).sum()), "issued_keys": int(width.sum()), "prefixes": {}}
                for name in PREFIX_ARMS:
                    before = prefix_rows[name].to_numpy()
                    after = before.copy()
                    after[indices] = after_suffix
                    tab = scope_table(bags, after, before, true_issue)
                    stat["prefixes"][name] = tab
                    col = f"{label}_{pct}_{name}"
                    comparison = comparison.with_columns(pl.Series(col, after))
                    if full_comparison is not None:
                        full_before = all_prefix[name].to_numpy()
                        full_after = full_before.copy()
                        full_after[keep] = after
                        full_issues = np.zeros(all_bags.height, dtype=bool)
                        full_issues[keep] = true_issue
                        stat.setdefault("full_fallback_prefixes", {})[name] = scope_table(
                            all_bags, full_after, full_before, full_issues,
                        )
                        full_comparison = full_comparison.with_columns(pl.Series(col, full_after))
                result[label]["policies"][str(pct)] = stat
    comparison.write_parquet(out / f"{stem}query.parquet")
    if full_comparison is not None:
        full_comparison.write_parquet(out / f"{stem}full-fallback-query.parquet")
    return result


def _report(data: Path, root: Path, out: Path, *, active_v6: bool = False) -> None:
    archive_root, archive, _, _ = w1._archives(data)
    paths, old = sources(data)
    labels = check(data / w1.LABELS, archive["inputs"]["labels"])
    prior = check(archive_root / "issuance/full-read/blind-per-query.parquet", archive["inputs"]["prior_read"])
    bags = (pl.read_parquet(labels).filter("guarded")
            .join(pl.read_parquet(prior, columns=["qid", "legacy_2q", "requested"]),
                  on="qid", validate="1:1").sort("qid"))
    pool_meta = root / "pool/pool.json"
    deck = read(pool_meta)
    if deck["config"]["lane"] != "w1-widen-score-only" or deck["config"]["width"] != WIDTH:
        raise ValueError("widening requires fresh score-only K16 proposal nomination")
    query_path = check(root / "pool/queries.parquet", deck["outputs"]["queries.parquet"])
    query = pl.read_parquet(query_path)
    if "panel" in query.columns:
        query = query.filter(panel="w1")
    req, route_scope = routes(paths, query, bags)
    veto_rows, writer_audit, writer_exposure_paths = writer_exposure(root, req, bags, labels, deck)
    folds = req["fold_family"].n_unique()
    if (bags.height != 2736 or folds != 5
            or any(req.group_by(c).agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1
                   for c in ("truth_key", "family"))):
        raise ValueError("the suffix no longer uses the frozen strict family-held folds")
    prefix_root = data / PREFIX
    prefix_receipt = prefix_root / "report.json"
    prefix = check(prefix_root / "query.parquet", read(prefix_receipt)["outputs"]["query.parquet"])
    prefix_rows = pl.read_parquet(prefix).sort("qid")
    if (not prefix_rows.select("qid", "family", "legacy_2q", "requested")
            .equals(bags.select("qid", "family", "legacy_2q", "requested"))
            or prefix_rows.join(req.select("qid"), on="qid", how="semi")["requested"].any()
            or any(not prefix_rows.filter(~pl.col("requested"))[c].equals(
                prefix_rows.filter(~pl.col("requested"))["legacy_2q"], check_names=False) for c in PREFIX_ARMS)):
        raise ValueError("the frozen 20% policies and the score-routed suffix overlap or change the parent")
    writer_plan_name = "writer-multi-guarded.parquet"
    writer_plan_path = check(archive_root / "oof_final" / writer_plan_name, archive["outputs"][writer_plan_name])
    selected = pl.read_parquet(writer_plan_path, columns=["qid"]).sort("qid")
    if not selected.equals(bags.filter("requested").select("qid")):
        raise ValueError("the prefix no longer uses the archived guarded route list")
    pool_path = check(root / "pool/pool.parquet", deck["outputs"]["pool.parquet"])
    candidates = pl.read_parquet(pool_path).filter(panel="w1")
    novel_path = check(root / "pool/novel-ranks.parquet", deck["outputs"]["novel-ranks.parquet"])
    raw_path = check(root / "pool/raw-spellings.parquet", deck["outputs"]["raw-spellings.parquet"])
    novel = pl.read_parquet(novel_path).select("qid", "key", "writer_rank")
    if (novel.select("qid", "key").is_duplicated().any()
            or novel.select("qid", "writer_rank").is_duplicated().any()
            or novel.join(query.select("qid"), on="qid", how="anti").height
            or not novel.filter(pl.col("writer_rank") <= WIDTH).sort("qid", "writer_rank")
            .equals(candidates.select(novel.columns).sort("qid", "writer_rank"))):
        raise ValueError("signed full-novel roster does not reproduce the physical K16 prefix")
    features = ("formula", "writer_rank", "writer", "draw_count")
    if (not candidates.height or candidates.select(ID).is_duplicated().any() or candidates.select("qid", "key").is_duplicated().any()
            or candidates.join(query.select("qid"), on="qid", how="anti").height
            or candidates["key"].null_count() or not candidates["writer"].is_finite().fill_null(False).all()
            or not (candidates["draw_count"] > 0).fill_null(False).all()
            or not candidates["writer_rank"].is_between(1, WIDTH).all()
            or candidates.group_by("qid").len()["len"].max() > WIDTH
            or set(candidates.columns).intersection({"truth_key", "truth_formula", "is_true", "cohort"})):
        raise ValueError("invalid fixed writer suffix; require label-free distinct proposals at width <= 16")
    candidates = candidates.select(*ID, *features)
    candidates, score_paths = read_scores(root, candidates, pool_meta)
    candidates = candidates.join(req.select("qid", "p_absent"), on="qid", validate="m:1")
    expected_draws = candidates.height
    physical_guard = data / "tmp/iso_rag_20261125/wide-donors/w1-input/input.json"
    with usage.Scope() as scope:
        admit, guard_inputs = acquisition_guard(req, physical_guard)
        h1, h1_inputs = guard_h1(data, archive_root, archive)
        full = baseline(paths, bags)
        parent = bags["legacy_2q"].to_numpy()
        measured = expected_rr(bags.drop("legacy_2q"), full, ("legacy_2q",)).sort("qid")
        if (not np.array_equal(measured["legacy_2q"].to_numpy(), parent)
                or abs(parent.mean() - old["scopes"]["strict"]["mrr"]["legacy_2q"]) > 1e-14):
            raise ValueError("the signed incumbent scores do not reproduce the full W1 strict reference")
        shelf = full.join(req.select("qid"), on="qid", how="semi")
        presence = req.select("qid").join(shelf.group_by("qid").agg(pl.col("is_true").any()),
                                          on="qid", how="left", validate="1:1", maintain_order="left")
        parent_has_truth = presence["is_true"].fill_null(False).to_numpy()
        if novel.join(shelf.select("qid", "key"), on=["qid", "key"], how="semi").height:
            raise ValueError("the signed full-novel roster contains an incumbent exact key")
        if not active_v6:
            raw = pl.read_parquet(raw_path)
            if raw.select("qid", "smiles").is_duplicated().any() or raw.join(query.select("qid"), on="qid", how="anti").height:
                raise ValueError("the signed spelling tape has duplicate or out-of-route identities")
            all_hits = exact_draw_reach(raw, query, bags).join(shelf.select("qid", "key"), on=["qid", "key"], how="anti")
            augmented = pl.concat([novel, all_hits.join(novel, on=["qid", "key"], how="anti")])
            reaches = oracle_reach(augmented, req, parent_has_truth, admit)
        rows = candidates.join(shelf.select("qid", "key"), on=["qid", "key"], how="anti").sort("qid", "key")
        if not rows.height:
            raise ValueError("the proposed suffix has no novel exact keys")
        geometry = exact_geometry(shelf, req)
        del shelf, full
        ranks, damage = placements(
            geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
            geometry["truth_level"].fill_null(0).to_numpy(), geometry["truth_width"].to_numpy(),
            req["legacy_2q"].to_numpy(),
        )
        exclude = set(veto_rows["qid"])
        keep_req = (~req["qid"].is_in(exclude)).to_numpy()
        keep_bags = (~bags["qid"].is_in(exclude)).to_numpy()
        accepted = req.filter(pl.Series(keep_req))
        supported = rows.join(accepted.select("qid"), on="qid", how="semi", maintain_order="left")
        if active_v6:
            from scripts.c3_rerank.active_v6_calibration import qualify

            qualify(supported, accepted, bags, prefix_rows, geometry.filter(pl.Series(keep_req)),
                    ranks[keep_req], damage[keep_req], admit[keep_req], keep_bags, out, h1, scope, {
                        **{k: paths[k] for k in ("rows", "fit", "oof", "legacy", "physical", "gate", "gate_rows")},
                        "labels": labels, "prior": prior, "prefix_report": prefix_receipt, "prefix": prefix,
                        "writer_prefix_guarded_plan": writer_plan_path, "pool": pool_meta, "pool_rows": pool_path,
                        "pool_queries": query_path, "acquisition_guard": physical_guard,
                        **guard_inputs, **h1_inputs, **score_paths, **writer_exposure_paths,
                    })
            return
        result = fit_scope(rows, req, bags, prefix_rows, ranks, damage, admit, out)
        qualified = fit_scope(supported, accepted, bags.filter(pl.Series(keep_bags)),
                              prefix_rows.filter(pl.Series(keep_bags)), ranks[keep_req],
                              damage[keep_req], admit[keep_req], out, stem="qualified-",
                              fallback=(bags, prefix_rows, keep_bags))
        qualified_reaches = oracle_reach(augmented, accepted, parent_has_truth[keep_req], admit[keep_req])

    primary = result["verifier"]["policies"]["50"]["prefixes"]["e2e_rrf_at16_guarded"]
    proof = receipt.receipt({
        **{k: paths[k] for k in ("rows", "fit", "oof", "legacy", "physical", "gate", "gate_rows")},
        "labels": labels, "prior": prior, "prefix_report": prefix_receipt, "prefix": prefix,
        "writer_prefix_guarded_plan": writer_plan_path, "pool": pool_meta, "pool_rows": pool_path,
        "pool_queries": query_path, "novel_k16_ranks": novel_path, "raw_spellings": raw_path, "acquisition_guard": physical_guard,
        **guard_inputs, **h1_inputs, **score_paths, **writer_exposure_paths,
    }, {
        "route_scope": route_scope, "route_budgets_pct": BUDGETS, "score_only_routing": True,
        "family_oof_folds": folds, "domain_support": DOMAIN_SUPPORT, "no_prefix_refit": True,
        "only_unobserved_parent_keys": True, "risk_diagnostics": RISK_DIAGNOSTICS,
        "none_state": "truth is outside the retained K16 novel candidate set", "usage": scope.report(),
    })
    safe = all(primary[c]["total_evictions"] == 0 for c in ("C1", "C2"))
    qualified_primary = qualified["verifier"]["policies"]["50"]["prefixes"]["e2e_rrf_at16_guarded"]
    qualified_safe = all(qualified_primary[c]["total_evictions"] == 0 for c in ("C1", "C2"))
    proof["summary"] = {
        "suffix_requests": req.height, "suffix_guard_admitted": int(admit.sum()), "strict_bags": bags.height,
        "candidate_rows_before_incumbent_dedupe": expected_draws, "novel_candidate_rows": rows.height,
        "reader_finite_novel": {r: int(rows[r].is_not_null().sum()) for r in READERS},
        "prefix_mrr": {name: float(prefix_rows[name].mean()) for name in PREFIX_ARMS},
        "guard": {"h1": h1, "w1_suffix": {"requests": req.height, "admitted": int(admit.sum())}},
        "primary": primary, "zero_c1_c2_evictions": safe,
        "clears_700": primary["strict"]["mrr"] >= .700,
        "clears_715": primary["strict"]["mrr"] >= .715,
        "strict_diagnostic_advance_gate": (primary["strict"]["vs_prefix"]["delta"] > 0
                                           and primary["disjoint"]["vs_prefix"]["delta"] > 0 and safe),
        "advance_gate": (qualified_primary["strict"]["vs_prefix"]["delta"] > 0
                         and qualified_primary["disjoint"]["vs_prefix"]["delta"] > 0 and qualified_safe),
    }
    proof["oracle_reach"] = reaches
    proof["results"] = result
    proof["writer_selection_qualification"] = {
        "description": "Exclude every audited S1 validation-decoy truth qid before fitting and evaluation; policy features are identical.",
        "strict_bags": int(keep_bags.sum()), "suffix_requests": int(keep_req.sum()),
        "removed_by_class": writer_audit["S1_rank_distraction_raw_key"],
        "C1_C2_catalogue_prior_eligibility_full_suffix": writer_audit["truth_raw_key_eligible_prior"],
        "audited_role_scope": writer_audit["scope_note"],
        "zero_c1_c2_evictions": qualified_safe,
        "clears_700": qualified_primary["strict"]["mrr"] >= .700,
        "clears_715": qualified_primary["strict"]["mrr"] >= .715,
        "primary": qualified_primary, "oracle_reach": qualified_reaches,
        "full_prefix_fallback_primary":
            qualified["verifier"]["policies"]["50"]["full_fallback_prefixes"]["e2e_rrf_at16_guarded"],
        "results": qualified,
    }
    proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.iterdir()}
    receipt.write(out / "report.json", proof)
    print(json.dumps(proof["summary"], indent=2), flush=True)


def run(data: Path, root: Path, out: Path, *, active_v6: bool = False) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as staged:
        _report(data, root, staged, active_v6=active_v6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--active-v6", action="store_true")
    args = parser.parse_args()
    run(args.data, args.root, args.out, active_v6=args.active_v6)


if __name__ == "__main__":
    main()
