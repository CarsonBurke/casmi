"""Evaluate fixed forward-score placement on the already-issued W1 + 2c2 list."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope

GRID = (-0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, math.inf)
CLASSES = {"C1": 0.16, "C2": 0.45, "C3": 0.39}
CUTOFF = 25
ADDITIONAL_ARMS = ("F_only", "full_union", "all_saved_insert_0", "all_saved_full_union")
QUERY = "qid"
KEY = "metric_key"


def grid_name(multiplier):
    return "base" if math.isinf(multiplier) else f"insert_{multiplier:g}"


@dataclass(frozen=True)
class Anchor:
    slots: np.ndarray
    ascending: np.ndarray
    spread: float

    @classmethod
    def build(cls, items):
        ordered = sorted(items)
        values = np.asarray([score for _, score in ordered])
        lo, hi = np.quantile(values, (0.25, 0.75)) if len(values) > 1 else (0.0, 0.0)
        return cls(np.array([slot for slot, _ in ordered]), np.sort(values), float((hi - lo) / 1.349))


@dataclass(frozen=True)
class Proposal:
    key: str
    formula: str
    score: float
    draw_rank: int


def insertion(incumbents, anchors, proposals, multiplier=0.0):
    """Map an empirical within-formula score rank to the same globally ordered incumbent slot."""
    if math.isinf(multiplier):
        return incumbents
    arrivals = {}
    for p in proposals:
        a = anchors.get(p.formula)
        if a is None:
            continue
        score = p.score - multiplier * a.spread
        n = len(a.ascending)
        # Strictly greater evidence is needed to beat an incumbent. Equal-score incumbents go first.
        beaten = int(np.searchsorted(a.ascending, score, side="left"))
        at = int(a.slots[n - beaten]) if beaten else len(incumbents)
        priority = (at, -beaten / n, p.formula, -score, p.draw_rank, p.key)
        if p.key not in arrivals or priority < arrivals[p.key]:
            arrivals[p.key] = priority
    additions = sorted(arrivals.values())
    if not additions:
        return incumbents
    result, start = [], 0
    for at, _, _, _, _, key in additions:
        result.extend(incumbents[start:at])
        result.append(key)
        start = at
    result.extend(incumbents[start:])
    return result


def full_rerank(incumbents, scored, places):
    """Every finite score competes globally, with a stable incumbent-first tie order."""
    idx = {key: i for i, key in enumerate(incumbents)}
    best = sorted(
        scored, key=lambda key: (-scored[key], key not in idx, idx.get(key, places.get(key, math.inf)), key)
    )
    return best + [key for key in incumbents if key not in scored]


def fixtures():
    stock = ["off_formula", "anchorA", "missing_F", "anchorB"]
    anchors = {"X": Anchor.build([(1, 3.0), (3, 5.0)])}
    new = [
        Proposal("beforeA", "X", 7.0, 2),
        Proposal("beforeB", "X", 4.0, 1),
        Proposal("after_all", "X", 3.0, 8),
        Proposal("drop", "Z", 20.0, 2),
    ]
    got = insertion(stock, anchors, new)
    assert got == ["off_formula", "beforeA", "anchorA", "missing_F", "beforeB", "anchorB", "after_all"], got
    assert insertion(stock, anchors, new, math.inf) == stock
    assert insertion(stock, {}, new) == stock
    assert insertion(stock, anchors, [*new, Proposal("beforeB", "X", 3.0, 123)]) == got
    assert full_rerank(stock, {"anchorA": 3.0, "beforeB": 3.0, "anchorB": 4.0}, {"beforeB": 1}) == [
        "anchorB",
        "anchorA",
        "beforeB",
        "off_formula",
        "missing_F",
    ]
    assert full_rerank(stock, {}, {}) == stock
    # An equal-score write at the 25th anchor must leave that incumbent inside the scoring horizon.
    many = list(map(str, range(25)))
    assert (
        insertion(
            many, {"X": Anchor.build([(i, 25.0 - i) for i in range(25)])}, [Proposal("extra", "X", 1.0, 1)]
        )[:25]
        == many
    )


def references(data):
    area = data / "tmp/toys_20261119/astra"
    gate = pl.read_parquet(area / "challenge/gate_queries.parquet").select(QUERY, "fused", "insert")
    archive = pl.read_parquet(area / "challenge_insert_misses/policy_outcomes.parquet").select(
        QUERY,
        "pool",
        "cls",
        "formula",
        pl.col("w").alias("historical_weight"),
        "absent",
        "archive",
        "release",
    )
    focus = (
        pl.read_parquet(area / "challenge_insert_misses/absent_trace.parquet")
        .filter("focus")
        .select(QUERY, pl.col("raw").alias("old_raw_rank"), "verified_place", "reason")
    )
    ref = archive.join(gate, on=QUERY, validate="1:1").join(focus, on=QUERY, how="left", validate="1:1")
    direct_release = pl.read_parquet(
        data / "tmp/insert_20261119/release_rr.parquet", columns=[QUERY, "rr"]
    ).rename({"rr": "direct_raw_release"})
    ref = ref.join(direct_release, on=QUERY, validate="1:1")
    assert (
        ref.height == 2750
        and ref.filter(
            (pl.col("archive") != pl.col("insert")) | (pl.col("archive") != pl.col("direct_raw_release"))
        ).is_empty()
    )
    assert focus.height == 43 and focus["old_raw_rank"].min() > 25
    assert dict(ref.drop_nulls("old_raw_rank").group_by("pool").len().iter_rows()) == {"e180": 33, "pub": 10}
    assert math.isclose(ref["fused"].mean(), 0.6070188954631452, abs_tol=1e-12)
    assert math.isclose(ref["archive"].mean(), 0.6627186350695496, abs_tol=1e-12)
    assert (ref["archive"] > ref["fused"]).sum() == 334 and (ref["archive"] < ref["fused"]).sum() == 75
    assert ref["historical_weight"].count() == 1750 and math.isclose(ref["historical_weight"].sum(), 1.0)
    issued = (
        pl.read_parquet(area / "challenge_c2_witness/per_query.parquet")
        .filter(pl.col("system") == "fused 2")
        .select(QUERY, reference_baseline_rr="rr")
    )
    ref = ref.join(issued, on=QUERY, validate="1:1")
    assert ref.height == 2750
    c2 = ref.filter((pl.col("cls") == "C2") & (pl.col("historical_weight") > 0))
    mrr = (c2["reference_baseline_rr"] * c2["historical_weight"]).sum() / c2["historical_weight"].sum()
    assert abs(mrr - 0.714728) < 1e-6
    return ref


def clean(col):
    return pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64))


def candidate_view(rows, scores, queries, *, retain_drawings=False):
    ids = [QUERY, "drawing_id"]
    if scores.select(pl.struct(ids).is_duplicated().any()).item():
        raise ValueError("Duplicate query/drawing entries in f0 score ledger")
    if set(rows["source"].unique()) - {"listed", "written"}:
        raise ValueError("Unexpected candidate source")
    if (
        rows.filter((pl.col("source") == "written") & pl.col("admitted50")).group_by(QUERY).len()["len"].max()
        or 0
    ) > 50:
        raise ValueError("More than 50 admitted release draws on one query")
    x = rows.join(scores, on=ids, how="left", validate="m:1").join(
        queries.select(QUERY, bag_views=pl.col("spectra").list.len()), on=QUERY, validate="m:1"
    )
    if x.filter(pl.col("drawing_id").is_not_null() & pl.col("n_views").is_null()).height:
        raise ValueError(
            "Unprocessed candidate drawings in score ledger; an unfinished batch is not a missing score"
        )
    failed = x.filter(
        pl.col("n_views").is_not_null()
        & (
            (pl.col("n_views") != pl.col("bag_views"))
            | (pl.col("n_scored") > pl.col("n_views"))
            | (
                pl.col("f0_sum").is_finite()
                & ((pl.col("n_scored") != pl.col("n_views")) | (pl.col("n_views") == 0))
            )
        )
    )
    if failed.height:
        raise ValueError(
            f"Cohort does not use the same complete released acquisition bag: {failed.head(2).to_dicts()}"
        )
    compatible = pl.col("q_drawing_matches_key").fill_null(False)
    x = x.with_columns(
        listed=pl.col("source") == "listed",
        f=pl.when(compatible).then(clean("f0_sum")),
        q=pl.when(compatible).then(clean("q_cond")),
    )
    stats = (
        x.group_by("source", "admitted50")
        .agg(
            pl.len().alias("rows"),
            pl.col(KEY).null_count().alias("unkeyed"),
            (pl.col(KEY).is_not_null() & ~compatible).sum().alias("unusable_identity_graph_rows"),
            pl.struct(QUERY, KEY)
            .filter(pl.col(KEY).is_not_null() & ~compatible)
            .n_unique()
            .alias("unusable_query_identity_pairs"),
            pl.col("drawing_id").n_unique().alias("distinct_drawings"),
            pl.col("f").null_count().alias("missing_f"),
            pl.col("q").null_count().alias("missing_q"),
            (pl.col("n_scored") < pl.col("n_views")).sum().alias("partial_bag_or_unsupported"),
        )
        .to_dicts()
    )
    x = x.drop_nulls(KEY)
    # An emitted alias of a listed structure cannot skew the anchor median.
    med = (
        x.filter(pl.col("listed") & pl.col("f").is_not_null() & pl.col("q").is_not_null())
        .unique([QUERY, "formula", "drawing_id"])
        .group_by(QUERY, "formula")
        .agg(qmed=pl.col("q").median())
    )
    x = x.join(med, on=[QUERY, "formula"], how="left").with_columns(
        evidence=pl.col("f") + 0.1 * (pl.col("q") - pl.col("qmed")).fill_null(0.0)
    )
    listed = pl.col("listed")
    admitted = ~listed & pl.col("admitted50")
    a = (
        x.group_by(QUERY, KEY, "formula")
        .agg(
            order=pl.col("incumbent_rank").filter(listed).min(),
            draw=pl.col("w_rank").filter(admitted).min(),
            any_draw=pl.col("w_rank").filter(~listed).min(),
            n_l=listed.sum(),
            n_w=admitted.sum(),
            l_q=pl.col("q").filter(listed).count(),
            w_q=pl.col("q").filter(admitted).count(),
            l_f=pl.col("f").filter(listed).count(),
            w_f=pl.col("f").filter(admitted).count(),
            joint=(pl.col("f").is_not_null() & pl.col("q").is_not_null() & (listed | admitted)).any(),
            anchor=pl.col("evidence").filter(listed).max(),
            proposal=pl.col("evidence").filter(admitted).max(),
            any_proposal=pl.col("evidence").filter(~listed).max(),
            anchor_f=pl.col("f").filter(listed).max(),
            proposal_f=pl.col("f").filter(admitted).max(),
        )
        .sort(QUERY, "order", "draw", KEY, nulls_last=True)
    )
    return (a, stats, x) if retain_drawings else (a, stats)


def coverage(scored, total):
    return "no_rows" if not total else "none" if not scored else "complete" if scored == total else "partial"


def query_orders(frame):
    table = frame.select(
        KEY,
        "formula",
        "order",
        "draw",
        "any_draw",
        "anchor",
        "proposal",
        "any_proposal",
        "anchor_f",
        "proposal_f",
    ).rows()
    order, places, all_places = {}, {}, {}
    for key, _, rank, draw, any_draw, *_ in table:
        if rank is not None:
            order[key] = min(rank, order.get(key, rank))
        if draw is not None:
            places[key] = min(draw, places.get(key, draw))
        if any_draw is not None:
            all_places[key] = min(any_draw, all_places.get(key, any_draw))
    inc = sorted(order, key=lambda k: (order[k], k))
    if sorted(order.values()) != list(range(1, len(inc) + 1)):
        raise ValueError(f"Incumbent identity ranks not dense: query {frame[QUERY][0]}")
    idx = {key: i for i, key in enumerate(inc)}
    anchors, raw_anchors = defaultdict(list), defaultdict(list)
    proposals, raw_proposals, all_proposals = [], [], []
    scores, all_scores = {}, {}
    for key, formula, _, draw, any_draw, anchor, proposal, any_proposal, anchor_f, proposal_f in table:
        for score in (anchor, any_proposal):
            if score is not None:
                all_scores[key] = max(score, all_scores.get(key, score))
        for s in (anchor, proposal):
            if s is not None:
                scores[key] = max(s, scores.get(key, s))
        if formula is None:
            continue
        if anchor is not None and key in idx:
            anchors[formula].append((idx[key], anchor))
            raw_anchors[formula].append((idx[key], anchor_f))
        if proposal is not None and key not in idx:
            proposals.append(Proposal(key, formula, proposal, draw))
            raw_proposals.append(Proposal(key, formula, proposal_f, draw))
        if any_proposal is not None and key not in idx:
            all_proposals.append(Proposal(key, formula, any_proposal, any_draw))
    needed = {p.formula for p in all_proposals}
    a = {f: Anchor.build(v) for f, v in anchors.items() if f in needed}
    b = {f: Anchor.build(v) for f, v in raw_anchors.items() if f in needed}
    systems = {grid_name(lam): insertion(inc, a, proposals, lam) for lam in GRID}
    systems["F_only"] = insertion(inc, b, raw_proposals)
    systems["full_union"] = full_rerank(inc, scores, places)
    systems["all_saved_insert_0"] = insertion(inc, a, all_proposals)
    systems["all_saved_full_union"] = full_rerank(inc, all_scores, all_places)
    return inc, set(places), set(all_places), systems


def outcome(order, key, incumbent, first25):
    try:
        rank = order.index(key) + 1
    except ValueError:
        rank = None
    prefix = set(order[:CUTOFF])
    return {
        "rank": rank,
        "rr": 1.0 / rank if rank is not None and rank <= CUTOFF else 0.0,
        "lost_incumbent_slots": len(first25 - prefix),
        "inserted_top25": len(prefix - incumbent),
    }


def build_outcomes(candidates, queries):
    meta = {r[QUERY]: r for r in queries.iter_rows(named=True)}
    flags, records = [], []
    groups = dict(candidates.group_by(QUERY, maintain_order=True))
    empty = candidates.head(0)
    for qid, q in meta.items():
        group = groups.get((qid,), empty)
        inc, wrote, all_wrote, systems = query_orders(group)
        key = q["key"]
        drawn = group.filter(pl.col(KEY) == key)
        f = bool(drawn.height and (drawn["l_f"].sum() + drawn["w_f"].sum()))
        q_cond = bool(drawn.height and (drawn["l_q"].sum() + drawn["w_q"].sum()))
        both = bool(drawn.height and drawn["joint"].any())
        source = "incumbent" if key in inc else "admitted write only" if key in wrote else "absent from union"
        oracle_rank = None
        if source == "admitted write only":
            formulas = (
                drawn.filter(pl.col("proposal").is_not_null()).get_column("formula").drop_nulls().to_list()
            )
            anchor_rows = group.filter(pl.col("formula").is_in(formulas) & pl.col("anchor").is_not_null())
            if anchor_rows.height:
                anchor_keys = set(anchor_rows[KEY])
                oracle_rank = next((i for i, k in enumerate(inc, 1) if k in anchor_keys), None)
        oracle_gain = 1.0 / oracle_rank if oracle_rank is not None and oracle_rank <= CUTOFF else 0.0
        issued_set, first25 = set(inc), set(inc[:CUTOFF])
        scope = (
            group.filter(pl.col("formula") == q["w1_formula"])
            if q["w1_formula"] is not None
            else group.head(0)
        )
        cols = ["l_f", "w_f", "l_q", "w_q", "n_l", "n_w"]
        fn, fw, cn, cw, ln, lw = scope.select(pl.col(cols).sum()).row(0)
        all_f = group["l_f"].sum() + group["w_f"].sum()
        all_rows = group["n_l"].sum() + group["n_w"].sum()
        flags.append(
            {
                QUERY: qid,
                "true_origin": source,
                "saved_origin": "later saved write only"
                if source == "absent from union" and key in all_wrote
                else source,
                "all_genuinely_new": len(all_wrote - issued_set),
                "target_both": both,
                "target_evidence": "absent"
                if source == "absent from union"
                else "F and q on a drawing"
                if both
                else "F and q on different drawings"
                if f and q_cond
                else "F only"
                if f
                else "q only"
                if q_cond
                else "neither",
                "query_F": coverage(all_f, all_rows),
                "anchor_F": coverage(fn, ln),
                "anchor_q": coverage(cn, ln),
                "written_F": coverage(fw, lw),
                "written_q": coverage(cw, lw),
                "incumbents": len(inc),
                "genuinely_new": len(wrote - issued_set),
                "earliest_formula_oracle_rank": oracle_rank,
                "sole_correct_write_oracle_gain": oracle_gain,
            }
        )
        for arm, order in systems.items():
            records.append(
                {
                    QUERY: qid,
                    "arm": arm,
                    "issued_keys": order[:CUTOFF],
                    **outcome(order, key, issued_set, first25),
                }
            )
    if len(flags) != len(queries):
        raise ValueError(
            "At least one query has no keyed rows; explicitly verify its issued incumbent before scoring"
        )
    return pl.DataFrame(
        flags, schema_overrides={QUERY: pl.UInt32, "earliest_formula_oracle_rank": pl.Int32}
    ), pl.DataFrame(records, schema_overrides={QUERY: pl.UInt32, "rank": pl.Int32})


def weights_and_fit(fit):
    counts = fit.group_by("cls", "pool").len().sort("cls", "pool")
    levels = {c: counts.filter(pl.col("cls") == c).height for c in CLASSES}
    membership = counts.to_dicts()
    if any(not n for n in levels.values()):
        return {
            "lambda": "abstain",
            "reason": "required training class absent",
            "effective_n": 0.0,
            "counts": membership,
            "fit_n": len(fit),
            "train_mrr": None,
        }, math.inf
    w = {(c, s): CLASSES[c] / levels[c] / n for c, s, n in counts.iter_rows()}
    weights = np.array([w[c, s] for c, s in fit.select("cls", "pool").iter_rows()])
    assert np.isclose(weights.sum(), 1.0)
    vals = [float(np.dot(fit[grid_name(lam)].to_numpy(), weights)) for lam in GRID]
    best = float(max(vals))
    idx = max(i for i, v in enumerate(vals) if best - v <= 1e-12)
    lam = GRID[idx]
    return (
        {
            "lambda": str(lam) if np.isfinite(lam) else "abstain",
            "reason": "selected on donor training queries",
            "effective_n": 1.0 / float(weights @ weights),
            "counts": membership,
            "fit_n": len(fit),
            "train_mrr": vals[idx],
        },
        lam,
    )


def calibrate(q, metrics):
    wide = metrics.filter(pl.col("arm").is_in([grid_name(lam) for lam in GRID])).pivot(
        index=QUERY, on="arm", values="rr"
    )
    d = q.select(QUERY, "formula", "pool", "cls").join(wide, on=QUERY, validate="1:1")
    selected, log = [], {}
    for source in sorted(d["pool"].unique()):
        hold = d.filter(pl.col("pool") == source)
        target_formulas = set(hold["formula"].to_list())
        fit = d.filter((pl.col("pool") != source) & ~pl.col("formula").is_in(sorted(target_formulas)))
        assert not set(fit["formula"]) & target_formulas
        log[source], lam = weights_and_fit(fit)
        log[source].update(
            excluded_formula_overlap=d.filter(pl.col("pool") != source).height - fit.height, test_n=len(hold)
        )
        selected.append(
            hold.select(QUERY, pl.lit(grid_name(lam)).alias("arm"))
            .join(metrics, on=[QUERY, "arm"], validate="1:1")
            .with_columns(arm=pl.lit("calibrated"))
        )
    log["deployment_all_sources"], _ = weights_and_fit(d)
    return pl.concat(selected), log


def archive_check(ref):
    return dict(
        queries=len(ref),
        release_raw_per_query_disagreements=ref.filter(
            pl.col("archive") != pl.col("direct_raw_release")
        ).height,
        fused_raw=ref["fused"].mean(),
        insert_raw=ref["archive"].mean(),
        insert_issued=ref["release"].mean(),
        improved=int((ref["archive"] > ref["fused"]).sum()),
        harmed=int((ref["archive"] < ref["fused"]).sum()),
        focus=ref.drop_nulls("old_raw_rank").group_by("pool").len().to_dicts(),
        focus_raw=ref.drop_nulls("old_raw_rank")
        .group_by("pool")
        .agg(
            pl.col("old_raw_rank").min().alias("min"),
            pl.col("old_raw_rank").median().alias("median"),
            pl.col("old_raw_rank").max().alias("max"),
        )
        .to_dicts(),
    )


def audit_inputs(q, ref):
    if len(q) != 2750 or q[QUERY].n_unique() != 2750 or q["key"].null_count() or q["formula"].null_count():
        raise ValueError("Require all 2,750 frozen queries, identities and formula clusters")
    v = q.join(ref, on=QUERY, validate="1:1", suffix="_ref")
    assert len(v) == len(q)
    assert v.filter(
        ~pl.col("formula").eq_missing(pl.col("formula_ref"))
        | ~pl.col("cls").eq(pl.col("cls_ref"))
        | ~pl.col("pool").eq(pl.col("pool_ref"))
    ).is_empty()
    assert (v["judge_weight"].fill_null(0.0) - v["historical_weight"].fill_null(0.0)).abs().max() < 1e-10
    assert q.filter(pl.col("judge_weight") > 0).height == 1750
    return q.join(
        ref.select(
            QUERY,
            "absent",
            "fused",
            "archive",
            "release",
            "old_raw_rank",
            "verified_place",
            "reference_baseline_rr",
        ),
        on=QUERY,
        validate="1:1",
    )


def strata(q):
    masks = {
        "all": np.ones(len(q), bool),
        "exclude_3_acquisition_mirrors": ~q[QUERY].is_in([2478, 2524, 2735]).to_numpy(),
        "full-pool-absent C3": q["absent"].to_numpy(),
        "43 correct writes formerly below 25": q["old_raw_rank"].is_not_null().to_numpy(),
    }
    for feature in (
        "pool",
        "cls",
        "true_origin",
        "target_evidence",
        "saved_origin",
        "bag_size",
        "query_F",
        "anchor_F",
        "anchor_q",
        "written_F",
        "written_q",
    ):
        for value in sorted(q[feature].unique()):
            masks[f"{feature}={value}"] = (q[feature] == value).to_numpy()
    for name in sorted(q["pool"].unique()):
        for cls in CLASSES:
            masks[f"{name} {cls}"] = masks[f"pool={name}"] & masks[f"cls={cls}"]
    if "independent_C1_reference" in q.columns:
        pub_c1 = (q["pool"] == "pub") & (q["cls"] == "C1")
        avail = q["independent_C1_reference"].fill_null(False)
        masks["pub C1 with independent reference"] = (pub_c1 & avail).to_numpy()
        masks["pub C1 without independent reference"] = (pub_c1 & ~avail).to_numpy()
    return {name: mask for name, mask in masks.items() if np.any(mask)}


def summarize(q, metrics):
    arms = ["base", "insert_0", "calibrated", *ADDITIONAL_ARMS]
    q = q.sort(QUERY)
    refs = {"incumbent": q["reference_baseline_rr"].to_numpy(), "shipped_insert": q["release"].to_numpy()}
    zero = metrics.filter(pl.col("arm") == "insert_0").sort(QUERY)
    refs["fixed_zero"] = zero["rr"].to_numpy()
    refs["full_50"] = metrics.filter(pl.col("arm") == "full_union").sort(QUERY)["rr"].to_numpy()
    _, cluster = np.unique(q["formula"].to_numpy(), return_inverse=True)
    nform = int(cluster.max() + 1)
    n = 0
    mass, contrasts, where_out = [], [], []
    summary = []
    for arm in arms:
        a = metrics.filter(pl.col("arm") == arm).sort(QUERY)
        assert np.array_equal(a[QUERY], q[QUERY])
        score = a["rr"].to_numpy()
        if arm == "base":
            mismatch = np.flatnonzero(score != refs["incumbent"])
            if len(mismatch):
                raise ValueError(
                    f"Baseline disagrees with issued key ranks on {len(mismatch)} qids, first {q[QUERY].to_numpy()[mismatch[:10]].tolist()}"
                )
        for name, mask in strata(q).items():
            for weight_label, base_w in [
                ("uniform", np.ones(len(q))),
                ("judge_native", q["judge_weight"].fill_null(0).to_numpy()),
            ]:
                weight = base_w * mask
                active = weight > 0
                denom = weight.sum()
                if not denom:
                    continue
                w = weight / denom
                row = dict(
                    arm=arm,
                    cell=name,
                    weight=weight_label,
                    n=int(active.sum()),
                    clusters=int(len(set(cluster[active]))),
                    weight_mass=float(denom),
                    effective_n=float(1 / (w @ w)),
                    rr=float(w @ score),
                    top1=float(w @ (score == 1)),
                    top25=float(w @ (score > 0)),
                    issued_inserts=float(w @ a["inserted_top25"].to_numpy()),
                    lost_incumbent_slots=float(w @ a["lost_incumbent_slots"].to_numpy()),
                )
                for refname, base in refs.items():
                    d = score - base
                    row[f"over_{refname}"] = float(w @ d)
                    row[f"gross_gain_{refname}"] = float(w @ np.maximum(d, 0))
                    row[f"displaced_credit_{refname}"] = float(w @ np.maximum(-d, 0))
                    row[f"improved_{refname}"] = int(((d > 0) & active).sum())
                    row[f"harmed_{refname}"] = int(((d < 0) & active).sum())
                    # Resample target formula clusters, freezing the selected models and query weights.
                    if (
                        name
                        in {"all", "exclude_3_acquisition_mirrors", "43 correct writes formerly below 25"}
                        or name.startswith("pool=")
                        or name.startswith("cls=")
                    ):
                        contrasts.append(np.bincount(cluster, weights=weight * d, minlength=nform))
                        mass.append(np.bincount(cluster, weights=weight, minlength=nform))
                        where_out.append((n, refname))
                summary.append(row)
                n += 1
    # Use identical bootstrap draws for baseline and alternative outcomes and all weights/marginals.
    rng = np.random.default_rng(270113)
    bootstrap = []
    weighted_sums = np.stack(contrasts, axis=1)
    weights = np.stack(mass, axis=1)
    for _ in range(32):
        counts = rng.multinomial(nform, np.full(nform, 1 / nform), size=64).astype(float)
        d = counts @ weights
        numer = counts @ weighted_sums
        bootstrap.append(np.divide(numer, d, out=np.full_like(d, np.nan), where=d > 0))
    bounds = np.nanquantile(np.concatenate(bootstrap), [0.025, 0.975], axis=0)
    for j, (row, ref) in enumerate(where_out):
        summary[row]["lo_" + ref] = float(bounds[0, j])
        summary[row]["hi_" + ref] = float(bounds[1, j])
    return pl.DataFrame(summary, infer_schema_length=None)


def order_fixtures():
    """Fixture for missing q/F, aliases, no formula anchors, complete-bag enforcement and tuning."""
    rows = pl.DataFrame(
        [
            (0, 0, "a", "X", "listed", False, 1, None, -10.0),
            (0, 1, "a", "X", "listed", False, None, None, -10.0),
            (0, 2, "b", "Y", "listed", False, 2, None, None),
            (0, 3, "c", "X", "listed", False, 3, None, None),
            (0, 4, "a", "X", "written", True, None, 1, 100.0),
            (0, 5, "w", "X", "written", True, None, 2, None),
            (0, 6, "nof", "X", "written", True, None, 3, 50.0),
            (0, 7, "orphan", "Z", "written", True, None, 4, 2.0),
            (0, 8, "late", "X", "written", False, None, 120, None),
        ],
        schema=[
            QUERY,
            "drawing_id",
            KEY,
            "formula",
            "source",
            "admitted50",
            "incumbent_rank",
            "w_rank",
            "q_cond",
        ],
        orient="row",
    )
    q = pl.DataFrame(
        {QUERY: [0, 1], "spectra": [[10, 11], []], "key": ["w", "missing"], "w1_formula": ["X", None]}
    )
    sc = pl.DataFrame(
        {
            QUERY: [0] * 9,
            "drawing_id": list(range(9)),
            "f0_sum": [3.0, 2.0, 5.0, 1.0, 15.0, 4.0, None, 10.0, 20.0],
            "n_views": [2] * 9,
            "n_scored": [2] * 6 + [1, 2, 2],
        }
    )
    rows = rows.with_columns(pl.lit(True).alias("q_drawing_matches_key"))
    c, _ = candidate_view(rows, sc, q)
    _, _, _, arms = query_orders(c)
    assert arms["insert_0"] == ["w", "a", "b", "c"], arms
    assert arms["full_union"] == ["a", "orphan", "b", "w", "c"]
    assert arms["all_saved_insert_0"] == ["late", *arms["insert_0"]]
    assert arms["all_saved_full_union"] == ["a", "late", "orphan", "b", "w", "c"]
    incompatible = rows.with_columns((pl.col(KEY) != "late").alias("q_drawing_matches_key"))
    c_bad, _ = candidate_view(incompatible, sc, q)
    assert query_orders(c_bad)[-1]["all_saved_insert_0"] == arms["insert_0"]
    flags, metrics = build_outcomes(c, q)
    assert flags.height == 2 and metrics.filter((pl.col(QUERY) == 1) & (pl.col("rr") != 0)).is_empty()
    assert flags.filter(pl.col(QUERY) == 0)["target_evidence"].item() == "F only"
    # One missing score ledger row cannot silently disappear as 'unsupported'.
    try:
        candidate_view(rows, sc.slice(1), q)
    except ValueError as exc:
        assert "Unprocessed" in str(exc)
    else:
        raise AssertionError("An unfinished score ledger was accepted")
    fit = pl.DataFrame(
        [{"pool": "s1", "cls": "C1"}, {"pool": "s1", "cls": "C2"}, {"pool": "s2", "cls": "C3"}]
    )
    fit = fit.with_columns(*[pl.lit(0.5).alias(grid_name(v)) for v in GRID])
    audit, lam = weights_and_fit(fit)
    assert math.isinf(lam) and audit["fit_n"] == 3 and audit["effective_n"] > 2
    # Exercise the running end-to-end report with a held-out source that has no C1, plus cross-source formula collisions.
    labels = pl.DataFrame(
        [
            {
                "qid": i,
                "key": str(i),
                "pool": pool,
                "cls": cls,
                "formula": str(i) if i % 5 else "shared",
                "judge_weight": 1 / 6 if i < 6 else None,
                "reference_baseline_rr": 0.5,
                "release": 0.5,
                "absent": False,
                "old_raw_rank": None,
                "true_origin": "incumbent",
                "saved_origin": "incumbent",
                "bag_size": "1",
                "target_evidence": "F only",
                "query_F": "complete",
                "anchor_F": "complete",
                "anchor_q": "none",
                "written_F": "complete",
                "written_q": "none",
            }
            for i, (pool, cls) in enumerate(
                (p, c) for p in ("donor1", "donor2", "e180") for c in CLASSES if p != "e180" or c != "C1"
            )
        ]
    )
    results = [
        {
            QUERY: i,
            "arm": arm,
            "rank": 2 if i % 2 or arm == "base" else 1,
            "rr": 0.5 if i % 2 or arm == "base" else 1.0,
            "lost_incumbent_slots": int(arm != "base"),
            "inserted_top25": int(arm != "base"),
        }
        for i in labels[QUERY]
        for arm in [*[grid_name(lam) for lam in GRID], *ADDITIONAL_ARMS]
    ]
    all_arms = pl.DataFrame(results)
    calibrated, calibration = calibrate(labels, all_arms)
    assert calibrated.height == labels.height and set(calibration) == {
        "donor1",
        "donor2",
        "e180",
        "deployment_all_sources",
    }
    s = summarize(labels, pl.concat([all_arms, calibrated]))
    base = s.filter((pl.col("arm") == "base") & (pl.col("cell") == "all"))
    assert base.height == 2 and all(v == 0 for v in base["hi_incumbent"])


def deployment_cost(rows, queries):
    # Count exact full acquisition views an unlabelled deployed scorer would need, including ties/aliases.
    ids = [QUERY, "drawing_id"]
    listed = rows.filter(pl.col("source") == "listed").drop_nulls(KEY)
    writes = rows.filter((pl.col("source") == "written") & pl.col("admitted50")).drop_nulls(KEY)
    new = writes.join(listed.select(QUERY, KEY).unique(), on=[QUERY, KEY], how="anti")
    formulas = (
        new.select(QUERY, "formula")
        .drop_nulls()
        .unique()
        .join(listed.select(QUERY, "formula").drop_nulls().unique(), on=[QUERY, "formula"], how="semi")
    )
    bag_views = queries.select(QUERY, views=pl.col("spectra").list.len().cast(pl.UInt64))

    def price(tbl):
        counted = tbl.select(ids).drop_nulls().unique().group_by(QUERY).len()
        by = (
            bag_views.join(counted, on=QUERY, how="left")
            .with_columns(pl.col("len").fill_null(0))
            .with_columns(physical_views=pl.col("len") * pl.col("views"))
        )
        return dict(
            query_drawings=int(by["len"].sum()),
            drawing_acquisition_views=int(by["physical_views"].sum()),
            active_queries=int((by["len"] > 0).sum()),
            median_views=float(by["physical_views"].median()),
            p95_views=int(by["physical_views"].quantile(0.95)),
            max_views=int(by["physical_views"].max()),
        )

    ranked = pl.concat([listed.select(ids), writes.select(ids)])
    all_ranked = rows.drop_nulls(KEY).select(ids)
    anchored = pl.concat(
        [s.join(formulas, on=[QUERY, "formula"], how="semi").select(ids) for s in (listed, new)]
    )
    return {
        "50_gate_union": price(ranked),
        "all_saved_union": price(all_ranked),
        "primary_same_formula_anchors_and_new_writes": price(anchored),
        "incumbent_only_submission_additional_f0_views": 0,
    }


def evaluate(data, manifest, scorefile, out):
    ref = references(data)
    q = audit_inputs(pl.read_parquet(manifest / "queries.parquet"), ref)
    mirror = pl.read_parquet(data / "tmp/mirror_20261120/c1_indep.parquet").select(
        QUERY, independent_C1_reference="indep"
    )
    q = q.join(mirror, on=QUERY, how="left", validate="1:1")
    held = q.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C1"))
    assert held.height == 136 and held["independent_C1_reference"].null_count() == 0
    assert (~held["independent_C1_reference"]).sum() == 16
    cols = [
        QUERY,
        "drawing_id",
        KEY,
        "formula",
        "source",
        "admitted50",
        "incumbent_rank",
        "w_rank",
        "q_cond",
        "q_drawing_matches_key",
    ]
    rows = pl.read_parquet(manifest / "rows.parquet", columns=cols)
    scores = pl.read_parquet(scorefile, columns=[QUERY, "drawing_id", "f0_sum", "n_views", "n_scored"])
    cost = deployment_cost(rows, q)
    c, coverage_stats = candidate_view(rows, scores, q)
    del scores, rows
    flags, metrics = build_outcomes(c, q)
    del c
    q = (
        q.join(flags, on=QUERY, validate="1:1")
        .with_columns(
            bag_size=pl.when(pl.col("spectra").list.len() >= 4)
            .then(pl.lit("4+"))
            .otherwise(pl.col("spectra").list.len().cast(pl.String))
        )
        .drop("spectra")
    )
    calibrated, selection = calibrate(q, metrics)
    metrics = pl.concat([metrics, calibrated]).sort(QUERY, "arm")
    checked = metrics.join(
        q.select(
            QUERY, "true_origin", "saved_origin", "reference_baseline_rr", "sole_correct_write_oracle_gain"
        ),
        on=QUERY,
        validate="m:1",
    )
    bounded = checked.filter(pl.col("arm").is_in([*[grid_name(lam) for lam in GRID], "F_only", "calibrated"]))
    assert bounded.filter(
        pl.col("rr") > pl.col("reference_baseline_rr") + pl.col("sole_correct_write_oracle_gain") + 1e-12
    ).is_empty()
    affirmative = checked.filter(
        (pl.col("arm") == "all_saved_insert_0") & (pl.col("rr") > pl.col("reference_baseline_rr"))
    )
    assert affirmative.filter(
        ~pl.col("saved_origin").is_in(["admitted write only", "later saved write only"])
    ).is_empty()
    report = summarize(q, metrics)
    gate = q.with_columns(oracle=pl.col("reference_baseline_rr") + pl.col("sole_correct_write_oracle_gain"))

    def upper(g):
        w = g["judge_weight"].fill_null(0)
        return {
            "queries": len(g),
            "known_admitted_exclusive": int((g["true_origin"] == "admitted write only").sum()),
            "can_enter_25": int((g["sole_correct_write_oracle_gain"] > 0).sum()),
            "native_gross": g["sole_correct_write_oracle_gain"].mean(),
            "judge_gross": float((g["sole_correct_write_oracle_gain"] * w).sum() / w.sum())
            if w.sum()
            else None,
        }

    oracle = {
        "all": upper(gate),
        "C2": upper(gate.filter(pl.col("cls") == "C2")),
        "C3": upper(gate.filter(pl.col("cls") == "C3")),
        "focus43": upper(gate.drop_nulls("old_raw_rank")),
        **{p: upper(gate.filter(pl.col("pool") == p)) for p in sorted(gate["pool"].unique())},
    }
    q.write_parquet(out / "query_features.parquet")
    reported = metrics.filter(pl.col("arm").is_in(["base", "insert_0", "calibrated", *ADDITIONAL_ARMS]))
    issued = reported.select(QUERY, "arm", "rr", "issued_keys").join(
        q.select(QUERY, "key"), on=QUERY, validate="m:1"
    )
    for rr, prefix, target in issued.select("rr", "issued_keys", "key").iter_rows():
        assert len(prefix) <= CUTOFF and len(prefix) == len(set(prefix))
        assert rr == (1 / (1 + prefix.index(target)) if target in prefix else 0.0)
    issued.select(QUERY, "arm", "issued_keys").write_parquet(out / "issued25.parquet")
    metrics = metrics.drop("issued_keys")
    metrics.write_parquet(out / "per_query.parquet")
    report.write_parquet(out / "summary.parquet")
    lead_view = (
        report.filter(
            pl.col("arm").is_in(["insert_0", "calibrated"])
            & (pl.col("cell").eq("all") | pl.col("cell").str.starts_with("pool="))
        )
        .select(
            "arm",
            "cell",
            "weight",
            "n",
            shipped_insert_rr=pl.col("rr") - pl.col("over_shipped_insert"),
            rr="rr",
            delta_510="over_shipped_insert",
            lo_510="lo_shipped_insert",
            hi_510="hi_shipped_insert",
            gross_gain="gross_gain_shipped_insert",
            lost_credit="displaced_credit_shipped_insert",
            improved="improved_shipped_insert",
            harmed="harmed_shipped_insert",
            delta_498="over_incumbent",
        )
        .sort("cell", "weight", "arm")
    )
    lead_view.write_csv(out / "lead_view.tsv", separator="\t")
    metrics.join(q.drop_nulls("old_raw_rank"), on=QUERY, how="semi").join(
        q.select(QUERY, "key", "pool", "old_raw_rank", "verified_place", "target_evidence", "query_F"),
        on=QUERY,
    ).write_parquet(out / "focus43.parquet")
    # Where a new write removed RR from a former listed truth, publish the original rank outcome.
    original = q.select(
        QUERY,
        "pool",
        "cls",
        "judge_weight",
        old_rank=pl.when(pl.col("reference_baseline_rr") > 0).then(
            (1 / pl.col("reference_baseline_rr")).round().cast(pl.Int32, strict=False)
        ),
    )
    (
        metrics.filter(pl.col("arm").is_in(["insert_0", "calibrated", *ADDITIONAL_ARMS]))
        .join(original, on=QUERY)
        .filter(pl.col("old_rank").is_not_null() & (pl.col("rr") < 1 / pl.col("old_rank")))
        .group_by("arm", "pool", "cls", "old_rank")
        .agg(
            pl.len().alias("queries"),
            (1 / pl.col("old_rank") - pl.col("rr")).sum().alias("lost_rr_sum"),
            ((1 / pl.col("old_rank") - pl.col("rr")) * pl.col("judge_weight").fill_null(0))
            .sum()
            .alias("lost_judge_mass"),
        )
        .sort("arm", "pool", "cls", "old_rank")
        .write_parquet(out / "displacement.parquet")
    )
    return {
        "references": archive_check(ref),
        "coverage": coverage_stats,
        "deployment_counts": cost,
        "calibration": selection,
        "correct_write_slot_oracle": oracle,
        "headline": report.filter(pl.col("cell") == "all").to_dicts(),
    }


def admission_read(data, manifest, out):
    q = audit_inputs(pl.read_parquet(manifest / "queries.parquet"), references(data))
    rows = (
        pl.scan_parquet(manifest / "rows.parquet")
        .select(QUERY, KEY, "source", "formula", "issued_key_rank", "incumbent_rank", "admitted50")
        .drop_nulls(KEY)
    )
    stock = rows.filter(pl.col("source") == "listed").select(
        QUERY, KEY, "formula", "issued_key_rank", "incumbent_rank"
    )
    first = (
        stock.drop_nulls(["formula", "issued_key_rank"])
        .group_by(QUERY, "formula")
        .agg(first=pl.col("issued_key_rank").min())
    )
    guesses = (
        rows.filter(pl.col("source") == "written")
        .select(QUERY, KEY, "formula", "admitted50")
        .join(stock.select(QUERY, KEY).unique(), on=[QUERY, KEY], how="anti")
    )
    hits = (
        guesses.join(q.select(QUERY, pl.col("key").alias(KEY)).lazy(), on=[QUERY, KEY], how="semi")
        .join(first, on=[QUERY, "formula"], how="left")
        .group_by(QUERY)
        .agg(
            hit50=pl.col("admitted50").any(),
            hit_all=pl.lit(True),
            best50=pl.col("first").filter("admitted50").min(),
            best_all=pl.col("first").min(),
        )
        .collect()
    )
    t = (
        q.join(hits, on=QUERY, how="left", validate="1:1")
        .select(
            QUERY,
            "pool",
            "cls",
            "formula",
            "judge_weight",
            "old_raw_rank",
            "absent",
            "reference_baseline_rr",
            pl.col("hit50", "hit_all").fill_null(False),
            "best50",
            "best_all",
        )
        .with_columns(
            *[
                pl.when(pl.col(rank) <= 25).then(1 / pl.col(rank)).otherwise(0.0).alias(col)
                for rank, col in [("best50", "oracle50"), ("best_all", "oracle_all")]
            ]
        )
    )
    assert not t.filter(
        (pl.col("hit50") & ~pl.col("hit_all"))
        | ((pl.col("hit50") | pl.col("hit_all")) & (pl.col("reference_baseline_rr") > 0))
    ).height
    t.write_parquet(out / "budget_queries.parquet")
    result = []
    absent = t.filter("absent")
    groups = {"all": t, "43": t.drop_nulls("old_raw_rank"), "full-pool-absent C3": absent}
    groups.update({f"full-pool-absent C3 {k[0]}": v for k, v in absent.group_by("pool")})
    groups.update({k[0]: v for k, v in t.group_by("pool")})
    groups.update({k[0]: v for k, v in t.group_by("cls")})
    for label, d in groups.items():
        for name, weight in [
            ("uniform", np.ones(len(d))),
            ("judge_native", d["judge_weight"].fill_null(0).to_numpy()),
        ]:
            if not weight.sum():
                continue
            positive = weight > 0
            mass = float(weight.sum())
            weight = weight / mass
            result.append(
                dict(
                    cell=label,
                    weight=name,
                    n=int(positive.sum()),
                    weight_mass=mass,
                    true_new50=int((positive & d["hit50"].to_numpy()).sum()),
                    true_new_all=int((positive & d["hit_all"].to_numpy()).sum()),
                    slot_upper50=float(weight @ d["oracle50"].to_numpy()),
                    slot_upper_all=float(weight @ d["oracle_all"].to_numpy()),
                    extra_gross_ceiling=float(weight @ (d["oracle_all"] - d["oracle50"]).to_numpy()),
                )
            )
    return {"admission": result}


def manifest_baseline(data, root):
    ref = references(data)
    qpath, rowpath = root / "queries.parquet", root / "rows.parquet"
    if not qpath.exists():
        qpath, rowpath = root / "queries_stage.tmp.parquet", root / "rows_stage.tmp.parquet"
    q = audit_inputs(pl.read_parquet(qpath), ref)
    stock = (
        pl.scan_parquet(rowpath)
        .filter((pl.col("source") == "listed") & pl.col("incumbent_rank").is_not_null())
        .select(QUERY, KEY, "incumbent_rank")
        .collect()
    )
    assert stock.height == stock.unique([QUERY, KEY]).height == stock.unique([QUERY, "incumbent_rank"]).height
    dense = stock.group_by(QUERY).agg(pl.len().alias("n"), peak=pl.col("incumbent_rank").max())
    assert dense.filter(pl.col("peak") != pl.col("n")).is_empty()
    d = q.join(stock.rename({KEY: "key"}), on=[QUERY, "key"], how="left", validate="1:1").with_columns(
        baseline=pl.when(pl.col("incumbent_rank") <= 25).then(1 / pl.col("incumbent_rank")).otherwise(0.0)
    )
    fails = d.filter(pl.col("baseline") != pl.col("reference_baseline_rr"))
    assert fails.is_empty(), fails.head(8).to_dicts()
    cells = []
    for (pool, cls), e in d.group_by("pool", "cls"):
        cells.append(
            dict(source=pool, cls=cls, n=len(e), native=e["baseline"].mean(), ship=e["release"].mean())
        )
    wc = d.filter((pl.col("cls") == "C2") & (pl.col("judge_weight") > 0))
    judge = (d["baseline"] * d["judge_weight"]).sum() / d["judge_weight"].sum()
    return {
        "archive": archive_check(ref),
        "baseline_issued": d["baseline"].mean(),
        "judge_native": judge,
        "judge_native_C2": (wc["baseline"] * wc["judge_weight"]).sum() / wc["judge_weight"].sum(),
        "per_query_mismatches": len(fails),
        "empty_incumbent": d.join(dense, on=QUERY, how="anti")[QUERY].to_list(),
        "by_source_class": cells,
        "path": str(rowpath),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixtures", "archive", "baseline", "admission", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.data / "tmp/toys_20261119/astra/challenge_f0_placement"
    out = args.out or base / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with Scope(whole=True, interval=0.1) as scope:
        if args.mode == "fixtures":
            fixtures()
            order_fixtures()
            result = {"passed": True}
        elif args.mode == "archive":
            result = archive_check(references(args.data))
        elif args.mode == "admission":
            result = admission_read(args.data, args.manifest or args.data / "eval_lists/v1", out)
        elif args.mode == "baseline":
            result = manifest_baseline(args.data, args.manifest or args.data / "eval_lists/v1")
        else:
            result = evaluate(
                args.data,
                args.manifest or args.data / "eval_lists/v1",
                args.scores or base / "scoring/scores.parquet",
                out,
            )
    result["usage"] = scope.report()
    (out / (args.mode + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.mode == "evaluate":
        print(
            pl.DataFrame(result["headline"]).select(
                "arm", "weight", "rr", "over_incumbent", "over_shipped_insert"
            )
        )
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
