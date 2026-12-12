"""Grade-free v13 feature diagnostics for cached serving paths. Run via cpujob."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.absent import slotfill
from casmi.eval.replay import require
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import release_features_inputs as inputs
from scripts.discovery.v13_weights import TERMS, release_features

OUT = Path("data/tmp/release_features_20261211")
LABEL = ("inc_slot1_hyp", "inc_rank_adv", "h1_m_level")
EVIDENCE = (
    "q",
    "prior",
    "a",
    "f0",
    "s",
    "s2",
    "sampled",
    "w_rank",
    "e2e_score",
    "e2e_tta_score",
    "e2e_v2_score",
    "tc_rag",
    "tc_tta_rag",
    "tc_v3_norag",
    "fwd45_tta_ll",
    "fwd5_lce_bilat",
    "fwd6_lce_bilat",
    "e2e_p_absent",
)


def distribution(values):
    x = np.asarray(values)
    require(np.isfinite(x).all(), "invalid observed feature")
    if not x.size:
        return {"n": 0}
    return dict(n=len(x), mean=float(x.mean()), p10_50_90=np.quantile(x, [0.1, 0.5, 0.9]).tolist())


def index(ids, qid):
    i = np.searchsorted(ids, qid)
    require(
        np.all(np.diff(ids) > 0) and (i < len(ids)).all() and np.array_equal(ids[i], qid), "foreign owner"
    )
    return i


def highest(n, ix, v):
    out = np.full(n, -np.inf)
    np.maximum.at(out, ix, v)
    return out


def layout(ids, slots):
    """Read the first source slots within the common 500-position window."""
    rel = slots["release"].to_numpy()
    require(
        np.isfinite(rel).all() and (rel < 0).all() and slots["member"].null_count() == 0, "invalid layout"
    )
    owner = index(ids, slots["qid"].to_numpy())
    member = slots["member"].to_numpy()
    m, h = [highest(len(ids), owner[k], rel[k]) for k in (member, ~member)]
    two = (m >= -500) & (h >= -500)
    features = release_features(m[two], h[two])
    note = dict(
        owners=len(ids),
        empty=int((~np.isfinite(np.maximum(m, h))).sum()),
        both_through_500=int(two.sum()),
        member_first=int((m[two] > h[two]).sum()),
        hypothesis_first=int(features[:, 0].sum()),
        best_slot_advantage=distribution(features[:, 1]),
    )
    return note, features[:, 1]


def coverage(slots, leaders=None):
    """Count finite inputs per candidate path. Unrecorded columns stay unobserved."""
    h = ~slots["member"].to_numpy()
    w = slots["written"].to_numpy()
    require(not (w & ~h).any(), "written member")
    take = {"member": ~h, "listed_hypothesis": h & ~w, "write": w}
    if leaders is not None:
        take.update({k + "_leader": mask & leaders for k, mask in take.items()})
    masks = {k: np.isfinite(slots[k].to_numpy()) for k in EVIDENCE if k in slots.columns}
    return {
        k: {"rows": int(mask.sum()), "finite": {name: int((mask & obs).sum()) for name, obs in masks.items()}}
        for k, mask in take.items()
    }


def limits(ids, slots, arm1, sf):
    """Outer bounds for v13's reranked leaders, conditional only on complete Stage A slots."""
    require(
        arm1.centered_hyp_phys
        and not arm1.score_written_hyp_phys
        and not arm1.null_safe_f0
        and not arm1.hyp_specuni_weight
        and not arm1.hyp_fh_weight,
        "unbounded hypothesis terms",
    )
    raw = slots.select(sorted(slotfill.RAW))
    f = slotfill.features(raw.with_columns(f0=pl.when(pl.col("f0").is_finite()).then("f0")))
    n = len(ids)
    ix = index(ids, f["qid"].to_numpy())
    h = f["hyp"].to_numpy()
    m1 = highest(n, ix[~h], f["release"].to_numpy()[~h])
    frame = f.filter("hyp")
    base = slotfill.score(frame, sf)
    for column, weight in (("f0_gap", arm1.hyp_f0_extra), ("f0_rank", arm1.hyp_f0_rank_extra)):
        base += weight * frame[column].fill_null(0.0).to_numpy()
    radius = 3.5 * abs(arm1.hyp_phys_weight) * (~frame["written"].to_numpy())
    j = ix[h]
    lo, hi = highest(n, j, base - radius), highest(n, j, base + radius)
    keep = base + radius >= lo[j] - 1e-10
    rel = frame["release"].to_numpy()[keep]
    latest, earliest = -highest(n, j[keep], -rel), highest(n, j[keep], rel)
    both = np.isfinite(lo) & np.isfinite(m1)
    ends = []
    for level, r in ((lo, latest), (hi, earliest)):
        ends.append(np.column_stack([release_features(m1[both], r[both]), (level[both] / 3).clip(-3, 3)]))
    lower, upper = ends
    note = {
        "two_sided": int(both.sum()),
        "possible_winners": distribution(np.bincount(j[keep], minlength=n)[both]),
    }
    writes = frame["written"].to_numpy()
    for path, mask in [("write", writes), ("listed_hypothesis", ~writes)]:
        note[path + "_possible"] = int((np.bincount(j[keep & mask], minlength=n)[both] > 0).sum())
    for col, key in enumerate(LABEL):
        note[key] = {
            "lower": distribution(lower[:, col]),
            "upper": distribution(upper[:, col]),
            "identified": int(np.isclose(lower[:, col], upper[:, col], rtol=0, atol=1e-10).sum()),
        }
    return note, both, lower, upper


def verify_scores(arr, arm, saved):
    """Recover all archived log scores from the production feature matrix and the two top-k normalizers."""
    owner = index(arr["q_abs"]["qid"].to_numpy(), arr["qid"])
    h = arr["hyp"]
    group = 2 * owner + h
    raw = np.where(h, arm.tau_h, arm.tau_m) * arr["gap_ch"] - np.where(h, arm.gamma_h, arm.gamma_m) * np.log(
        arr["rank_ch"]
    )
    head = arr["rank_ch"] <= arm.channel_norm_k
    norm = np.bincount(group[head], weights=np.exp(raw[head]))
    odds = arr["X_pi"] @ np.asarray(arm.pi_weights) + arm.pi_bias
    p = np.clip(expit(odds), 1e-6, 1 - 1e-6)
    score = raw - np.log(norm[group]) + np.where(h, np.log(p), np.log1p(-p))
    require(saved.shape == score.shape, "different score rows")
    error = float(np.abs(saved - score).max())
    require(error < 1e-8, f"unreconciled score trace {error}")
    return error


def diagnose(ids, slots, scores, m, arm, saved):
    """Separate missing observations, structural ineligibility, and genuine zero values."""
    require(
        arm.pi_feature_names == TERMS[1:]
        and arm.e2e_only_p_absent
        and not arm.first_non_null_p_absent
        and not arm.use_post_slotfill_h1_rel,
        "different Arm2 control",
    )
    arr = arm.channel_arrays(slots, scores, m)
    err = verify_scores(arr, arm, saved)
    both_leaders = arr["rank_ch"] == 1
    owner = index(ids, arr["qid"])
    members = ~arr["hyp"]
    has_m = np.bincount(owner[members], minlength=len(ids)) > 0
    has_h = np.bincount(owner[~members], minlength=len(ids)) > 0
    both = has_m & has_h
    leaders = both_leaders & both[owner]
    route = np.zeros(len(ids), bool)
    winning_h = leaders & ~members
    route[owner[winning_h]] = slots["written"].to_numpy()[winning_h]
    q = arr["q_abs"]
    q = q.filter(pl.Series(both[index(ids, q["qid"].to_numpy())]))
    require(np.array_equal(q["qid"].to_numpy(), ids[both]), "missing source decision")
    x = q.select(arm.pi_feature_names).to_numpy()
    raw = [
        ("h1_rel", "m1_rel"),
        ("h1_rel", "m1_rel"),
        ("h1_f0", "m1_f0"),
        ("m1_e2e_abs",),
        ("m1_s2", "m2_s2"),
        ("h1_m",),
    ]
    present = np.column_stack([np.isfinite(q.select(cols).to_numpy()).all(1) for cols in raw])
    alternatives = np.bincount(
        owner[members & np.isfinite(slots["e2e_p_absent"].to_numpy())], minlength=len(ids)
    )
    summary = dict(
        owners=len(ids),
        slots=len(slots),
        empty=int((~has_m & ~has_h).sum()),
        only_member=int((has_m & ~has_h).sum()),
        only_hypothesis=int((~has_m & has_h).sum()),
        both=int(both.sum()),
        max_score_error=err,
        coverage=coverage(slots, leaders),
        missing_leader_other_member_covered=int(((alternatives[both] > 0) & ~present[:, 3]).sum()),
    )
    paths = {"both": np.ones(len(x), bool), "write": route[both], "listed_hypothesis": ~route[both]}
    summary["paths"] = {}
    for name, take in paths.items():
        features = {}
        for j, term in enumerate(arm.pi_feature_names):
            observed = take & present[:, j]
            missing = take & ~present[:, j]
            features[term] = dict(
                observed=distribution(x[observed, j]),
                fallback=distribution(x[missing, j]),
                observed_zero=int((observed & (x[:, j] == 0)).sum()),
                contribution=distribution(x[take, j] * arm.pi_weights[j]),
            )
        summary["paths"][name] = dict(
            n=int(take.sum()),
            features=features,
            pi=distribution(expit(arm.pi_bias + x[take] @ np.asarray(arm.pi_weights))),
            rank_at_limit=int((np.abs(x[take, 1]) == 3).sum()),
            level_at_limit=int((np.abs(x[take, -1]) == 3).sum()),
        )
    return summary, both, x, paths, present


def full_trace(loader, bundle, sf):
    ids, slots, saved = loader()
    earlier, gap = layout(ids, slots)
    arm1 = bundle.arm1_within_formula
    bounds, eligible, lo, hi = limits(ids, slots, arm1, sf)
    mod, score, m, _ = arm1.apply_to_slots(slots, sf)
    del slots
    summary, both, x, paths, observed = diagnose(ids, mod, score, m, bundle.arm2_cross_channel, saved)
    selected = x[:, [0, 1, -1]]
    require(
        np.array_equal(eligible, both) and (lo - 1e-9 <= selected).all() and (selected <= hi + 1e-9).all(),
        "leader outside conditional bounds",
    )
    summary.update(layout=earlier, bounds=bounds)
    return (
        summary,
        gap,
        {
            name: {term: x[take & observed[:, j], j] for j, term in enumerate(TERMS[1:])}
            for name, take in paths.items()
        },
    )


def drift(reference, lower, upper=None):
    """Descriptive mean and empirical CDF differences, allowing interval-censored inputs."""
    if not len(lower) or not len(reference):
        return None
    counts = dict(reference_n=len(reference), observed_n=len(lower))
    hi = lower if upper is None else upper
    require(lower.shape == hi.shape and (lower <= hi).all(), "inverted interval")
    grid = np.unique(np.concatenate([reference, lower, hi]))

    def cdf(x):
        return np.searchsorted(np.sort(x), grid, side="right") / len(x)

    ref = cdf(reference)
    above, below = cdf(lower) - ref, ref - cdf(hi)
    ks_max = float(np.maximum(above, below).max())
    delta = float(lower.mean() - reference.mean())
    if upper is None:
        return dict(**counts, delta=delta, ks=ks_max)
    return dict(
        **counts,
        delta_bounds=[delta, float(hi.mean() - reference.mean())],
        ks_bounds=[float(np.maximum(-above, -below).max()), ks_max],
    )


def run():
    bundle, sf = inputs.models()
    ids, slots, visible = inputs.visible()
    visible["layout"], vg = layout(ids, slots)
    ids, slots, tiered = inputs.tiered()
    tiered["layout"], tg = layout(ids, slots)
    tiered["coverage_by_source"] = coverage(slots)
    tiered["bounds"], _, lo, hi = limits(ids, slots, bundle.arm1_within_formula, sf)
    del slots
    live, hg, hx = full_trace(inputs.live, bundle, sf)
    offline, wg, wx = full_trace(inputs.offline, bundle, sf)
    result = {
        "selection_eligible": False,
        "visible_v8_stage_a": visible,
        "visible_40_older_stage_a": tiered,
        "h1_8_v13_live": live,
        "w1_845_v13_raw_window": offline,
        "layout_vs_w1": {k: drift(wg, v) for k, v in (("visible_v8", vg), ("tiered", tg), ("h1", hg))},
        "conditional_visible_40_vs_w1": {
            term: drift(wx["both"][term], lo[:, j], hi[:, j]) for j, term in enumerate(LABEL)
        },
        "observed_h1_vs_w1": {p: {k: drift(wx[p][k], v) for k, v in hx[p].items()} for p in hx},
        "pins": {str(k): v for k, v in inputs.PINS.items()},
        "shards": inputs.SHARDS,
        "code": {
            k: file_digest(Path(k))["sha256"]
            for k in (
                "scripts/discovery/release/release_features.py",
                "scripts/discovery/release/release_features_inputs.py",
                "scripts/discovery/v13/v13_weights.py",
                "scripts/discovery/v13/v13_weights_replay.py",
                "scripts/v8_release/serve_v8_on_v7fix.py",
                "src/casmi/models/absent/slotfill.py",
                "src/casmi/pipeline/v8_unify/decision.py",
                "src/casmi/pipeline/v8_unify/replay.py",
            )
        },
        "usage": process(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.json"
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(path, file_digest(path), result["usage"])


if __name__ == "__main__":
    run()
