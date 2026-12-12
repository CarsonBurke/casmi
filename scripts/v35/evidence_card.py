"""Compact development evidence from published aggregate reports only.

Run python -m scripts.v35.evidence_card for the signed 37110 menu. Supply
--extension PATH SHA256 only for a newly issued cumulative V35 judge summary.
The digest must be the publisher's. No raw tapes, fits or grading are involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path("data/tmp")
REPORTS = {
    "37110": (
        "v34_slate_judge_20261211/domains.json",
        "a9fda4e9e0a427fe41f3eca1106e00b34359aae451f0fc8073501b3fb8a10eeb",
    ),
    "37166": (
        "v34_slate_contract_20261211/bounds.json",
        "32385f229bb40fe7ea4e4ec7c294be9acaab84fd3a4545a72db7022f42266ae6",
    ),
    "37168": (
        "board_rank_transport_20261211/report.json",
        "10979e1b90550ac4369b27236d1444d1711809357a16d5c59e0cf821681a06d6",
    ),
    "37221": (
        "v35_difficulty_20261211/report.json",
        "1bf92d3b9ef797b61a3b5cedcdf9011f95e06bdecd8925dcaa5020540a825303",
    ),
}
FAMILY = Path("docs/experiments/2026-12-11_v34_family-leverage.md")
FAMILY_SHA = "3efaa2545aa6ca014da41039381a470fbc6f30f5adf04e282203265f726eedde"
POOL, RAW, CONDITIONAL = "combined_domains/pool", "model_domains/raw", "model_domains/conditional"
PRIMARY = ((POOL, "direct"), (CONDITIONAL, RAW), (CONDITIONAL, "direct"))
NEURAL = tuple(
    ("v35_domains/full", c)
    for c in (RAW, CONDITIONAL, "v35_domains/unary", "nomination_domains/nomd_complete", "direct")
)
CELLS = (
    "v13_C1C2",
    "c3",
    "strict/complete",
    "strict/complete_supported",
    "strict/partial",
    "enveda-np-examples/c3",
    "enveda-180/c3",
    "pub",
    "instrument/timstof",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate summary field")
    return result


def read(path, sha):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, f"unverified summary {path}")
    report = json.loads(raw, object_pairs_hook=_unique)
    require(report["allow_promotion"] is False, "expected a development report")
    return report


def power(se, critical):
    """Planning approximation for this exact comparison and its own simultaneous cutoff."""
    require(math.isfinite(se) and se >= 0 and math.isfinite(critical) and critical > 0, "invalid uncertainty")
    if se == 0:
        return None
    normal = NormalDist()
    return {
        "mde80": (critical + normal.inv_cdf(0.8)) * se,
        "power_for_plus_01": normal.cdf(0.01 / se - critical),
    }


def comparison(judge, trial, control, placement="strict/all"):
    """Use the intervention's own reference and surface, never a best available baseline."""
    a, b = f"{placement}/{trial}", f"{placement}/{control}" if "/" in control else control
    pair = a + " - " + b
    p = judge["paired"]
    row = p["contrasts"][pair]
    exact = row["exact"]
    score, reference = (p["scores"]["exact"][x] for x in (a, b))
    delta = exact["delta"]
    require(
        abs(score - reference - delta) < 1e-10
        and abs(0.85 * row["v13_C1C2"]["delta"] + 0.15 * row["c3"]["delta"] - delta) < 1e-10,
        "inconsistent exact contrast",
    )
    half = p["critical"] * exact["paired_se"]
    lower, upper = exact["simultaneous95"]
    require(
        abs(lower - (delta - half)) < 1e-10 and abs(upper - (delta + half)) < 1e-10,
        "incorrect simultaneous interval",
    )
    return pair, score, reference, row


def contrast(judge, trial, control):
    name, score, reference, row = comparison(judge, trial, control)
    p = judge["paired"]
    exact = row["exact"]
    low, high = exact["simultaneous95"]
    direction = "positive" if low > 0 else "negative" if high < 0 else "unresolved"
    diagnostics = {cell: row[cell]["delta"] for cell in CELLS}
    for placement in ("strict/same_formula", "technical/all"):
        other = comparison(judge, trial, control, placement)[-1]
        diagnostics[placement] = other["exact"]["delta"]
    diagnostics["masked_39"] = 0.61 * diagnostics["v13_C1C2"] + 0.39 * diagnostics["c3"]
    reverse = [label for label, value in diagnostics.items() if value * exact["delta"] < -1e-14]
    gross = p.get("gross", {}).get(name)
    # The 37110 schema reported gross movement only versus the actual slot
    # surface. Never substitute gain vs Direct for gain vs physical raw.
    summary = judge["summary"]["strict/all/" + trial]
    if gross is None and summary["control"] == control:
        gross = summary["vs_control"]
    if gross is not None:
        require(
            abs(gross["gross_gain"] - gross["gross_loss"] - exact["delta"]) < 1e-10
            and abs(gross["net"] - exact["delta"]) < 1e-10,
            "wrong gross reference",
        )
    plan = power(exact["paired_se"], p["critical"])
    cautions = []
    if direction == "unresolved":
        cautions.append("simultaneous_interval_includes_zero")
    if reverse:
        cautions.append("point_sign_changes_across_scopes")
    if gross is None:
        cautions.append("matched_gross_changes_unreported")
    if plan is None or plan["mde80"] > 0.01:
        cautions.append("cannot_establish_80pct_power_for_01")
    if (trial, control) != (POOL, "direct"):
        cautions.append("family_deletion_sensitivity_unreported")
    return {
        "contrast": name,
        "trial": score,
        "reference": reference,
        "exact": exact,
        "simultaneous_direction": direction,
        "gross": gross,
        "diagnostic_deltas": diagnostics,
        "opposite_point_sign": reverse,
        "planning": plan,
        "cautions": cautions,
    }


def verify_extension(previous, judge):
    """Require a cumulative expansion preserving the complete signed earlier read."""
    for key in ("projection", "slots", "prior", "ancestry", "atlas", "coverage", "metric", "fallback"):
        require(previous[key] == judge[key], f"changed {key}")
    receipts = judge["receipts"]
    require(
        previous["receipts"].items() <= receipts.items()
        and {"v35_domains", "nomination_domains"} <= receipts.keys(),
        "missing or changed arm receipts",
    )
    old, new = previous["paired"], judge["paired"]
    require(
        all(old[k] == new[k] for k in ("draws", "counts", "n_families"))
        and old["contrasts"].keys() < new["contrasts"].keys()
        and new["critical"] >= old["critical"] - 1e-10,
        "noncumulative comparison family",
    )
    for name, row in old["contrasts"].items():
        current = new["contrasts"][name]["exact"]
        require(
            all(current[key] == row["exact"][key] for key in ("delta", "ci95", "paired_se")),
            "previous exact comparison changed",
        )


def shift(difficulty, history):
    require(difficulty["label_free"] is True, "expected a label-free difficulty read")
    stats = {}
    for key in ("local", "panel"):
        block = difficulty[key]
        stats[key] = {
            "scans": block["summary"]["n"],
            "median_gap": block["summary"]["q10_50_90"]["gap"][1],
            "ambiguous_keep_leader_plus_three": block["summary"]["leader_kept_four"],
            "accepted_scans": block["coverage"]["accepted"]["count"],
        }
    read = history["aggregate"]["historical_excluding_anchors"]["both_half"]
    return {
        "difficulty_37221": stats,
        "difficulty_unit": "Scans. The local role requires at least four alternatives. No accuracy claim.",
        "support_matched_ambiguity_gap": difficulty["panel"]["matches"]["with_peak_support"][
            "delta_keep_four"
        ],
        "historical_37168": {k: read[k] for k in ("n", "identified", "wrong_public")},
        "historical_scope": "Two historical rank anchors plus half entry. No measured transfer for these arms.",
    }


def build(reports, extension=None):
    base, context, history, difficulty = (reports[key] for key in REPORTS)
    require(
        difficulty["inputs"]["projection"] == base["projection"]
        and all(context[key] == base[key] for key in ("projection", "prior", "ancestry"))
        and all(context["corrected"][k] == base["receipts"][k + "_domains"] for k in ("combined", "model")),
        "different historical roster or evidence",
    )
    if extension is not None:
        verify_extension(base, extension)
    judge = base if extension is None else extension
    p = judge["paired"]
    counts = p["counts"]
    require(
        len(base["paired"]["contrasts"]) == 776
        and p["n_families"] == 581
        and p["draws"] == 8192
        and counts["all"] == {"n": 845, "families": 581}
        and counts["v13_C1C2"]["n"] == 607
        and counts["c3"]["n"] == 238
        and all(counts[k]["families"] >= 20 for k in CELLS),
        "incomplete reference panel",
    )
    prior = {
        "unchanged": comparison(judge, POOL, "direct")[-1]["exact"]["delta"],
        "cleared": comparison(judge, "combined_domains/clear_pool", "direct_clear")[-1]["exact"]["delta"],
        "library": comparison(judge, "combined_domains/library_pool", "direct_library")[-1]["exact"]["delta"],
    }
    reasons = [
        "reused_development_roster",
        "strict_limits_slot_movement_but_partial_slates_retain_exposed_context",
        "no_independent_training_and_selection_exposure_certificate",
        "local_and_panel_difficulty_differ",
        "historical_rank_transport_forced_wrong_signs",
        "no_matched_blind_or_serving_confirmation",
    ]
    if min(prior.values()) < 0 < max(prior.values()):
        reasons.append("pool_sign_changes_with_prior")
    return {
        "schema": "casmi.evidence.slate.v1",
        "allow_promotion": False,
        "independent_effect_established": False,
        "refuse_transfer_reasons": reasons,
        "scope": judge["scope"],
        "metric": judge["metric"],
        "controls": {
            k: p["scores"]["exact"][k] for k in ("direct", "direct_clear", "direct_library", "v32", "writer")
        },
        "strict_coverage": judge["coverage"]["strict"],
        "counts": {k: counts[k] for k in ("all", *CELLS)},
        "family": {
            "draws": p["draws"],
            "simultaneous_contrasts": len(p["contrasts"]),
            "critical": p["critical"],
            "effective_weight_count": 72.67,
            "largest_weight": 0.1045,
            "pool_vs_direct_delete_one_range": [-0.016489, -0.012480],
            "scope": "Weight concentration only. Deletion range is for the corrected pool alone.",
        },
        "pool_context_bound_37166": context["corrected"]["bounds"]["pool_both/all"]["weighted"],
        "pool_matched_prior_deltas": prior,
        "transport": shift(difficulty, history),
        "interpretation": "Only exact intervals are simultaneous. Diagnostic signs are point estimates. Power uses a fixed-SE normal approximation under the current maximum statistic.",
        "comparisons": [
            contrast(judge, *item) for item in (PRIMARY if extension is None else PRIMARY + NEURAL)
        ],
        "lineage": {
            k: judge[k] for k in ("projection", "slots", "ancestry", "prior", "atlas", "receipts", "source")
        },
    }


def card(extension=None):
    sources = {job: {"file": str(ROOT / name), "sha256": sha} for job, (name, sha) in REPORTS.items()}
    reports = {job: read(s["file"], s["sha256"]) for job, s in sources.items()}
    require(hashlib.sha256(FAMILY.read_bytes()[:5297]).hexdigest() == FAMILY_SHA, "changed family disclosure")
    sources["family"] = {"file": str(FAMILY), "prefix_bytes": 5297, "sha256": FAMILY_SHA}
    extra = None
    if extension:
        path, sha = extension
        extra = read(path, sha)
        sources["extension"] = {"file": str(path), "sha256": sha}
    return {**build(reports, extra), "sources": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", nargs=2, metavar=("SUMMARY", "SHA256"))
    args = parser.parse_args()
    print(json.dumps(card(args.extension), indent=2, allow_nan=False))
