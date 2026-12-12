"""Compact development evidence from published aggregate reports only.

Run python -m scripts.v35.evidence_card for issued jobs through 37341. Supply
--extension PATH SHA256 only for a newly issued cumulative V35 judge summary.
The digest must be the publisher's. No raw tapes, fits or grading are involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import NormalDist

ROOT = Path("data/tmp")
REPORTS = {
    "37341": (
        "v34_slate_judge_20261211/hard.json",
        "735d5a45ece1e40dd1e17cc84e8f692752f16384d43d81502b13aa7659d04c00",
    ),
    "37246": (
        "v35_held_20261211/grade.json",
        "a2ff922e27e5717bbeba663b1fa9a8e1ebb8bc581fd5bc0525aa557f29b17650",
    ),
    "37249": (
        "v34_slate_judge_20261211/v35.json",
        "c0e925d64d8b022a18402d58240fa4a8e5461ea571dbc642ba4492548b3e2787",
    ),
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
# The disclosure can be appended to. Pin the reviewed section, including its numeric table.
FAMILY_PREFIX = 5297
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
    # The sealed local multiway summary predates the development-only flag.
    if sha != REPORTS["37246"][1]:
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
    for cell in CELLS:
        scores = p["scores"][cell]
        require(abs(scores[a] - scores[b] - row[cell]["delta"]) < 1e-10, f"wrong {cell} contrast")
    lo, hi = exact["ci95"]
    require(-1 <= lo <= hi <= 1 and exact["paired_se"] >= 0, "invalid exact uncertainty")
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
    require(judge["allow_promotion"] is False, "unexpected release authority")
    for key in (
        "projection",
        "slots",
        "prior",
        "ancestry",
        "atlas",
        "coverage",
        "metric",
        "fallback",
        "scope",
    ):
        require(previous[key] == judge[key], f"changed {key}")
    receipts = judge["receipts"]
    require(
        previous["receipts"].items() <= receipts.items()
        and all(re.fullmatch("[0-9a-f]{64}", sha) for sha in receipts.values())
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
    for cell, scores in old["scores"].items():
        require(scores.items() <= new["scores"][cell].items(), "previous scores changed")
    require(
        all(judge["summary"].get(k) == r for k, r in previous["summary"].items())
        and all(new["gross"].get(k) == r for k, r in old.get("gross", {}).items()),
        "previous arm disclosures changed",
    )
    for name, row in old["contrasts"].items():
        current = new["contrasts"][name]
        require(
            all(current["exact"][key] == row["exact"][key] for key in ("delta", "ci95", "paired_se")),
            "previous exact comparison changed",
        )
        require(
            all(current.get(k) == r for k, r in row.items() if k != "exact"),
            "previous diagnostic changed",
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
    matched = difficulty["panel"]["matches"]["with_peak_support"]
    return {
        "difficulty_37221": stats,
        "difficulty_unit": "Scans with at least four candidates. Ambiguity means a top gap ≤1 nat after keeping the leader and three uniform rivals. No accuracy claim.",
        "support_matched": {
            "panel_scans": matched["n"],
            "distinct_fit_scans": matched["unique"],
            "max_fit_reuse": matched["max_reuse"],
            "panel_ambiguity": matched["target"]["leader_kept_four"],
            "fit_ambiguity": matched["reference"]["leader_kept_four"],
            "ambiguity_gap": matched["delta_keep_four"],
        },
        "historical_37168": {k: read[k] for k in ("n", "identified", "wrong_public")},
        "historical_scope": "Two historical rank anchors plus half entry. No measured transfer for these arms.",
    }


def local_controls(local):
    require(local["checks"] == 96 and local["uniform"] is True, "unnormalized local grid")
    multi = local["cells"]["multi"]
    require(multi["queries"] == 2998, "wrong local population")
    return {
        "scope": "Uniform inference, local scan choices. Separate from Direct owner RR25.",
        "fit": local["fit"],
        "scores_receipt": local["scores"],
        "scans": multi["queries"],
        "components": multi["components"],
        "full_rr": multi["scores"]["full"]["rr"],
        "full_minus_rr_delta_lower_upper": {
            k: multi["full_minus"][k]["rr"] for k in ("raw_uniform", "complete_uniform", "unary")
        },
        "copy_excluded_full_minus_complete": local["cells"]["clean_multi"]["full_minus"]["complete_uniform"][
            "rr"
        ],
    }


def new_comparisons(previous, extension):
    verify_extension(previous, extension)
    prefix = "strict/all/"
    extra = extension["paired"]["contrasts"].keys() - previous["paired"]["contrasts"].keys()
    items = []
    for label in sorted(extra):
        if label.startswith(prefix):
            a, b = label.split(" - ")
            require(b.startswith(prefix) or "/" not in b, "incompatible role comparison")
            trial, control = a.removeprefix(prefix), b.removeprefix(prefix)
            for arm in (trial, control):
                if "/" in arm:
                    require(arm.split("/")[0] in extension["receipts"], "unbound arm")
            items.append((trial, control))
    require(items, "no new strict comparisons")
    # The issuer repeats each pair over four eligibility rules and two formula
    # policies. Missing any placement would selectively reduce multiplicity.
    expected = {
        f"{scope}/{policy}/{trial} - " + (f"{scope}/{policy}/{control}" if "/" in control else control)
        for scope in ("technical", "strict", "skeleton", "unseen_formula")
        for policy in ("all", "same_formula")
        for trial, control in items
    }
    require(extra == expected, "incomplete placement menu")
    return tuple(items)


def build(reports, extension=None):
    base, context, history, difficulty = (reports[key] for key in ("37110", "37166", "37168", "37221"))
    neural, current = reports["37249"], reports["37341"]
    require(
        difficulty["inputs"]["projection"] == base["projection"]
        and all(context[key] == base[key] for key in ("projection", "prior", "ancestry"))
        and all(context["corrected"][k] == base["receipts"][k + "_domains"] for k in ("combined", "model")),
        "different historical roster or evidence",
    )
    verify_extension(base, neural)
    require(len(neural["paired"]["contrasts"]) == 1080, "incomplete cumulative V35 menu")
    require(len(current["paired"]["contrasts"]) == 1256, "incomplete cumulative hard menu")
    menu = PRIMARY + NEURAL + new_comparisons(neural, current)
    if extension is not None:
        menu += new_comparisons(current, extension)
    judge = current if extension is None else extension
    p = judge["paired"]
    counts = p["counts"]
    coverage = judge["coverage"]["strict"]
    require(
        len(base["paired"]["contrasts"]) == 776
        and p["n_families"] == 581
        and p["draws"] == 8192
        and counts["all"] == {"n": 845, "families": 581}
        and counts["v13_C1C2"]["n"] == 607
        and counts["c3"]["n"] == 238
        and counts["strict/complete"]["n"] == coverage["complete"] == 247
        and counts["strict/partial"]["n"] == coverage["partial"] == 132
        and coverage["no_slots"] == 466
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
    comparisons = [contrast(judge, *item) for item in menu]
    if any(c["opposite_point_sign"] for c in comparisons):
        reasons.append("point_sign_changes_across_scopes")
    return {
        "schema": "casmi.evidence.slate.v1",
        "allow_promotion": False,
        "allow_checkpoint_selection": False,
        "independent_effect_established": False,
        "refuse_transfer_reasons": reasons,
        "scope": judge["scope"],
        "power_design": "docs/experiments/2026-12-11_board_panel-power.md",
        "metric": judge["metric"],
        "controls": {
            k: p["scores"]["exact"][k] for k in ("direct", "direct_clear", "direct_library", "v32", "writer")
        },
        "strict_coverage": coverage,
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
        "local_37246": local_controls(reports["37246"]),
        "transport": shift(difficulty, history),
        "interpretation": "Only simultaneous95 adjusts for the exact contrasts in this report. Diagnostic signs are point estimates. Power uses a fixed-SE normal approximation under the reported maximum statistic.",
        "comparisons": comparisons,
        "lineage": {
            k: judge[k] for k in ("projection", "slots", "ancestry", "prior", "atlas", "receipts", "source")
        },
    }


def card(extension=None):
    sources = {job: {"file": str(ROOT / name), "sha256": sha} for job, (name, sha) in REPORTS.items()}
    reports = {job: read(s["file"], s["sha256"]) for job, s in sources.items()}
    disclosure = FAMILY.read_bytes()[:FAMILY_PREFIX]
    require(hashlib.sha256(disclosure).hexdigest() == FAMILY_SHA, "changed family disclosure")
    sources["family"] = {"file": str(FAMILY), "prefix_bytes": FAMILY_PREFIX, "sha256": FAMILY_SHA}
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
