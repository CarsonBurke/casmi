"""Historical diagnostic for the signed W1 replay and archived public releases.

This operator reads only the aggregate JSONs named below. It cannot grade new
policies, attest upstream row custody or estimate a prospective score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

# Byte digests from discovery_system-{grade,policy,assembly}, board_loss-atlas
# (render_atlas), casmi.eval.transfer and board_paired-forecast. No "latest".
POLICY = "dee0fa4d0497753febba4977177fad46e74d021b06cc0f2c07aee16ab0423ef9"
ASSEMBLY = "discovery_system_assembly_20261211"
REPORTS = {
    "grade": (
        f"discovery_system_grade_20261211/grade_{POLICY}.json",
        "a735770f14e9cef327608cc9a678dc3a77e29fc15755be71862bbaa020d7d9ad",
    ),
    "policy": ("discovery_system_policy_20261211/receipt.json", POLICY),
    "release": (
        f"{ASSEMBLY}/release.json",
        "68b5762e02c85503edff835e8d1e3839ea097fdc81300be49907f4ea7c65b5d9",
    ),
    "scores": (f"{ASSEMBLY}/scores.json", "75028e07719613e1c9baeea9443eb10b45df7ddd32978143662b89960d8554a5"),
    "graph": (f"{ASSEMBLY}/graph.json", "49fd2b7ca46a5c988cc072d5895007356bcd00bd87f75baa6e13c1e6ec5d3813"),
    "fit": (f"{ASSEMBLY}/fit.json", "97abafa2c4f6d92555ffa37b9c3b5a9f33afe86d6178e7a1eebf2d08fdc51c6c"),
    "atlas": (
        "loss_atlas_20261211/report_slices.json",
        "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9",
    ),
    "table": (
        "t235_board_transfer_20261211/table.json",
        "08df42f6d8a994464b3468d90d9a67e2a6e449f4d6c8e4d15d5062dc89428441",
    ),
    "forecast": (
        "paired_forecast_20261211/report.json",
        "6fa2001f051ffb1c30263cf5bdd72a0a4d4f9edb54acaaa1163acfa63a8c2c4b",
    ),
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate receipt fields")
    return result


def _number(token: str) -> float:
    number = float(token)
    require(math.isfinite(number), "nonfinite receipt number")
    return number


def read_report(path: Path, pin: str) -> dict:
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, f"changed historical report {path.name}")
    report = json.loads(raw, object_pairs_hook=_unique, parse_float=_number, parse_constant=_number)
    require(type(report) is dict and report.get("allow_promotion", False) is False, "unsafe report scope")
    return report


def same(*items) -> None:
    require(all(type(x) is type(items[0]) and x == items[0] for x in items), "mixed historical receipts")


def close(*values: float) -> None:
    require(all(type(x) in (int, float) and abs(x - values[0]) < 1e-11 for x in values), "inconsistent RR")


def bindings(r: dict) -> None:
    """Verify joins available in the JSONs, without following any embedded paths."""
    same(set(r), set(REPORTS))
    for name, doc in r.items():
        if name != "table":
            same(doc["allow_promotion"], False)
    g, p, a = r["grade"], r["policy"], r["release"]
    s, graph, fit = r["scores"], r["graph"], r["fit"]
    same(g["receipt"], REPORTS["policy"][1])
    same(g["policy"], p["predictions"])
    same(g["primary"], " - ".join(p["primary"]), "mixture - direct")
    same(g["companion"], "mixture_library - direct_library")
    same(g["arms"], p["arms"], list(g["assembly"]["coverage"]))
    same(g["assembly"]["receipt"], p["assembly"], REPORTS["release"][1])
    same(g["assembly"]["file"], p["binding"]["sha256"])
    same(p["assembly_file"], "top25")
    same(p["binding"], a["outputs"]["top25.parquet"])
    same(a["scores"], REPORTS["scores"][1])
    same(a["graph"], s["graph"], REPORTS["graph"][1])
    same(a["fit"], s["fit"], graph["fit"], REPORTS["fit"][1])
    for field in ("query", "masks"):
        same(p[field], a[field], s[field], graph[field], fit[field])
    same(p["order_sha256"], a["order_sha256"], s["order_sha256"], graph["order_sha256"])
    for field in ("owners", "roles", "role_weights", "coefficient", "denominator"):
        same(a[field], s[field])
    for field in ("slots", "prior"):
        same(g["roster"][field], p[field])
    inputs = r["atlas"]["inputs"]
    same(g["roster"]["anchors"], inputs["archive"])
    same(g["roster"]["choice"], inputs["choice"])
    same(r["forecast"]["source_sha256"]["tmp/" + REPORTS["table"][0]], REPORTS["table"][1])
    same(r["forecast"]["n_owners"], a["owners"], r["atlas"]["views"]["exact"]["n"], 845)


def mask_scope(fit: dict, owners: int) -> dict:
    history, queries = fit["historical"], fit["queries"]
    same(len(history), len(queries), len(fit["eligible"]))
    same(sum(queries), owners)
    require(all(type(n) is int and n > 0 for n in queries), "invalid mask totals")
    require(all(type(h) is int and -1 <= h < fit["verified"] for h in history), "invalid mask index")
    fresh = {str(i): queries[i] for i, h in enumerate(history) if h == -1}
    same(set(fresh), set(fit["unseen"]))
    return dict(
        replayed_fits=fit["verified"],
        masks=len(history),
        new_masks=len(fresh),
        owners_on_new_masks=sum(fresh.values()),
        owners_on_reused_masks=owners - sum(fresh.values()),
    )


def contrast(row: dict, n: int, retained: int, union: int) -> dict:
    """Attribute RR to support transitions and reordering on the identical owner set."""
    c = row
    counts = (
        "hits",
        "misses",
        "baseline_misses",
        "wins",
        "losses",
        "both_hit",
        "both_miss",
        "new_hits",
        "lost_hits",
        "new_from_retained",
        "new_pruned",
        "new_unproposed",
    )
    require(all(type(c[k]) is int and 0 <= c[k] <= n for k in counts), "invalid transition counts")
    same(n, c["n"], c["hits"] + c["misses"])
    same(c["hits"], c["new_hits"] + c["both_hit"])
    same(c["misses"], c["lost_hits"] + c["both_miss"])
    same(c["baseline_misses"], c["new_hits"] + c["both_miss"])
    same(c["outside_retained"], n - retained)
    same(c["outside_union"], n - union)
    same(c["new_hits"], c["new_from_retained"] + c["new_pruned"] + c["new_unproposed"])
    buckets = dict(
        retained=c["baseline_misses"] - (n - retained), pruned=union - retained, unproposed=n - union
    )
    fresh = c["new_pruned"] + c["new_unproposed"]
    require(
        0 <= c["new_from_retained"] <= buckets["retained"]
        and 0 <= c["new_pruned"] <= buckets["pruned"]
        and 0 <= c["new_unproposed"] <= buckets["unproposed"],
        "impossible support",
    )
    require(
        c["wins"] >= c["new_hits"]
        and c["losses"] >= c["lost_hits"]
        and c["wins"] + c["losses"] <= n - c["both_miss"],
        "impossible rank changes",
    )
    close(
        c["score"] - c["baseline"],
        c["delta"],
        c["gain"] - c["cost"],
        c["new_credit"] - c["lost_credit"] + c["order_credit"],
    )
    require(
        0 <= c["outside_union_credit"] <= c["outside_retained_credit"] <= c["new_credit"] + 1e-11,
        "impossible new credit",
    )
    for count, credit in (
        ("new_hits", "new_credit"),
        ("lost_hits", "lost_credit"),
        ("wins", "gain"),
        ("losses", "cost"),
    ):
        require(0 <= c[credit] <= 1 and (c[credit] > 0) == (c[count] > 0), "credit without transitions")
    require((fresh > 0) == (c["outside_retained_credit"] > 0), "credit outside support")
    return dict(
        control=c["baseline"],
        treatment=c["score"],
        delta=c["delta"],
        control_misses=buckets,
        hits=c["hits"],
        new_hits=c["new_hits"],
        new_outside_retained=fresh,
        lost_hits=c["lost_hits"],
        rank_wins=c["wins"] - c["new_hits"],
        rank_losses=c["losses"] - c["lost_hits"],
        new_credit=c["new_credit"],
        lost_credit=c["lost_credit"],
        order_credit=c["order_credit"],
    )


def replay(g: dict, atlas: dict) -> dict:
    paired, changes = g["paired"], g["changes"]
    pairs = set(changes)
    same(
        pairs,
        set(paired["contrasts"]),
        {"direct_library - direct"} | {f"{a} - {b}" for a in g["arms"][2:] for b in g["arms"][:2]},
    )
    cells = ("exact", "v13_C1C2", "c3")
    views = atlas["views"]
    n, member, masked = (views[key]["n"] for key in cells)
    same(n, member + masked)
    summaries = {}
    for label in cells:
        view = views[label]
        scores = paired["scores"][label]
        for arm, anchor in (
            ("direct", "direct"),
            ("direct_library", "transfer_direct"),
            ("v13_raw_window", "v13_raw_window"),
        ):
            close(scores[arm], view["scores"][anchor])
        direct = view["direct"]
        parts = direct["parts"]
        close(1 - scores["direct"], sum(parts.values()), direct["inside_cost"] + direct["tail_cost"])
        close(1 - direct["top25"], direct["tail_cost"])
        if label != "exact":
            same(view["n"], paired["counts"][label]["n"])
        for pair, rows in changes.items():
            treatment, control = pair.split(" - ")
            c = contrast(rows[label], view["n"], direct["retained"], view["union"])
            info = paired["contrasts"][pair][label]
            close(c["control"], scores[control])
            close(c["treatment"], scores[treatment])
            close(c["delta"], info["delta"])
            if label == "exact":
                for bound, sign in zip(info["simultaneous95"], (-1, 1), strict=True):
                    close(bound, c["delta"] + sign * paired["critical"] * info["se"])
                summaries[pair] = c | {"simultaneous95": info["simultaneous95"]}
    for arm in g["arms"]:
        scores = paired["scores"]
        close(scores["exact"][arm], 0.85 * scores["v13_C1C2"][arm] + 0.15 * scores["c3"][arm])
    parts = views["exact"]["direct"]["parts"]
    support = sum(parts[k] for k in ("missing", "filtered", "shortlist"))
    return dict(
        owners=n,
        members=member,
        masked=masked,
        families=paired["n_families"],
        contrasts=len(changes),
        support_debit=support,
        ordering_debit=sum(parts.values()) - support,
        primary=summaries[g["primary"]],
        companion=summaries[g["companion"]],
        assembly=summaries["assembly - direct"],
    )


def offers(r: dict, assembly: dict) -> dict:
    g, release, s, graph = (r[k] for k in ("grade", "release", "scores", "graph"))
    issued = g["assembly"]
    coverage = issued["coverage"]
    raw, mix = coverage["assembly"], coverage["mixture"]
    reserve = r["policy"]["reserve"]
    same(graph["requests"], graph["reused"] + graph["missing"])
    same(0, graph["unresolved"], issued["changed_rr"], coverage["direct"]["outside_retained"])
    same(
        release["rows"],
        release["owners"] * 25,
        release["slots"] + issued["nulls"],
        mix["positions"],
        coverage["direct"]["positions"],
    )
    same(release["slots"], raw["positions"] + issued["duplicates"])
    require(
        0 < reserve < 1
        and 0
        <= mix["outside_retained"]
        <= raw["outside_retained"]
        <= raw["positions"]
        <= release["slots"]
        <= s["candidates"]
        <= 100 * s["offered"],
        "invalid offer counts",
    )
    require(0 <= mix["owners_with_new_keys"] <= s["offered"] <= release["owners"], "invalid offer owners")
    shared = raw["positions"] - raw["outside_retained"]
    fresh_hits = assembly["new_outside_retained"]
    require(
        0 <= assembly["hits"] - fresh_hits <= shared and fresh_hits <= raw["outside_retained"],
        "impossible answer overlap",
    )
    fraction = mix["outside_retained"] / mix["positions"]
    return dict(
        spelling_requests=graph["requests"],
        new_cache_projections=graph["missing"],
        scored_owner_graphs=s["candidates"],
        graph_novelty_vs_direct=None,
        offered_owners=s["offered"],
        drawing_slots=release["slots"],
        aliases=issued["duplicates"],
        owner_keys=raw["positions"],
        outside_retained=raw["outside_retained"],
        shared=shared,
        outside_hits=fresh_hits,
        shared_hits=assembly["hits"] - fresh_hits,
        mixture_new_slots=mix["outside_retained"],
        mixture_slots=mix["positions"],
        owners_with_new_slots=mix["owners_with_new_keys"],
        changed_heads=mix["changed_head"],
        posterior_reserve=reserve,
        displaced_fraction=fraction,
        slot_to_mass_ratio=fraction / reserve,
        slot_share_exceeds_mass=fraction > reserve,
    )


def release_pairs(rows: list[dict]) -> dict:
    matched = right = inversions = 0
    floor, witness = 0.0, None
    for a, b in combinations(rows, 2):
        if a["public"] > b["public"]:
            a, b = b, a
        gap = b["public"] - a["public"]
        if (a["family"], a["condition"]) == (b["family"], b["condition"]):
            matched += 1
            right += int(gap * (b["local"] - a["local"]) > 0)
        # Any coordinatewise nondecreasing map must predict a >= b.
        if gap > 0 and all(x >= y for x, y in zip(a["cells"], b["cells"], strict=True)):
            inversions += 1
            if gap / 2 > floor:
                floor, witness = gap / 2, [a["name"], b["name"]]
    return dict(
        matched_pairs=matched,
        signs_agree=right,
        dominance_reversals=inversions,
        monotone_worst_error_floor=floor,
        local_dominates_public_loses=witness,
    )


def public_archive(table: dict, forecast: dict) -> dict:
    # The registry is code only. Never call history(), which would reopen the input.
    from casmi.eval.transfer import FAMILIES, registered_conditions

    conditions = registered_conditions()
    pred = forecast["predictions"]
    same(len(set(pred["names"])), len(pred["names"]), len(conditions), 22)
    rows, errors = [], []
    for name, family, condition, public, held in zip(
        pred["names"], pred["family"], pred["conditions"], pred["public"], pred["held"]["legacy"], strict=True
    ):
        same(conditions[name], condition)
        same(FAMILIES[family][name], public)
        metric = table["system_metrics"][name + ("__v13_cond_f00" if condition == "v13_cond_f00" else "")]
        rows.append(
            dict(
                name=name,
                family=family,
                condition=condition,
                public=public,
                local=metric["BoardClassMix_exact"],
                cells=[metric[k] for k in ("v13_C1", "v13_C2", "c3")],
            )
        )
        errors.append((held - public) ** 2)
    rmse = math.sqrt(sum(errors) / len(errors))
    close(rmse, forecast["levels"]["all"]["legacy"]["rmse"])
    return dict(releases=len(rows), legacy_held_rmse=rmse, **release_pairs(rows))


# Source records are historical claims, separate from the authenticated JSONs.
INHERITED = (
    "Assembly custody audit 37395 reports 496 Enveda and 6 MS-DIAL assignments to fresh masks. "
    "Collision checks are inherited from the builder.",
    "System reach 37545/37552 reports no answer among 4,225 scored positions on the 61 Direct misses. "
    "This covers winning spellings after graph consolidation.",
    "Historical exposure 36446 reports 845/845 v13 decision labels exposed, including 21 null labels.",
    "Panel feasibility 37415/37422 reports 0/55,945 independent families in the separate fit pool "
    "under FoldA, V5 or v13 measured admissions.",
)
TITLE = "Historical diagnostic only | W1 replay and public releases | no promotion or public prediction"


def audit() -> dict:
    reports = {k: read_report(Path("data/tmp") / path, pin) for k, (path, pin) in REPORTS.items()}
    bindings(reports)
    w1 = replay(reports["grade"], reports["atlas"])
    return dict(
        scope=TITLE,
        allow_promotion=False,
        sha256={name: pin for name, (_, pin) in REPORTS.items()},
        w1=w1,
        offers=offers(reports, w1["assembly"]),
        masks=mask_scope(reports["fit"], w1["owners"]),
        archive=public_archive(reports["table"], reports["forecast"]),
        inherited=INHERITED,
    )


def render(card: dict) -> str:
    w, p, m, a = (card[k] for k in ("w1", "offers", "masks", "archive"))
    c = w["primary"]
    misses = c["control_misses"]
    return "\n".join(
        [
            card["scope"],
            f"{len(card['sha256'])} SHA-256 checks passed. W1 has {w['owners']} owners in {w['families']} families, "
            f"{w['members']} members and {w['masked']} masked, weighted 85/15.",
            f"Direct RR@25 {c['control']:.6f}. Debit for support {w['support_debit']:.6f}, "
            f"ordering {w['ordering_debit']:.6f}. Misses split into {misses['retained']} retained, "
            f"{misses['pruned']} pruned and {misses['unproposed']} unproposed.",
            f"Assembly has {p['scored_owner_graphs']:,} scored owner–graph pairs. Graph novelty vs Direct is unknown.",
            f"{p['drawing_slots']:,} slots less {p['aliases']} aliases. Hits on keys outside retained "
            f"{p['outside_hits']}/{p['outside_retained']:,}, shared {p['shared_hits']}/{p['shared']}.",
            f"Mixture displaces {p['mixture_new_slots']:,}/{p['mixture_slots']:,} slots on {p['owners_with_new_slots']} "
            f"owners ({p['displaced_fraction']:.2%}, {p['slot_to_mass_ratio']:.2f}× the "
            f"{p['posterior_reserve']:.0%} posterior reserve). Posterior mass sets no slot quota.",
            f"Mixture RR@25 {c['treatment']:.6f}, change {c['delta']:+.6f}, simultaneous 95% "
            f"[{c['simultaneous95'][0]:+.6f}, {c['simultaneous95'][1]:+.6f}] over {w['contrasts']} contrasts.",
            f"{c['new_hits']} new hits (+{c['new_credit']:.6f}), {c['lost_hits']} lost (−{c['lost_credit']:.6f}). "
            f"Among shared hits {c['rank_wins']} improved and {c['rank_losses']} fell ({c['order_credit']:+.6f}).",
            f"Fit receipt reports {m['new_masks']}/{m['masks']} fresh masks on {m['owners_on_new_masks']} owners.",
            f"Public archive of {a['releases']} releases. Legacy held-lineage RMSE {a['legacy_held_rmse']:.5f}. "
            f"Exact local signs agree on {a['signs_agree']}/{a['matched_pairs']} same-lineage and condition pairs.",
            f"{a['dominance_reversals']} dominance reversals. A monotone C1/C2/masked-C3 map misses at least one "
            f"public score by ≥{a['monotone_worst_error_floor']:.3f} "
            f"({' vs '.join(a['local_dominates_public_loses'])} across protocols).",
            "Inherited claims without row-level verification",
            *(f"  {note}" for note in card["inherited"]),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include digests and companion accounting")
    args = parser.parse_args()
    try:
        card = audit()
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(f"historical audit refused ({error})")
    print(json.dumps(card, indent=2, allow_nan=False) if args.json else render(card))


if __name__ == "__main__":
    main()
