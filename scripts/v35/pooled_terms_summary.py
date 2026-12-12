"""Print the per-pair table and matched-control accounting from the frozen judge output."""

from __future__ import annotations

import json
from pathlib import Path

from casmi.eval.replay import require
from casmi.v34.receipt import authenticated

ATTRIBUTION = "61d4edf5dcbf32640e841a30c1b292d66f9a29acdfb26d2be0b66051355bc6f5"
ROOT = Path("data/tmp")
SOURCES = {"search_only": "s", "writer_only": "w", "shared": "b"}
PHYSICAL = ("raw", "shared_correction", "unique_correction", "formula_normalization")


def necessary(event, scale):
    """Move from D to scale × pool. Hold the attained formula shift as a separate term."""
    changes = {k: (scale * x if k in PHYSICAL else (2 - scale) * x) for k, x in event["changes"].items()}
    margin = scale * event["pool"]
    require(abs(event["direct"] + sum(changes.values()) - margin) < 1e-10, "incomplete reversal")
    return {k for k, v in changes.items() if margin - v <= 0}


def decomposition(events, summary, key):
    """Weighted change attributed to selected owners and its complement on the signed roster."""
    row = summary["strict/all/combined_domains/" + key]

    def contrast(base, old):
        within = sum(
            (0.85 / 607 if e["assignment"] == "member" else 0.15 / 238)
            * (e["observed"][key]["rr"] - e["observed"][base]["rr"])
            for e in events
        )
        gap = row["mixed"] - old["mixed"]
        return [round(x, 7) for x in (gap, within, gap - within)]

    base = row["control"]
    return {
        base: contrast(base, summary[base]),
        "pool": contrast("pool", summary["strict/all/combined_domains/pool"]),
    }


def event_row(label, e):
    def origin(who):
        return e[who]["origin"][0].upper() + SOURCES[e[who]["proposer"]]

    lead = min(e["terms"], key=e["terms"].get)
    value = max(e["pivotal"].values())
    piv = "/".join(k for k, v in e["pivotal"].items() if value - v < 1e-12)
    return (
        f"| {label} | {origin('old')}→{origin('new')} | {e['direct']:.2f} | {lead} {e['terms'][lead]:.2f} "
        f"| {e['changes']['C']:+.2f} | {e['changes']['shared_correction']:+.2f} | {e['pool']:.2f} "
        f"| {piv} {value:.2f} | {e['observed']['by_origin']['winner']} |"
    )


def main():
    data = json.loads(authenticated(ROOT / "v35_pooled_terms_20261211/report.json", ATTRIBUTION))
    s = json.loads(authenticated(ROOT / "v34_slate_judge_20261211/domains.json", data["domains"]))["summary"]
    for name in ("by_origin", "residual", "conditional_only", "library_pool", "clear_pool", "independent"):
        print(name, decomposition(data["events"], s, name))
    for kind in ("loss", "rescue"):
        events = [e for e in data["events"] if e["kind"] == kind]
        for scale in (1, 2):
            required = [necessary(e, scale) for e in events]
            print(kind, scale, {k: sum(k in r for r in required) for k in (*PHYSICAL, "C")})
        for i, e in enumerate(events, 1):
            print(event_row(kind[0].upper() + f"{i:02}", e))


if __name__ == "__main__":
    main()
