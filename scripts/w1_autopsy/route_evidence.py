"""Stage matched W1 route-count interventions on the historical mk frame."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.w1_autopsy.slate_geometry import RETRIEVAL, run

ADDITIONS = {
    "retrieval-off-plus-guided-count": {"guided_routes"},
    "retrieval-off-plus-np-count": {"n_routes"},
    "retrieval-off-plus-both-counts": {"guided_routes", "n_routes"},
    "retrieval-off-plus-best-sim": {"guided_sim"},
}


def split(config: dict) -> tuple[dict, dict]:
    names = config["subsets"]
    nopop = names["nopop"]
    counts = ADDITIONS["retrieval-off-plus-both-counts"]
    if not set(nopop) > RETRIEVAL or len(RETRIEVAL) != 9 or not counts < RETRIEVAL:
        raise ValueError("the archived no-pop retrieval feature contract changed")
    subsets = {k: names[k] for k in config["archived"]}
    drop = "nopop-without-route-counts"
    subsets[drop] = [c for c in nopop if c not in counts]
    for arm, fields in ADDITIONS.items():
        excluded = RETRIEVAL - fields
        subsets[arm] = [c for c in nopop if c not in excluded]
    logical = {"route_counts": {"standalone_full": None, "standalone_nopop": None,
                                "drop_full": None, "drop_nopop": drop}}
    return subsets, logical


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--forward-fit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.parent, args.forward_fit, args.out, selectors=split)


if __name__ == "__main__":
    main()
