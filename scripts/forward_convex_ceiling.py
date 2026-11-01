"""Bound raw-score convex ensembles on an existing, fixed paired-margin export.

This is a label-aware diagnostic ceiling, never a selected ensemble or a quality
estimate. It reads no models, datasets, caches or scheduler state.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def analyze(rows):
    if len(rows) != 2130 or len({r["qid"] for r in rows}) != 281:
        raise ValueError("expected complete frozen 2130-pair/281-query panel")
    counts = Counter()
    for r in rows:
        margins = [r[f"v{i}_margin"] for i in (2, 3)]
        if any(not math.isfinite(x) or x == 0 for x in margins):
            raise ValueError("requires finite, strictly signed endpoint margins")
        for i, m in zip((2, 3), margins, strict=True):
            if r[f"v{i}_win"] != float(m > 0):
                raise ValueError("saved win disagrees with margin")
        counts[tuple(m > 0 for m in margins)] += 1
    # A convex combination of two strictly negative margins remains negative.
    # Granting all other pairs a full win can only loosen this upper bound.
    both_lose = counts[False, False]
    ceiling = (len(rows) - both_lose) / len(rows)
    return {
        "pairs": len(rows), "queries": 281,
        "both_lose": both_lose, "both_win": counts[True, True],
        "v3_rescues": counts[False, True], "v3_regressions": counts[True, False],
        "optimistic_pairwise_oracle_wins": len(rows) - both_lose,
        "raw_convex_pair_win_upper_bound": ceiling,
        "frozen_absolute_nomination_threshold": 0.55,
        "can_raw_convex_ensemble_meet_absolute_gate": ceiling >= 0.55,
        "scope": "Exact selected far-rival panel and existing summed-LL margins. "
                 "Shared truth/rival convex weight may vary by query. Optimistic "
                 "oracle bound need not be achievable by any consistent mixture.",
        "limits": "Not MRR, candidate coverage, a causal architecture test, or a "
                  "bound on nonlinear rankers, candidate-specific weights, altered "
                  "normalization, new models or different populations. No alpha "
                  "selection, fit, new scores, or nomination-gate modification.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.input.stat().st_size > 1024**2:
        raise ValueError("input exceeds 1 MiB bounded export")
    raw = args.input.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != args.sha256:
        raise ValueError("input SHA differs")
    result = analyze(json.loads(raw))
    result["input"] = {"path": str(args.input), "bytes": len(raw), "sha256": sha}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
