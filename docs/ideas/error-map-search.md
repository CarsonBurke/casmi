---
idea: error-map-search
title: Search guided by the judge's error map
status: open
since: 2026-11-09
pitch: the judge's per-atom error is a gradient for discrete search: the error head picks the site, peak-atom attention the unexplained fragment
topics: generation, editsearch-guided
---

# Search guided by the judge's error map

## Claim

**Search guided by the judge's error map.** Per-atom error is a gradient for discrete search: MCTS or
beam over edits where the error head picks the site and the peak-atom attention picks the fragment that
is unexplained.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-12-01: Zero-training SpecUni v7-arch Head-1 per-atom error-map 2-switch search on z_np

Projected frozen `SpecUni v7-arch` (`use_real_frag_atoms=True`) Head-1 predicted-but-absent bright ions
(`top_p`, `top_valid`, `top_row`) minus supported observed peaks onto real fragment atom bitmasks to
restrict formula-neutral 2-switches on Top-4 DB + Top-4 Writer V5 seeds (`<= 64` cands/q) over the `131`
routed `z_np` misses (`28` 1-edit witnesses). Guided beat uniform random 2-switches (`2/131` vs `0/131`
Hits@64; Head-1 `ll_fwd` MRR@25 edits-only `.00848` vs `.00000`, `z_np` 204q lift `+.00300`), but missed
the `>= 12/28` witness kill-gate (`0/28` at `lam=1.0`, `1/28` at `lam=0.0`). Coarse 8–20 atom fragment
ties and unfiltered 2-switch branching (`500–2,000` switches/seed for ~8 slots/seed) without a chemical
action prior swamped the localization signal.

Failure locus: implementation (unfiltered raw 2-switch proposal action space and tied fragment-level site scores without a chemical action prior)

[Error-map guided 2-switch v1](../experiments/2026-12-01_c3-search_error-map-v1.md)
