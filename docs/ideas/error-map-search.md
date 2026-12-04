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


### 2026-12-03: Trained Per-Atom MCS Correctness (`Atom-pLDDT`) Head on frozen `SpecUni v29`

Attached a lightweight `524,749`-param supervised per-atom MCS correctness head (`AtomPLDDTHead`: 20-ch multi-scale Head-1 fragment support/absence features + physics-biased atom-peak cross-attention + 2L bond-contextual Transformer, trained with mass-matched shuffled-spectrum zero-variance anti-shortcut loss on `33,082` V4-clean near-miss pairs, `0.15 < frac_wrong < 0.85`) onto frozen `SpecUni v29` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`).
- **Gate 1 (Within-Molecule Localization):** Cleared the `>= +0.12` real-vs-shuffled AUROC gate on held-out `W1` (`0.72136` vs `0.57079` mass-shuf, gap `+0.15057`; `W1 NP n=300` `+0.15003`; V4-clean val `0.79738` vs `0.53297`, gap `+0.26441`), beating untrained `error-map-v1` by `+0.11` to `+0.20` AUROC (`z_np` `0.67266` vs `0.55903`, gap `+0.11363`, Top-3 any-hit `91.7%`).
- **Gate 2 (1-Edit 2-Switch Rescue at `<= 64` cands/q):** On `W1 C3/np` 1-edit queries (`n=83`, median `23` atoms, `1,022` switches/seed), trained `Atom-pLDDT` drop-in (`top_k=4`) **doubled** `error-map-v1` (`24/83 [28.9%]` vs `12/83 [14.5%]`; `7.0×` at Hits@8 `7 vs 1`; `4.8×` vs uniform random `5/83 [6.0%]`). On `z_np` (`28` 1-edit witnesses, `15/28` oracle-reachable on 8 seeds, median `41` atoms, `2,320` switches/seed), raw unfiltered 2-switches still hit `0/28` across all arms — conclusively isolating the remaining `z_np` bottleneck to the unfiltered 2-switch proposal action space rather than site localization.

Failure locus: implementation (unfiltered raw 2-switch proposal action space on large >=40-atom molecules: 2,320+ switches/seed overwhelms 8 slots/seed despite strong per-atom localization; requires a learned chemical isomer-swap refiner conditioned on the trained `Atom-pLDDT` map)

[Atom-pLDDT Head & Error-Map Search](../experiments/2026-12-03_plddt_atom-mcs-head-and-errormap.md)
