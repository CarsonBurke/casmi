---
date: 2026-10-01
line: legacy
arm: v2-baseline
status: completed
result: v2 ranker headline 0.518 (90% 0.496-0.540); np C1/C2/C3 .848/.812/.366, pub .709/.600/.182; expected LB ~0.49 (0.42-0.52) after C3 novelty cap; prior-only 0.124 offline vs 0.119 LB
topics: dev-panels, eval-protocol
moved_from: ABLATIONS.md line 2588 at b2b89c7b
---
### v2 baseline (2026-10-01)

The first full v2 ranker uses the inverse model `runs/inverse/v2` (packed, Muon, no transformer recipe;
best isomer MRR 0.521) plus library and analog scores. Headline **0.518** (90 % interval 0.496–0.540).

| pool | C1 | C2 (weighted) | C3 |
|---|---|---|---|
| np | 0.848 | 0.812 | 0.366 |
| pub | 0.709 | 0.600 | 0.182 |

LB estimate (11163). The prior-only score is 0.124 offline on v2 against 0.119 on the LB, so the
offset is within noise. C3 shift: the headline is 0.509 / 0.500 / 0.446 / 0.423 when the C3 truths
are capped at a nearest-relative Tanimoto of 0.9 / 0.8 / 0.7 / 0.6. Expected LB **≈ 0.49** (0.42–0.52
depending on how novel the hidden C3 molecules are), ± 0.04 per submission. The `e180` pool (464 C3
queries, zero generation recall) is outside the headline cells.

Top gains: `ana_max_pct` 0.42, `inv_mean_gap` 0.18, `inv_mean_pct` 0.10. Every v2 ablation compares to
this.

