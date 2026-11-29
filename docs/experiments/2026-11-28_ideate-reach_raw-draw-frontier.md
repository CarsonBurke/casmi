---
date: 2026-11-28
line: ideate-reach
arm: raw-draw-frontier
status: completed
result: "Clean z_np raw exact reach at 64/128/256/512 attempts is 7/9/14/15 of 204; the corresponding K48 shelves retain 7/9/12/11. Both protected-prefix replays tie at 11 and three raw keys occur in the 131 routed residuals."
topics: generation, retrieval-recall, c3-absent-truth, shortlist
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before deduplication read

The [fixed-shelf read](2026-11-28_np-denovo_prior-dose.md) finds two exact keys in the
128-attempt shelf of 131 residuals and zero in its 512-attempt shelf. The underlying
per-formula raw draws are nested. Each issuance reranks its prefix separately, so
two such keys establish count-cap eviction even though the later shelf lacks them.
The [W1 replay](2026-11-28_ranker-union_clean-writer-c3-routing.md) measured 328 raw
versus 317 K48 and 295 K16 matches on its 438 older W1 parent misses.

On the signed clean z_np raw token tape, measure exact-key reach before the cap at all
four nested budgets. A draw must be complete, finite, chemically valid and consistent with
its frozen prompt formula. Deduplicate by exact metric key after the structural screen.
Perform a blind, fixed K48 replay that protects eight or sixteen distinct candidates from
the 128-attempt issuance and fills with the existing 512-attempt order. Compare at the same
number of attempts and issued slots, counting evictions. The held truth key and
formula can accelerate the exhaustive census, but do not enter any replay.

Predict 14–24/204 raw exact keys at 512 attempts including the 11 K48 offers, and at least
two documented raw truths on the 131 residuals. Predict at most two net wins
from either blind prefix reserve. Kill the cap as a standalone +.01 board lever
if raw minus issued is under eight z_np keys at 512 attempts. Eight keys at rank one
could barely supply +.01 at .27 absent weight. At .50 mean issued RR the required
increment is 16–21 exact keys.

Floor one projected token decode, a composition/ring screen, and skeleton and exact keys
only among candidates remaining after each screen (~8 CPU-s). Forecast 15–80 CPU-s,
.7–1.3 GiB anon (floor .5), priority-2 cpujob with two CPUs, 2.5 GiB cap and 115 s attempt.
Zero GPU and no fits.

### Complete raw prefix read

| Attempts | Exact raw keys on 204 | At most 48 issued exact keys | Raw exact keys on 131 routed residuals |
| ---: | ---: | ---: | ---: |
| 64 | 7 | 7 | 1 |
| 128 | 9 | 9 | 2 |
| 256 | 14 | 12 | 3 |
| 512 | 15 | 11 | 3 |

All previously issued exact keys have raw witnesses. The full pass had 103,936
completed finite-score draws. Matching the frozen target formula routes retained
47,872, the composition/cycle screen retained 29,167, and skeletons left 119 draws
or 58 distinct spellings for exact certification. Each candidate was checked against
the metric key and the issued formula. The raw results are 3.43%, 4.41%, 6.86% and
7.35% for the four budgets. Protecting eight or sixteen 128-attempt keys has zero
wins and zero losses against the existing 512-attempt K48 order.

The raw count is inside the forecast and all three directional/count predictions
hold. The experiment nevertheless crosses the cap kill criterion. Four extra keys
at perfect rank are worth only +.0039–.0053 board MRR at the observed rate.
This caps reordering these raw draws. It leaves draw allocation and proposal
generation open. Job 29843 used 7.69 CPU-s and .64 GB peak anon. The declaration
was high relative to the measured working set. Use 1.25 GiB and one CPU for an
equivalent repeat. [Receipt](../../data/tmp/ideate_reach_20261128/raw-draw-frontier.json)
