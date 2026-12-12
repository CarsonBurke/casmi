---
idea: alternative-parent-support
title: Price a written structure by independent catalogue graph neighbours
status: open
since: 2026-12-12
pitch: Infer a prior for unknown graphs from all permitted local chemical variants that could explain them, separating retrieved parents from independent catalogue support.
---

# Price a written structure by independent catalogue graph neighbours

## Claim

A previously unreported natural product can live at the intersection of many known variants. Estimate a generative prior on that missing graph from the probability of all plausible precursor structures and all physical transitions to the proposed graph. Count distinct alternatives separately from repeated derivations due to molecular symmetry, tautomerism or duplicate database rows. Condition these relationships on molecular composition, public-source ascertainment and scaffold prevalence. Contrast independent variants outside the retrieval set against the selection effect from the original spectrum. This permits a model to prefer a chemically coherent missing product over an accidental high-scoring edit and retain confidence in true novelty where families are sparsely catalogued.

## Attempts

### 2026-12-12: Exact reversible neighbour count

[Independent support assay](../experiments/2026-12-12_discovery_novel-density.md) on the first 25 unfiltered precursor-weighted fresh drawings after exact visibility masking. Separate retrieved parents, unselected parents and distinct edit-rule types.

Failure locus: pending

### 2026-12-12: First independent counts

[39492](../experiments/2026-12-12_discovery_novel-density.md) found independent parents for 14/14 probed masked NP answers and 6/7 natural, vs 3.46% of proposals. Adding their log-count raised writer RR on both exposed groups. Matched simultaneous intervals include zero. Counting among already selected top 25 cannot recover proposals filtered out by early parent selection. A graph prior assessed before ranking, trained with catalogue withdrawal, remains open.

Failure locus: budget
