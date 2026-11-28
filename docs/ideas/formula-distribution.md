---
idea: formula-distribution
title: Formula as a distribution
status: open
since: 2026-11-09
pitch: carry the top formulas with probabilities through generation and ranking instead of committing to one
topics: formula-adduct
---

# Formula as a distribution

## Claim

**Formula as a distribution.** A wrong formula loses the query outright. Carry the top formulas with
probabilities through generation and ranking instead of one.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Raw H1 formula posterior and held width

The [formula-picker read](../experiments/2026-11-28_ranker-union_formula-picker.md) covers all
154 H1 truths in the native 20 ppm menu. The fitted MS2 posterior moves from .6948 at one
to .9221 at three and .9805 at five. The archived legacy first formula reaches .9740.
Top five changes formula reach by +.00649 [−.01935,+.03378] and has yet to be tested
within a fixed total structure budget.

Failure locus: objective. Within-menu rank, rather than chemical formula coverage,
limits the measured top-three branch.
