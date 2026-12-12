---
idea: formula-action-value
title: Choose the next precursor hypothesis by the expected change in the submitted ranks
status: open
since: 2026-12-12
pitch: Learn which precursor interpretation to investigate from the best attainable rank changes within each chemical inventory, the value of resolving rival hypotheses and the cost of evaluating that inventory.
topics: formula-adduct, retrieval-recall
---

# Choose the next precursor hypothesis by the expected change in the submitted ranks

## Claim

The same measured ion can support a common formula with thousands of nearly exchangeable structures and a weaker formula with one spectrally distinct candidate. Price each unsearched branch by the posterior gain in the actual submitted top 25 if the model reveals its candidates and interprets the fragment evidence, divided by the measured work required. Include the information a failed branch can provide about other ion interpretations. Carry an explicit probability for a measured species absent from the catalogue and let the same network spend work on generating it. Marginalize compatible scan assignments for each physical structure before choosing the next action. Learn these values by hiding and revealing branches on independently held-out molecules, including branches the current model would initially neglect. Compare with pure formula-probability ordering and fixed windows at identical work.

## Attempts

### 2026-12-12: Quantify branch counts and retained opportunities from raw scans

[Physical frontier](../experiments/2026-12-12_discovery_raw-gate.md) checks two label-free priority rules against full exposure of declared mass windows and the original supplied inventory.

Failure locus: pending

### 2026-12-12: Measured cost of local priority rules

[38464, 38480, 38481](../experiments/2026-12-12_discovery_raw-gate.md) measured that a 5 ppm window kept 17,999/18,038 supplied formulas at 127.47M representative slots. The five formulas favored by a mass likelihood times catalogue count kept only 17,346 at 160.45M slots. The first method loses 41 additional formulas versus 20 ppm in historical raw data. Neither estimates downstream rank value. The isolated neutral token retained 114/823 reachable raw formulas if treated as an exact center. Preserve the measured values in the policy inputs. The learned branch policy itself is untested.

Failure locus: objective

### 2026-12-12: Preserve all measured precursor interpretations for live inverse search

[Observed search](../experiments/2026-12-12_discovery_observed-search.md) issues distinct compositions from original acquisitions and provides a conditional mass-evidence baseline to compare against structural action utility. Every physical assignment can contribute at a single shared inventory. This step measures reach and expenditure before learning value.

Failure locus: pending

### 2026-12-12: Compare retained formula per inventory slot

[38637](../experiments/2026-12-12_discovery_observed-search.md) kept 819/845 historical formulas in 6.76M slots versus 809 by probability alone at equal budget, with 827 accessible in 80.99M. A timsTOF-only budget kept 496/496 in 3.97M. These are opportunity counts for exact indexed compositions. The remaining objective should estimate downstream utility from spectra and calibrated uncertainty across hypotheses, including missing indexed compositions and missing structures within formulas.

Failure locus: objective
