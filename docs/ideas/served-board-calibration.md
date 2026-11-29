---
idea: served-board-calibration
title: Forecast board deltas from exact serving contrasts and board-constrained panel mixtures
status: open
since: 2026-11-28
pitch: Predict board improvements from paired changes to the exact served pipeline across acquisition and chemistry regimes constrained by scored board probes.
---

# Forecast board deltas from exact serving contrasts and board-constrained panel mixtures

## Claim

For each pipeline change, measure the paired effect on issued answers through the
release's exact inputs, candidate construction, readers and routing. Estimate
which acquisition and chemistry regimes the board rewards using previous
submission contrasts and targeted probes. A forecast over the compatible
mixtures can distinguish gains that survive the distribution shift from gains
that rely on the composition of one development panel. As the board evidence
identifies more of the mixture, update the forecast and check it against held
submission changes.

## Attempts

### 2026-11-28: Active-v7 forecast audit

Failure locus: comparison. The forecast combined an archived wider C3 replay and a
full-shelf Stage-2 comparison with a narrower submission. Its external
Stage-2 panel gave disproportionate weight to the only positive stratum.
The published interval also omitted the uncertainty supported by earlier
paired board comparisons. The correction binds issued-answer score receipts
to explicit rosters and prescribes a complete serving control, stage
counterfactuals and mixture sensitivity.

[Active-v7 board autopsy](../experiments/2026-11-28_kaggle_active-v7-board-autopsy.md)

### 2026-11-28: Protocol-cell weighting with scored-cohort constraints

Failure locus: data. The visible placeholder contains no ≥550 Da molecules.
The host's full scored cohort extends to 1,159 Da. Conditioning W1 on timsTOF
and the host median yields a nominal .111 heavy share. The public heavy
share remains unidentified, and only four matched W1 families support the
heavy C1 block. Positive nominal effects can fail the mixture confidence
gate. [Protocol-cell panel](../experiments/2026-11-28_kaggle_board-protocol-cell-panel.md)

### 2026-11-28: Reweighting versus historical shrinkage on the same orders

Chemistry mixture alone shrinks the .498-to-.510 unweighted W1 effect by 75.2%. The protocol gate's strongest robustness criterion rejects this known-positive historical move because its lower endpoint is zero. Use held-contrast prediction to test model selection before combining the slope and mixture adjustments. [Oracle reduction and archive scope](../experiments/2026-11-28_ideate-system_tape-headroom.md)

Failure locus: comparison

### 2026-11-28: Fixed source weighting as historical arm selector

Among eight archived near-incumbent arms after dropping the W1/c2/.510 anchor chain, direct fixed chemistry transfer gives .08851 mean absolute error and .20 pairwise sign accuracy at an observed contrast threshold of .01. The .25 uniform counterpart gives .02744 and .35. The full family picks the known highest release in both cases. [Retrospective selector test](../experiments/2026-11-28_ideate-system_transfer-regret.md)

Failure locus: comparison

### 2026-11-28: Issued support under public rank-moment constraints

Old W1 public MRR .484 and hit@1 .417 leave exact Top25 reach anywhere in [.551,1]. A hypothetical fixed-head random tail identifies reach in expectation but gives 41% power at .05 against a known null. The historical leaderboard rank shape alone does not settle which of the two components dominates current losses. [Rank moments](../experiments/2026-11-28_ideate-system_rank-moment-identification.md)

Failure locus: budget

### 2026-11-28: Leave-submission-out and protocol support (ideate-chem)

Among 34 scored submissions, the only complete issued W1
replay family is W1→c2→.510. The two forward adjacent
contrasts give MAE .00355 for .25× uniform W1. Fitting the
first contrast's scale predicts the second with error .01005.
The broader near-arm chronological proxy gives MAE .0249 for
the fitted unit mixture and .0200 for .25× uniform. An
archived-absence tilt appears to improve all-arm holdout loss,
but its near-family gain is reproduced by its induced class
mix. Every masked W1 C3 query is archived as absent. Fixing
the original class and source margins requires ≥.4167 absence.
At an 8× query cap a protocol-constrained mixture can fit
both exact contrasts and still permits −.00865 to +.10467
on the held insertion step. [Transfer audit](../experiments/2026-11-28_ideate-chem_board-panel-transfer.md)

Failure locus: data — complete released tapes cover one
lineage. The available class and presence definitions do
not have joint support for the proposed target margins.
