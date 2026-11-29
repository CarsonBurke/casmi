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

### 2026-11-28: Verify catalogue status behind the historical class mask (ideate-chem)

An independent unmasked catalogue read finds PubChem witnesses
for 1,123/1,146 W1 C3 truths (98%). The 48 W1 PubChem-absent
owners include zero NP-source owners. At a global 8× owner
cap they can receive at most .140 mass, below the .20–.27
scenario. In the signed 739-owner frozen clean-append replay,
the 19 genuinely open owners give −.00023 [−.02105,+.02183].
The 720 PubChem-present owners evaluated with C3 masking
give +.00204 [−.00623,+.01039]. Mixing them with the recorded
C3 and absence scenario moves this component's point estimate
to +.00018–.00034. The weighted result remains a W1-only
sensitivity. All 500 authenticated NP500 issued owners have a
catalogue witness. The frozen append gains +.00200 [0,+.00504]
there, with zero support for the genuinely open stratum.
[Unmasked catalogue audit](../experiments/2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)

Failure locus: data — the true-absence acquisition and
chemistry cells of the forecast lack sample support, and the
masked-known replay does not provide their counterfactual.

### 2026-11-29: Label-free covariate weighting provenance

The archived v7-fix issue has the exact 400-ID visible training-copy
roster. No verified scored-cohort feature tape was found. The two
exact public delta responses share the W1 .484 → .498 → .510 release
chain, and this archive has no comparable complete .518 response
tape. Without the target feature distribution and matched source
responses, the proposed covariate weights and their back-test remain
unidentified. [Board covariate audit](../experiments/2026-11-29_board-anatomy_covariate-support.md)

Failure locus: data.

### 2026-11-29: Minimal issued-regret moments without scored features

A v7-fix head-only score and fixed-head randomized tail score would
identify issued top-25 reach in expectation. Their conditional 95%
reach half-width is .060–.098 at tail mass .15–.40. The scores
could differentiate large ordering and reach deficits. A regional
rank-2 promotion mask prices a specific part of ordering headroom.
Full regional regret requires public cohort masses and separate
regional score and reach moments. No submission was made.
[Probe design](../experiments/2026-11-29_board-anatomy_score-probe-design.md)

Failure locus: data.
