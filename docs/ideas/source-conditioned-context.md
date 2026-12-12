---
idea: source-conditioned-context
title: Separate candidate-source confidence from comparisons among the candidates
status: open
since: 2026-12-11
pitch: Learn a transferable probability that an acquisition calls for discovery separately from which structure its spectrum favors inside each source.
---

# Separate candidate-source confidence from comparisons among the candidates

## Claim

Treat the probability of discovery as a decision about the acquisition. Condition it on which peaks current candidates explain, which alternatives could plausibly be missing, and agreement from independent proposal routes. Calibrate that decision under realistic variations in catalogue and reference coverage. Within each source, learn conditional structure preferences from spectral evidence and the reliability of the proposal method. This separates genuine isomer resolution from a source preference amplified by a short candidate list. Replacing the prior on discovery should change which source receives mass while preserving preferences among otherwise identical rivals.

Test the trained judge itself. On the same spectra and structures, exchange acquisition-dependent views, hold physical evidence fixed and perturb the evidence by source. A source shortcut may produce large gains in mixed lists while carrying no information about the correct structure among candidates from that source. Measuring those decisions separately identifies where to put new supervision.

## Attempts

### 2026-12-11: Fitted context at controlled physical margins

[35964 weights and counterfactuals](../experiments/2026-12-11_v33_context-weights.md) separated mixed and within-source discrimination over the development candidate lists. With physical ties and priors cleared, generated-only ordering was .6849 AUROC on the 168 generated swap destinations. The catalogue advantage on mixed lists depended strongly on the generated flag together with relative seed similarity. If the physical leader was given .5 logits over all rivals in turn, the source flag alone allowed correct reversals on every opposing pair. Including routes under prior clearing reduced the fraction to .1213 across 1,353 mixed formula occurrences. On four real pairs the entire swapped AUROC gain came from different-source comparisons. This isolates a problem in the current residual head. Conditional normalization and an independent source decision remain untested by this read.

Failure locus: objective

### 2026-12-11: Independent source calibration and conditional formula normalization

[Matched fit on the signed 35964 development task](../experiments/2026-12-11_v33_context-separation.md) trained a source calibrator and a conditional context network with physical scores tied for all three heads. Removing route inputs changed source log odds by at most .0000017 in the conditioned head, compared with .5515 for existing source odds and 3.800 within formula. On 1,353 simulated physical reversals the fitted model followed both directions .6903 versus .4597. On 2,951 retained owners the change in generated MRR was +.02633 and in catalogue MRR −.00824, overall −.00327 [−.00688,+.00060]. Generated within-source discrimination was similar. A constant acquisition state and zeroed direct reference observations leave only an intercept to learn. Source calibration accounted for .12183 of the .13378 excess NLL. The independent source decision still needs physical and reference evidence varying across acquisitions under coverage shift.

Failure locus: inputs

### 2026-12-11: Transfer with actual archived physical evidence

[Four cohort exclusions](../experiments/2026-12-11_v33_context-evidence.md) compare source decisions on real v32 zero-shot evidence and 861,055 fixed candidate slots. Among 1,541 mixed-source hits the same capacity and inputs gave source log loss .43488 using the difference of pooled log partitions and .35862 using the difference of strongest physical scores. With pooled conditional rankings, MRR over all 1,762 questions increased from .71230 to .71914. Preserving formula shares dropped this to .71681. Existing SourceOdds with learned proposal support obtained .72161 and lower conditional log loss. The source calibration and formula constraints have different effects. Gains over a single source intercept do not justify replacing the learned support readout.

Failure locus: objective
