---
idea: source-corroboration
title: Let catalogue coverage depend on corroboration between physical evidence and independent priors
status: open
since: 2026-12-11
pitch: Estimate whether the catalogue covers an acquisition by measuring agreement between spectral leaders and independent relative catalogue evidence in their own formulas.
---

# Let catalogue coverage depend on corroboration between physical evidence and independent priors

## Claim

Structure priors can disambiguate physically similar candidates. The fact that *some* candidate in a large catalogue has a high literature count tells little about coverage. Agreement on *which* candidate is plausible can carry much more information. Use a physical posterior over catalogue candidates and a separately normalized prior over each set of same-formula catalogue alternatives. Compare the posterior expectation of relative prior strength with its expectation under uniformly chosen alternatives in the same formulas. A positive log ratio supports coverage when two observations identify the same structure. A negative one quantifies conflict. A formula with just one catalogue candidate contributes no agreement. This separates discovery probability from list size, absolute prior level and preferences among generated keys.

The principle extends to learned evidence from different physical and generative observations. Each observer supplies an odds ratio against its own matched alternatives. A model of their reliability and dependence can estimate a calibrated source posterior while retaining distinct conditional preferences inside the catalogue and the discovery channel. Changes in overt prior exposure then become testable interventions with measurable effects on each decision.

## Attempts

### 2026-12-11: Same-formula catalogue prior agreement

[Real evidence across four held cohorts](../experiments/2026-12-11_v33_context-evidence.md) used archived v32 E, its implied Forward component and retrieval. The baseline calibrated discovery odds from physical gaps and disagreement, then fixed formula probability within each source. A second calibration added the log posterior expectation of catalogue prior strength relative to uniform prior strength within formula. The fitted coefficient ranged .329–.423. Across 1,762 questions the MRR change was −.00176 [−.00484,+.00132] under the original simultaneous intervals. Source log loss on 1,541 mixed hits increased .00410 [−.00505,+.01326]. The physical observers overlap, and catalogue readouts were learned on the same training questions as calibration. The agreement statistic can therefore be redundant or optimistic. This tests one prior, one reference distribution and a fixed historical roster.

Failure locus: inputs
