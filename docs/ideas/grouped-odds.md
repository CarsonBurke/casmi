---
idea: grouped-odds
title: Resolve source, formula and isomer odds under changes in catalogue exposure
status: open
since: 2026-12-11
pitch: Calibrate odds separately for a chemical family, its individual alternatives and the evidence that proposed them.
topics: architecture, neural-ranker, catalogue-prior, decision-layer-2q
---

# Resolve source, formula and isomer odds under changes in catalogue exposure

## Claim

Resolve structure by learning what changes between neighboring explanations of a spectrum. Formula evidence is shared across many isomers. A discrimination among isomers must redistribute probability within a family without inventing new mass for that family. Measure how much each candidate adds beyond the best alternative at that level. Treat independent discovery paths as evidence about a generated structure, while matching their reliability against competing proposals from the same source. Use the same principle to split scaffolds and locate attachments. Condition catalogue likelihoods separately so that a change in which populations are well represented in training cannot change a spectral likelihood.

## Attempts

### 2026-12-11: Formula sets, generated evidence and cell balance

[Original grouped odds](../experiments/2026-12-11_posterior_grouped-odds.md) crossed shared formula evidence and isomer normalization, generator support and inverse exposure-cell frequencies. Support alone raised masked expected RR@25 by .04678 [+.02815,+.06721] on 238 questions with members −.00074. Full −.00420 on the 845-key mix. Inverse weighting amplified two small training cells, with weaker member ordering. Most same-source masked spectral losses are inside a single formula. The formula-level shift cannot address those. Six masked training slates had catalogue aliases.

Failure locus: training-signal

### 2026-12-11: Repeat with six exposed owners excluded

The [quarantined repeat](../experiments/2026-12-11_posterior_owner-quarantine.md) retains +.04437 [+.02488,+.06559] on masked C3 for generator support, with members −.00261. Compared with the original the effect changed by −.00240 [−.00759,+.00075] on masked C3. The G intervention adds both inputs and a source-odds correction, leaving the contribution of each unresolved. B alone loses .02049 exact, simultaneous 95% [−.03984,−.00157].

Failure locus: comparison
