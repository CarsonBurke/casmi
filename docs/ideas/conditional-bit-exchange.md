---
idea: conditional-bit-exchange
title: Learn independent evidence for both sides of every distinguishing structure feature
status: open
since: 2026-12-12
pitch: Give each structural distinction a balanced competition among actual spectra and use the learned evidence to judge any complete or partial structure.
topics: inverse, training-recipe, neural-ranker
---

# Learn independent evidence for both sides of every distinguishing structure feature

## Claim

Within a set of molecules that could explain the precursor, ask exactly which spectral evidence establishes each structural difference. Teach the reader to discriminate presence from absence of a substructure under equal odds even when one state is much rarer in the available structures. Give both states real measurements. The same spectrum must separately resolve each diagnostic question. Correct sorting of two complete drawings can hide conflicting or missing evidence about a modification. Separate local decisions expose these conflicts and transfer the evidence to unseen combinations, incomplete structures and competing assemblies.

A difference of the opposing spectra's responses identifies the interaction invariant to a shared preference for one structure. A common shift measures the part that favors the same structural answer on both. Train for a large interaction while making the common preference costly when it prevents individual decisions. Where measurements are ambiguous, the equal-prior posterior is uncertain. Learn both responses inside the deployed scorer so a single spectrum can use this evidence without needing its rival's spectrum at inference.

## Attempts

### 2026-12-12: Measured structure coordinates

[Conditional evidence](../experiments/2026-12-12_discovery_exchange-loss.md) uses measured same-formula differences in the fingerprint channels already read by a single inverse scorer. It reuses the complete paired loss and its rotating catalogue rivals.

Failure locus: pending. Fixed fingerprint collisions, missing measured alternatives, confounding by acquisition conditions and evidence shared between correlated bits remain distinct limitations.

### 2026-12-12: Conditional feature behavior and the complete decision

[38329](../experiments/2026-12-12_discovery_exchange-read.md) measured a +.00615 [.00234,.00996] increase in changed coordinates with both signs right on 169 acquisition-matched pairs. Costs declined predominantly in the term arising from common preference. Explicit double wins rose 33→38. Whole-model wins rose 49→51 and stayed at 124/438 on the larger set. [38328](../experiments/2026-12-12_discovery_challenge-grade.md) found Δ+.00000042 [−.001842,+.001843] RR@25 on 18,038 TRAIN receivers.

Failure locus: objective. Per-coordinate signs moved in the intended direction under this training intervention, without a material shift in retrieval. A variable fingerprint can correspond to several chemically distinct motifs. The loss constrains each bit before query normalization without requiring its resolution to survive structural pooling or the learned residual. A comparable local objective would have to explain its effect on the deployed margin.

### 2026-12-12: Calibration of individual changes after normalization

[38333](../experiments/2026-12-12_discovery_exchange-read.md) attributed the wider tower's increase in feature loss to growth in query norm. Its directions improved, with deployment-normalized feature loss .69537 vs .70424 for the paired control on 169 matched pairs. All treatments remained above .69315 for a constant half.

Failure locus: objective. The auxiliary could change logit scale without changing a single query direction. The observed shift in norm does not establish that the loss caused it.

## Revision 2026-12-12

Apply the conditional feature loss to the actual normalized directions used to order candidates. Learn a separate positive temperature on measured contrasts so that the common query scale cannot improve feature calibration without a change in retrieved direction. Let the global bit-probability head retain its own scale. Test whether improvement survives when the learned residual and exact candidate normalization are included. A per-coordinate interaction can also be identified by varying the measurement at fixed distribution of structures. Compare the signed evidence of two spectra after canceling the shared shift, then constrain the offset required for each independent deployment. Read formula-matched unseen drawings, not only the training group contrasts.
