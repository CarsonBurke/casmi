---
idea: peak-level-contrastive-forward
title: Peak-level cross-candidate contrast trained into the encoder
status: building
since: 2026-11-27
pitch: train the forward model to beat its hardest same-formula rivals peak by peak, with the contrast reaching the molecule encoder, so it learns the 2-3 peaks that separate isomers
topics: forward-model, training-recipe, neural-ranker
code: .worktrees/difffrag (f220b5b1)
---

# Peak-level cross-candidate contrast trained into the encoder

## Claim

A generatively trained forward model spends its capacity on the backbone cleavages every isomer shares; on
near-isomers the separating peaks hold .1-.9% of the spectrum's weight and are drowned by intensity weighting.
Train it discriminatively at the level of peaks: for each spectrum, the truth against its hardest same-formula
rivals, per-peak evidence (present and absent) contrasted across candidates, with a learned peak gate deciding
signal from noise and the gradient reaching the molecule and fragment encoders so they learn regioisomer and
ortho-effect cleavage differences. The model then learns where isomers differ, which is the whole task on the
shortlist.

## Attempts

### 2026-11-27: hand-set minor-peak weighting (lead, mlq 27814)

minor_sqrt, minor_log and minor_idf weightings all hurt CasReadout-v1 (W1 disj .341 -> .324-.328, NP500 .627 ->
.617-.621, H1 .214 -> .198-.210): small peaks carry noise as well as signal. Argues for a learned gate, not against
the idea.

Failure locus: implementation

### 2026-11-27: Forward-v4.1-disc (earlier, codex-fwd-cascade)

Direct donor CE on unbounded scalar fwd_ll: +41% logit over-sharpening and a 73.8% e180 mix; W1 disj .2926 vs .3154,
H1 .1942 vs .2162. Confounded: the loss was sequence-level on an unbounded score, not per peak, so it tested a
different objective than this idea's.

Failure locus: unexplained

### 2026-11-27: DiffFrag-v1 built (codex worker, `.worktrees/difffrag`, f220b5b1)

Learned peak gating, zero-init absence term, learned contrastive temperature, NLL and L2-SP anchors. v2 freezes
Forward-v4's emission and bounds within-formula corrections on top of it, which makes it a correction to the
incumbent rather than this idea's full form.

Failure locus: pending

### 2026-11-27: DiffFrag-v1 evaluated (mlq 27856)

[Record](../experiments/2026-11-27_writer-analog_s2-native-c3-router-replay.md). np500-table .650 (+.041 over
Forward-v4.0, above E2E-v10.2's .638 standalone), np500-k128 .652 (+.044), W1 .320 (+.032); DiffFrag + E2E .662 on
both NP500 panels. Held: np500-table_perm .102 fails the <= .100 gate, and H1-k128 .158 against fwd_ll .200. The
same-formula gain is real on two panels; whether the permutation leak and the H1 loss come from the contrast
learning a structure prior or from this implementation's anchors is not known.

Failure locus: unexplained
