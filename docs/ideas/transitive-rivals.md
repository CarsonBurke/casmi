---
idea: transitive-rivals
title: Learn candidate identity from the evidence common to each pair
status: open
since: 2026-12-11
pitch: Compare real competitors using their intersections of reliable evidence and let a global coherence constraint turn these partial observations into a robust identity distribution.
topics: writer, neural-ranker, decision-layer-2q
---

# Learn candidate identity from the evidence common to each pair

## Claim

Each candidate is seen by a different set of physical models, search engines and structure writers. Missing measurements depend on how a structure was found. A reliable selector should learn how one structure beats its actual alternatives using the observations made on both. Every pair can use a different subset of the experts, even when a common complete table does not exist. Predict antisymmetric log odds, then require that the odds around each alternative add up to a coherent account of the choice. The resulting learner can transfer competition between two well-measured structures to a newly written structure with incomplete provenance. Reconcile cycles explicitly. In a full generative system let the conflicts direct further measurement, including when the current candidate set fails to account for the observation.

## Attempts

### 2026-12-11: Availability-matched pair margins within the generated stream

[37842](../experiments/2026-12-11_discovery_rival-order.md) ran all 255,075 eligible edges and recovered ordinary softmax for integrable odds. The pooled selector reduced exact RR by .00897 [−.01489,−.00384] against incumbent Direct on 839 held by library. On Enveda, adding the three writer channels to the availability-matched comparison dropped RR .07657. The learner assigned much stronger weights to prior probability than spectrum likelihood in that receiving fit.

Failure locus: training-signal. The 66 training contests remaining after holding out Enveda supported a markedly different mixture of likelihood channels. The comparison has no direct control for withholding prior probability alone.

### 2026-12-11: Direct offsets and a prior-removal control

[37863](../experiments/2026-12-11_discovery_rival-offset.md) inherited Direct pair margins and estimated canonical spectrum corrections on nested offsets. All-competitor training gave +.000498 [−.000566,+.001683] on 839 held by library, generated-only +.00111 [−.00095,+.00312]. Both preserved all member ranks. Separately, zeroing P and refitting the first attempt recovered +.00794 [+.00398,+.01232] on held libraries versus −.00033 on ordinary folds.

Failure locus: training-signal. Every all-competitor fit set sequence slopes to zero. A generated-only fit used them and improved the estimated strength of V5-only targets, but moved only one into first place. The training question and the reference margin both constrain the residual correction.

### 2026-12-11: Common spectral contests on the issued candidate lists

[37958](../experiments/2026-12-11_discovery_common-choice.md) trained a simultaneous listwise model using signed pairwise support, agreement and composition contrasts from inverse, sequence and joint spectral measurements. .786987 held-library score vs .785819 Direct + N. Among 31 exclusively written answers RR improved .09271, with two firsts. One net member first was lost.

Failure locus: inputs. The new votes bring the mean margin against the strongest earlier wrong rival from −5.04 to −3.79 on exclusive answers. They rarely overturn it. Additive common evidence alone scored .788457. This fit uses pooled victories, leaving many ways of representing conflicting chains of evidence untested.
