---
idea: paired-ion-teacher
title: Predict which measured ions change when the structure changes
status: open
since: 2026-12-11
pitch: Learn an observation-specific assignment between competing graph hypotheses by predicting recorded ion changes on a second, matched acquisition.
topics: forward-model, neural-ranker, training-recipe
---

# Predict which measured ions change when the structure changes

## Claim

For competing graphs A and B, train the spectrum model to locate the recorded signals of the structural difference. Predict an ion unique to A, unique to B, common or undetected, together with its relative abundance when detected. Predict changes across acquisition conditions and unrelated scaffolds. A second measured spectrum supplies local targets during training. At inference, a single query and the candidate graphs suffice. Sum the resulting change in odds over candidate-specific evidence, pooling coherent fragment explanations. Keep the complete graph prior separate. A candidate-level similarity target repeated over peaks cannot teach a model where the measurement differs.

## Attempts

### 2026-12-11: Measured support

[Training-only selection](../experiments/2026-12-11_v33_paired-ion-teacher.md) identified 16,850 exact formula and acquisition-condition pairs before inspecting intensities, including 1,460 with Morgan Tanimoto at least .50. One query per side can supervise a recorded event. Recurrence across independent measurements remains a distinct question.

Failure locus: training-signal

### 2026-12-11: Conditional ion prediction

[Pair fit](../experiments/2026-12-11_v33_ion-teacher-fit.md) beat the stronger count baseline by .01670 on 3,204 pairs. For 261 close pairs the advantage was .00958 [−.02487,+.04492]. Almost all the loss gain came from shared detection. Separate the probability that just one rival produces a signal from the question of which one it is.

Failure locus: training-signal
