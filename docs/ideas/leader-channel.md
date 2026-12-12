---
idea: leader-channel
title: Allocate catalogue and generated probability using independent sequence evidence
status: open
since: 2026-12-11
pitch: Use competing pre-reranking leaders and a spectrum-conditioned molecular language model independent of the proposer to infer whether the best answer is newly generated.
---

# Allocate catalogue and generated probability using independent sequence evidence

## Claim

Relative confidence across search methods tells us whether an apparent winner has support independent of one learned ordering. Recover each channel's strongest candidates before the reranker has had the chance to suppress them. Score each leader's spelling under a generator that has read similar spectra. Use both its likelihood gain over a structure prior and its ranking among alternative spellings to distinguish an implausible proposal from a chemically supported answer missing in the catalogue. Allocate probability to the channels separately from the order within each. A model can then learn the event that the catalogue missed without making every generated isomer compete against the same popularity signal.

## Attempts

### 2026-12-11: Native positions, independent spelling and discordant pairs

[36301 through 36400](../experiments/2026-12-11_discovery_leader-channel.md) used pre-reranking search, writer and inverse positions and scores. Holding out entire libraries, a normalized independent sequence model conditioned on open donor spectra changed direct by −.01512 after family exclusion, with similar loss using only its spelling prior. Pooled pair calibration of leader contrasts improved NP masked RR by .07887 while losing .00436 on members. Across-library exact +.00171 [−.00353,.00736]. Some ordinary-fold gains reversed across libraries. Much of the remaining NP deficit is in channel choice. Learn the utility cost of each change to that choice conditional on how sharply both channels identify their leaders.

Failure locus: objective

### 2026-12-11: Learn the reciprocal-rank cost of each crossover

[36438 and 36452](../experiments/2026-12-11_discovery_leader-channel.md) used an exact decomposition of the fall in reciprocal rank when a rival from the opposite channel passes the answer. Its training surrogate with concentration and inverse fit gained .00477 in ordinary folds but lost .00745 on whole libraries. Preserving total training mass recovered much of the loss at the cost of .01681 PUB member RR. The simpler pooled pair model gained .01030 [.00443,.01671] on the NP acquisition mix but only .00171 [−.00353,.00736] overall after family exclusion. These features did not distinguish when to favor generation without harming members on unfamiliar source libraries.

Failure locus: inputs

### 2026-12-11: Standalone pooled-pair inference

[36515](../experiments/2026-12-11_discovery_leader-issue.md) matched all retained keys and their logits within 3.55e−15 on eight held development replays. The portable stage needs the complete search score order and inverse evidence for every retained offer, including 10,385 writer-only proposals on 845. The current raw masked support file lacks those observations. This is a numerical parity check, leaving the earlier whole-library uncertainty and acquisition transfer risk unchanged.

Failure locus: inputs
