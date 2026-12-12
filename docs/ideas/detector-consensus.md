---
idea: detector-consensus
title: Recover exact ion identities from several mass projections
status: open
since: 2026-12-12
pitch: Recover collision-free fine mass and evidence of distinct fragments through shared charged pathways across complementary cyclic detectors.
topics: forward-model, architecture
---

# Recover exact ion identities from several mass projections

## Claim

Calculate the full charged connected-component mass law without enumerating every break. Project that law into multiple cyclic mass detectors whose periods give different aliases. A physical peak has the same source in every projection. Confounding decompositions in one lattice are unlikely to repeat in all the others. Recover the common signal and account separately for the probability that an ion was detected at all, that it reappears across scans, and that the instrument quantized a high abundance. Infer localization from which observations survive equally plausible isomeric competitors. This can distinguish fragments that share a nominal bin without learning to reward arbitrary folded mass, abundance multiplicity or suppression.

## Attempts

### 2026-12-12: Precise lower envelope across projected masses
[42084](../experiments/2026-12-12_discovery_detector-consensus.md) gives .85085 internal stable RR, +.001 over original, −.0013 on naturally retained. +.00632 on prospective earlier search but −.00284 W1 and −.00879 NP500.
Failure locus: inputs. Marginal projections can agree under different underlying reactions. The stronger physical resolution improves neither the clean held choices nor v13 consistently. Suppressing peak multiplicity cost .015 held, prompting the marked conditional model.

### 2026-12-12: Marked conditional emission

[42108](../experiments/2026-12-12_discovery_detector-mark.md) gave .73864 stable held RR from relative intensity conditioned on sampled bins. Full emission scored .84859 vs its own .84162 marginal and .84986 for the unconditioned donor. At .25 the amplitude update gained .00117 prospective and lost .00021 W1, .00103 H1 and .00163 NP500.

Failure locus: inputs. The upper quartiles alone ranked at .78040 while lower quartiles scored .09396. Conditioning on intensity-weighted draws leaves peak repetition and detection tied to abundance. This test did not isolate intensity evidence independent of existing detection scores.
