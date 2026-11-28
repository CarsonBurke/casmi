---
idea: specworld
title: SpecWorld, one spectral-molecular model in place of the component stack
status: building
since: 2026-11-27
pitch: one shared molecule trunk and one spectrum-and-analog trunk feed whole-slice retrieval, hybrid fragmentation physics, a joint judge and a generator, replacing 8 of the served stack's 10 components
topics: architecture, neural-ranker, retrieval-recall, forward-model, generation
code: src/casmi/specworld/
---

# SpecWorld, one spectral-molecular model in place of the component stack

## Claim

The served stack stitches 10 models and heuristics together across scalar bottlenecks: Stage-1 retrieval, E2E,
Forward-v4, TreeCross, two writers, CoreDecorator, Omni V4, the Stage-2 LightGBM, and the C3 router. Each reads
its own representation, so improving one rarely lifts the whole, and adding a strong engine's score to the GBDT
breaks the permutation gate. SpecWorld replaces 8 of them with one complex
([design](../specworld-design.md)) of four modules on two shared trunks:

1. `MolTrunk` (a graph transformer over each structure, giving atom, fragment and retrieval-slot states) and
   `SpecAnalogTrunk` (all of a query's scans with neutral-loss attention, aligned to its library analogs at zero
   and Delta-M shift), with whole-slice retrieval over the formula's catalogue.
2. `HybridFragPhysics`: an exact 2-cut and isotope cascade likelihood, plus a continuous channel for the
   intensity the cascade leaves unexplained, with signed peak residuals and a per-atom error map.
3. `ComplexJudge`: joint attention over database and generated candidates, with a same-formula peak comparison
   and an antisymmetric pairwise difference head (`antisymmetric-pair-arbitrator`).
4. A generator for candidates no database holds, guided by the error map and the analog shift.

The parts synergise: every module's gradient trains the shared trunks, so a better judge raises retrieval recall
and analog alignment tells the generator which atoms changed. That is the reason to replace the pieces together
rather than one at a time.

## Attempts

### 2026-11-27: modules 1 and 2 merged (c133c084, c0556553); 3 and 4 in progress

The trunks, whole-slice retrieval and the physics module are on main with unit tests and an isolated physics-v1
baseline record. The judge and the generator are being built. The user directed (2026-11-27) that the generator
be one-step rather than an edit loop (`one-step-deep-generator`), and that any training on its own samples follow
AF3's supervised confidence route (`rollout-confidence-head`); RL is optional.

Failure locus: pending
