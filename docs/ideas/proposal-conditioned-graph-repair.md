---
idea: proposal-conditioned-graph-repair
title: Learn which connected graph region to rewrite from competing structures
status: open
since: 2026-12-11
pitch: Keep the evidence for competing complete structures, learn which connected parts disagree with the spectrum, and decode replacements including the attachment sites and a complete rewrite.
topics: architecture, generation, writer, c3-absent-truth
---

# Learn which connected graph region to rewrite from competing structures

## Claim

Treat a slate of high-scoring, chemically coherent wrong answers as noisy observations of a common graph. Encode every candidate with its atom graph, fragments, acquisition-specific matched and unexplained ions, formula/adduct alternatives and the reference and retrieval evidence used by v13. Let corresponding subgraphs exchange evidence across candidates. Distinguish independent observations from shared proposal ancestry. Predict a distribution over what to keep, including keeping everything and keeping nothing. Predict the missing connected pieces, bond orders and attachment sites jointly with the retained graph. A writer can copy a substructure from another hypothesis, synthesize it atom by atom or grow an entire structure from scratch. Score complete keys by the evidence after each change, including the possibility that a rare generated answer has stronger spectral support than an abundant retrieved candidate.

Train on actual held-out proposal errors. Credit every retained-subgraph and edit path compatible with a correct structure, keeping alignment, ion origins and the boundary latent. Use decoys where a plausible repair breaks a correct answer and decoys where the right pieces are attached in the wrong place. Share a spectrum encoder and an atom-to-ion evidence model across retrieval, edit selection, decoding and verification. A verifier trained to distinguish the right site from plausible wrong sites also teaches the writer where the present explanation fails. Learn to stop, rerank or write again from the observed improvement in the issued key list.

## Attempts

### 2026-12-11: Locate reusable graph pieces in natural errors

The [frozen frontier test](../experiments/2026-12-11_discovery_frontier-repair.md) found a single-bond relocation witness in 5/13 missed keys from four native starts per arm. At sixteen starts, a reciprocal-rank vote on retained pieces finds none of seven available three-quarter cores in eight slots. On reachable both-wrong errors, the same vote finds 38/49 from first choices and 43/73 errors repeat a payload and boundary-order transformation in another family. This tests the localization heuristic and coverage of a particular family of graph edits.

Failure locus: implementation

### 2026-12-11: Generate and localize complete products

[Blind endpoint enumeration](../experiments/2026-12-11_discovery_frontier-attach.md) confirms 5/13 missing targets at K4 and 45/73 reachable both-wrong errors at K1 as complete exact drawings. All 50 are reachable by moving one endpoint without changing the other. Parent votes and a local preference keep just one missing target at 24 and 128 slots. The same order keeps 29.53 and 41.60 expected reachable targets. This argues for learning endpoint localization with real absent starts and observing which ions would change.

Failure locus: objective

### 2026-12-11: Locate potential spectral distinctions before training

[Formula support](../experiments/2026-12-11_discovery_frontier-ions.md) ties the target and earliest eligible parent for 36/50 one-end errors at one cut and 3/50 through two. The near ion teacher already contains 538 training and 126 held one-end pairs. The latter tie on 94 and 13 pairs respectively. This supports a test of signed site-specific ion evidence with multi-cut paths, separate from the ability to predict co-detection. Actual spectral separation and learned transfer remain unmeasured here.

Failure locus: inputs

### 2026-12-11: Score alternative attachment sites before pruning

[Blind site competition](../experiments/2026-12-11_discovery_site-choice.md) retained 3/5 reachable missing drawings at 24 novel slots with parent centrality and 41/45 reachable first errors using predicted bit logits. The primary combined scorer retained 1 and 34 respectively. Its direct substitution lost 94 of 125 correct V5 firsts at four starts. Candidate selection needs a separate keep decision.

Failure locus: objective

### 2026-12-11: Issue a protected repair tail

[Canonical placement](../experiments/2026-12-11_discovery_site-choice-issue.md) adds two structures absent from the full primary archive and V5. The complementary queue reaches 223/238 and improves MRR@25 by .00044 [−.00032, +.00130] against search at the same total budget. The geometric list contains all five missing single-end drawings at 128 novel slots. Only two survive nine nominations and the finite key list. Better early placement without harming correct choices remains an open problem.

Failure locus: budget

### 2026-12-11: Compare retained edits and earlier writer evidence

[Fixed edit positions](../experiments/2026-12-11_discovery_edit-transfer.md) show 78/94 no-writes NP hits came from both v13 generators, while v32 guided overlaps on 40/41. Guided priority loses .01436 NP and .03833 Enveda. The historical control retained c2 through its earlier within-formula order. Substituting pre-writer scores and ranks costs .02523 NP in a reduced historical decision. Preserve a distinct writer likelihood and the support of each route in a future held comparison, including its dependence on upstream candidates and parents. The historical decision weights saw every evaluation label.

Failure locus: comparison

### 2026-12-12: Historical guided products outside blind modern portfolios

[41150](../experiments/2026-12-12_discovery_valence-legacy.md) identified 11 of 94 old v13 no-writes natural product targets missing in both 40890 and 41019 before gates. Four were supported only by the guided pass and six by both initial and guided passes. Relative to v13 NW the larger overall deficit is ordering in full competition.

Failure locus: inputs

### 2026-12-12: Nominate singleton public parents from competing proposals

[Guided pass](../experiments/2026-12-12_discovery_valence-guided.md) uses all 80.77M measured donor equations with independent orderings by physical score and proximity to generated or retrieved hypotheses, with additional uncatalogued producers from the broad 40475 prefix.

Failure locus: pending

### 2026-12-12: Conditional transfers on directly edited structures

[41214](../experiments/2026-12-12_discovery_valence-guided.md) max Tanimoto to 12 initial proposals raises measured parent support 33→76/97 synthetic NP holes under a fixed 32-source budget. Across the union of arms, five new masked NP, six new masked Enveda and one genuinely missing reached. Only the six Enveda additions remain inside 128 after physical ranking. [Transfer the earlier training law](../experiments/2026-12-12_discovery_valence-guided-law.md) to this much noisier generated support.

Failure locus: objective

### 2026-12-12: Repeat the ranking comparison on a common composition prior

[41234](../experiments/2026-12-12_discovery_valence-guided-law.md) improved generated NP paid answers from 24 to 37 without recovering any of the five new targets under a mixture of price offsets. The earlier counts stand but the union ordering mixed adjusted and unadjusted precursors. [A corrected comparison](../experiments/2026-12-12_discovery_valence-guided-align.md) assigns a common increment across all parents yielding the same composition.

Failure locus: comparison

### 2026-12-12: Common-precursor control

[41255](../experiments/2026-12-12_discovery_valence-guided-align.md) unified all precursor terms at fixed support. On masked NP generated-only firsts 9→17 using raw mass for all sources and up to 22 applying learned chemistry and ions. Of five new NP four now survive at 128. No new firsts among them, and the lone new genuinely unlisted target never reaches 128. More reliable parent selection does not automatically provide reliable site or source selection.

Failure locus: objective

### 2026-12-12: Entire archived hypothesis comparison

[Transfer](../experiments/2026-12-12_discovery_valence-guided-v13.md) the owner-specific evidence from 41255 to the v13 generated source by exact child graph. Measure ranking, conditional importance of support and how many absent keys can actually be supplied.

Failure locus: pending

### 2026-12-12: Guided agreement on ship_raw

[41274 and 41286](../experiments/2026-12-12_discovery_valence-guided-v13.md) found no new owner coverage from the guided search on v13 and +.000128 RR with a simultaneous interval crossing zero. Of 19 masked misses eight have a one-step reverse witness. Among 17 residual E180 there are just eight viable parents across six targets, all outside the curated subsets. Existing catalogue and generated menus add six E180 even after gating. The sharpest remaining comparison concerns those already ranked proposals.

Failure locus: inputs

### 2026-12-12: Insertion from exact alternative rankings

[Check actual joint ordinal positions](../experiments/2026-12-12_discovery_valence-inserts.md) against v13 and against both unmasked Duplex baselines. Preserve the incumbent head in the primary intervention, admit only generated keys the other reader ranks high enough to justify a paid position.

Failure locus: pending

### 2026-12-12: Displacement relative to v13 and Duplex

[41304](../experiments/2026-12-12_discovery_valence-inserts.md) measured actual paid positions. Half-speed C interleave on v13 brought four new answers but the loss on earlier positions outweighed their credit. On unmasked Duplex with generation there was no additional genuine answer available at the donor top25. The same C-only interleave on catalogue-only Duplex gained .002603 [.000493,.004712]. Shared methods limit what this overlap says about an independent generator.

Failure locus: inputs
