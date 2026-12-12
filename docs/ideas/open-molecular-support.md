---
idea: open-molecular-support
title: Preserve an independent path to every representable answer
status: open
since: 2026-12-11
pitch: Carry raw acquisition evidence through reversible search and let an unconstrained starting graph compete with retrieval at every decision.
topics: generation, architecture, writer, retrieval-recall
---

# Preserve an independent path to every representable answer

## Claim

For every interface ask which correct identities can still be returned with a perfect continuation. Preserve access to the original acquisitions and a constructive route from an empty graph, so a wrong formula, retrieved scaffold or reference cannot veto the answer. Keep revisable hypotheses over precursor interpretation, formula and missing atoms. Generate whole structures and propose local repairs from the same learned peak and atom relations. Feed unresolved peaks and violated constraints back into the next round. At finite cost spend search according to expected score after writing and reordering. Train the independent path even when the correct answer is absent from all current proposals.

The [open posterior](open-support-key-posterior.md) defines the decision. Here the goal is to keep viable continuations available to the computation and distinguish losing a satisfiable solution from merely making it less likely.

## Attempts

### 2026-12-11: An independent route from a blank structure

[37620–37654](../experiments/2026-12-11_discovery_free-writer.md) ran the learned formula and token decoders without donor context on every query. At 256 draws a question the independent arm found 191/238 masked answers vs 201 with analogs. The five free-only answers were already recovered by search. Both menus covered 236 questions. [The previous legal-path audit](../experiments/2026-12-11_discovery_writer-grammar.md) found 236/236 compatible answers representable, so the vocabulary alone does not explain most losses.

Failure locus: objective

### 2026-12-11: Measured-window routes outside the formula bank

[37728](../experiments/2026-12-11_discovery_open-formula-score.md) added a composition absent from a synthetic V5 bank without displacing any of the three native slots. The adapter scores the caller's inclusive count box around the measured neutral mass. It still depends on the precursor interpretation, box and head vocabulary. Generating a valid graph and choosing among such routes remain unmeasured.

Failure locus: implementation

### 2026-12-11: Conditional decoding beyond the formula bank

[37771](../experiments/2026-12-11_discovery_open-writer.md) produced two valid structures from 64 additional draws for a synthetic off-bank formula, preserving all 512 original draws and ordered proposals. Selected formulas that cannot fit the decoder vocabulary or token limit remain visible with zero draws. This test uses a toy model and separate budgets. No retrieval recall or ranking outcome was measured.

Failure locus: implementation

### 2026-12-11: Preserve the composition escape path

[37646](../experiments/2026-12-11_discovery_open-formulas.md) enumerated 28,646,747 count vectors over 845 measured windows in 1.976 CPU-s. [37767](../experiments/2026-12-11_discovery_open-constraints.md) verified two separately budgeted lists, including uncertain chemical cases, on synthetic data. Neither coverage in the measured windows nor efficacy of the actual graph decoder follows from the count.

Failure locus: comparison

### 2026-12-11: Preserve evidence from the writer beyond its first sixteen structures

[37708](../experiments/2026-12-11_discovery_free-pricing.md) lost .08310 on 31 masked writer-only answers in whole-library evaluation. [37744 and 37753](../experiments/2026-12-11_discovery_density-grade.md) instead used next-token scores on every retained structure the decoder could spell. Standalone native RR was .60457 on those 31 with 14 firsts. The combined fit scored .08546, with zero firsts. This particular pricing method cannot transfer the writer evidence reliably between the measured libraries.

Failure locus: objective

### 2026-12-11: Change the candidate traversal while preserving its graph

[37801 and 37804](../experiments/2026-12-11_discovery_uniform.md) moved the masked formula-only generated-over-catalogue decoy preference from .9947 to .5070. On 839 development owners the fitted joint score improved .01511 over the original spelling but landed within .00021 of Direct. [Matched spectrum swaps](../experiments/2026-12-11_discovery_reciprocal-grade.md) correctly resolved 21 of 22 assignments while solving both individual decisions on only 13.

Failure locus: inputs. Each traversal names one event in sequence space. Neither guarantees a representative drawing or accounts for the search that selected it.

### 2026-12-11: Restore the training traversal on each drawn graph

[37818 and 37820](../experiments/2026-12-11_discovery_canonical.md) matched 34,452 slots across three spellings. Canonical raised standalone member and masked RR by .197 and .393 relative to the common traversal. Whole-library combined RR added .00072 [−.00203,+.00357] over Direct on 839 owners. The decoder alone ranked 13 writer-only answers first. The fitted joint choice ranked zero of them first.

Failure locus: objective. Large effects on likelihood rank can disappear after fitting a price over selected alternatives. Compare direct supervision against the actual competing isomers, while measuring displacement at fixed search support.

### 2026-12-11: Decode a complete graph from an inventory

[The open frontier](../experiments/2026-12-11_discovery_open-frontier.md) corrected a synthetic greedy failure even though every pair's most likely bond was right. A search over whole drawings kept charged and disconnected alternatives. Exact symmetry reduction recovered all 75 ten-carbon trees within 25,122 expansions. Under uniform trees, even an oracle degree histogram can identify at most 10 of 75. Counts of endpoint degrees out to distance two raise that ceiling to 73.

Failure locus: inputs. The oracle counts still collide for some cyclic graphs. A learned source of the inventory, joint evidence and costs on asymmetric real instances remain unmeasured.
