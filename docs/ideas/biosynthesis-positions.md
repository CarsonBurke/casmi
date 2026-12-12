---
idea: biosynthesis-positions
title: Learn which parts of a molecular graph belong together from possible reattachments
status: open
since: 2026-12-12
pitch: Infer a transferable energy for each whole molecule from which decorations occupy which sites on a shared chemical scaffold.
topics: np-chemistry, catalogue-prior, generation
---

# Learn which parts of a molecular graph belong together from possible reattachments

## Claim

Natural-product families repeat pathways of substitution and skeleton formation. Learn the conditional law of a branch's location from molecules in which its anchor can be exchanged for another chemically compatible position. The alternative retains the formula and both parts, forcing the energy to explain their conjunction. Use the same potential on whole molecules, their proposed edits, or graph completions that have never appeared in a catalogue. In the limit a model can combine precursor and pathway constraints across every possible cut and rejoining, infer where a modification belongs and resolve rivals whose masses are indistinguishable, even when none of those rivals has measured analogs.

## Attempts

### 2026-12-12: Reattach a bridge to a hydrogen-bearing peer

[Positional contrast](../experiments/2026-12-12_discovery_biosynthesis-positions.md) fits the selection energy on signed FIT molecules against generated hydrogen exchanges and against the actual competing isomers.

Failure locus: pending

### 2026-12-12: Real alternatives with the same inventories

[40958/59](../experiments/2026-12-12_discovery_biosynthesis-positions.md) measured .821 synthetic pair discrimination vs .557/.589 on real one-exchange rivals. The joint result with a separate real-competitor energy was −.00561 historical / +.00035 prospective RR. Both matched conditional likelihoods deteriorated.

Failure locus: objective. Inputs also limit the comparison. Exchange groups never identify odds between unrelated skeletons and preserve the entire multiset of atom states. Real alternatives surviving retrieval are more plausible than random positional moves. Training against actual preferred rivals on mixed acquisition FIT also failed to improve the calibrated historical score.

### 2026-12-12: Credit recoverable by resolving attachment ambiguity

[Support diagnostic](../experiments/2026-12-12_discovery_biosynthesis-support.md) bounds truth-directed probability transfer among observed positional alternatives.

Failure locus: pending

### 2026-12-12: Limits of directly comparable attachments

[41004/05](../experiments/2026-12-12_discovery_biosynthesis-support.md) place only .017 of historical C2 NP's .237 within-formula headroom in direct attachment transfers. Whole atom-state multiset matching expands that to .085. The energy chooses the right direction on .474/.526 of close-margin direct comparisons.

Failure locus: comparison. Passing the single attachment test leaves the greater part of the isomer problem open. Atom-state invariance alone still excludes many relevant rival skeletons.
