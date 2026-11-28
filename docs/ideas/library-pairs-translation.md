---
idea: library-pairs-translation
title: The library is N^2 pairs, not N examples
status: open
since: 2026-11-10
pitch: the library is N^2 pairs: one model scores or writes the query's structure from a reference (structure, spectrum) and the exact formula difference, trained on millions of library pairs
topics: analogs, generation
---

# The library is N^2 pairs, not N examples

## Claim

**The library is N^2 pairs, not N examples** (derived; fact: a novel truth is one exchange from some known
structure for .45 of natural products, and the library holds many pairs of related molecules with both
spectra measured. Related published work: ModiFinder localises one modification from peak shifts). Make
the model's one task translation from a reference: given a reference structure, its spectrum, the query
spectrum and the exact formula difference, score or write the query's structure. Every library pair
within a similarity radius is a training example (millions from hundreds of thousands of spectra), and it
is the test regime for novel truths. Ranking a database candidate is the special case "the edit that turns
the reference into this candidate"; generation is decoding the edit.

Source: [notepad](../history/ideas-notepad-2026-11-23.md); its checks and results moved below the claim.

## First test

- Count library pairs by edit distance, and how often the peak shifts between a pair localise the edit
  (computable now).

## Attempts

### 2026-11-28: Candidate-side analog-delta reader

Failure locus: data

The fixed projected-shift direction carries physical
signal for truth and strong same-formula rivals on W1. The paired
truth advantage over mirrored shifts is +.00333 [−.00132,+.00812],
leaving candidate discrimination unresolved. The initial coverage
loss was an atom-order join error. Binding the native packed drawings
restores local witnesses for 625 of 1,181 truths and 470 rivals.
Learning to exploit preservation, disappearance and appearance remains
untested because the complete guarded hard-negative pools were unavailable.
[Arm C record](../experiments/2026-11-28_specworld_analog-delta.md).

### 2026-11-28: Fold-0 compiled transport debug

Failure locus: pending

Compiled listwise mining and the shared right/wrong transport step
passed the finite AdamW and EMA update check on signed fold-0 sources.
The wider replay used 2.242 ms per update and 31.13% warm GPU activity.
This engineering run selected zero checkpoints and measured no ranking
outcome. Full-slate learning and throughput remain unmeasured pending
the shared three-source roster. [Fold-0 record](../experiments/2026-11-28_specworld_analog-delta-fit.md).
