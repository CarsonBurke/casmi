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

### 2026-11-28: Candidate-side transport with the original fold-0 roster

Failure locus: negatives. Epoch-one MRR was .52243
on the short reserve and .16129 on the 1,181 W1-disjoint bags where
Forward-v4 scored .45740. A matched-width control over 11 formulas cut
formula-balanced W1 MRR from .688 to .505 when the rivals came from real
W1 formula pools. W1 rival donor coverage moved from .526 to .718. The
reserve cells changed in the other direction. The tiny crossed sample
leaves the query interaction unresolved. The next attempt uses shared
near-first pools and a validation cell with 63 truth-near rivals.
[Quarter-data read](../experiments/2026-11-28_specworld_analog-delta-quarter.md)

### 2026-11-28: Reusable geometry for near-first pools

Failure locus: budget. The signed native-reference cache
built 4,096 scans in 6.24 s and gathered them in 0.81 ms. Direct
recomputation agreed on all 128 checked rows, and both geometry tiles
were byte-identical on 64 routed owners. Full-fold staging throughput
and near-first ranking are still unmeasured. Production staging is
paused pending Arm B's same-pool read.
[Near-first record](../experiments/2026-11-28_specworld_analog-delta-near-first.md).

### 2026-11-28: Near-first fit launch decision

Failure locus: pending. Arm B's W1 score fell from .332 to .271 on the
same 200 bags after moving to the new pools. Under the lead's launch
gate, Arm C retired production staging before fitting. The result
is about Arm B's cross-encoder and training recipe. Analog-delta
transfer on those pools remains unmeasured.
[Near-first record](../experiments/2026-11-28_specworld_analog-delta-near-first.md).

### 2026-11-28: Standalone closeout and residual handoff

Failure locus: training-signal. The original listwise fit transferred
poorly from the short reserve (.522) to W1 (.161 versus Forward-v4
.457). The roster probe implicated rival composition, and the shared
near-first refit gave no reason to launch a standalone successor.
Physical shift direction was detectable on both truths and rivals, with
no resolved exact-key advantage (+.00333 [−.00132, +.00812]). Arm A was
offered this signed evidence as an input to its frozen Forward-v4
residual. The incremental value of that input remains unmeasured.
[Near-first record](../experiments/2026-11-28_specworld_analog-delta-near-first.md).

### 2026-12-06: `GC v6-FullCorpus` — `14.70M` 3-band stratified + same-formula regioisomer N^2 pairs on `711.7k` clean owners

Failure locus: implementation

Scaled `GraphCompletionDecoder` (`17.41M` params, `9.84M` cumulative graphs) on `14.70M` V4+H2-clean N^2 pairs (`13.30M` 3-band stratified cross-formula `Tan in [0.28, 0.95]` + `1.40M` same-formula regioisomers `Tan in [0.45, 0.97]`). Crushed `GC v4` on every held-val metric (`val_mean_v4 0.97703` vs `0.99775`, `wrong_core_wb 0.03087` vs `0.05235` [-41.0%], `spec_gap_real_regio_wb +0.01185`) and lifted live-FP16 standalone `W1 C3/np` by `+8..+9` hits (`50/97` masked, `46/97` v4clean vs `GC v4`'s `41/97`, `40/97`; `0` leaks, `100%` FP16 valid), yet missed the `masked z_np` kill gate (`32-33/204 [15-16H]` vs `GC v4`'s `39/204 [19H]`, `0` foreign) because `wrong_bond_weight=6.0` shifted donor-bond logits down relative to fixed `rewrite_thresholds` and non-AR 12-round pair decoding still produced `0/204` `empty_only` hits on heavy `z_np` without a retrieved compatible core. [GC v6 record](../experiments/2026-12-05_specworld_gc-v6-fullcorpus-n2.md).
