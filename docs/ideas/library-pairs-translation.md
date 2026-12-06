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

### 2026-12-05: SpecDelta v1 — Fragment-Aligned Delta-Spectrum Analog Physics Reasoner

Failure locus: none (shipped; NP500 blend needs similarity gating)

Intersected query-only `SpecEmbed-ANN v3` top-6 V4+H2-clean `library_open_v2` analogs
(strictly masking `metric_key(A) == metric_key(C)`) with candidate fragment-atom bitmasks
(`PackedStore` `frag_lo/hi`) partitioned by Numba WL radius-0..3 multiset atom conservation
(zero RDKit MCS, exact atom-index alignment). Phase 1 zero-parameter diagnostic confirmed
75-89% narrow (98-99% broad) coverage on actual `Fwd6b` errors and causal fragment-atom
localization (`NP500` `sf_auc=0.653` vs `0.505` shuffled-atom control; `H1` `0.549` vs `0.469`).
Phase 2 neural `SpecDeltaNetV1` (`335k` params, `0.72 GiB` FP16 VRAM, trained on `48k` clean
hard same-formula isomer bags + paired SwapGuard permutation loss) passed all 4 strict
`k64 & k128` SwapGuard gates (`perm <= 0.065`, `med_rho <= 0.024`, `z_perm_true <= -0.014`)
and delivered `+0.0577` MRR on `W1` (`13.6%` SF oracle gap closure; `+0.0528` from the
strictly `mu_cons`-free `sdelta_shift_align` head alone) and `+0.0191` MRR on `H1` on top
of `Fwd6b`, with `0.724` `mu_cons`-free `sf_auc` on `NP500` (`+0.00016` uncalibrated blend
on `NP500` where `Fwd6b` has 77-unit scale and lower 40% narrow analog coverage).
Exported pure-physics `sdelta_score` and `sdelta_shift_align` for `Clean Slim-Stack Issuer v2`.
[SpecDelta v1 record](../experiments/2026-12-05_specworld_specdelta-v1.md).
### 2026-12-06: `GC v6-FullCorpus` — `14.70M` 3-band stratified + same-formula regioisomer N^2 pairs on `711.7k` clean owners

Failure locus: implementation

Scaled `GraphCompletionDecoder` (`17.41M` params, `9.84M` cumulative graphs) on `14.70M` V4+H2-clean N^2 pairs (`13.30M` 3-band stratified cross-formula `Tan in [0.28, 0.95]` + `1.40M` same-formula regioisomers `Tan in [0.45, 0.97]`). Crushed `GC v4` on every held-val metric (`val_mean_v4 0.97703` vs `0.99775`, `wrong_core_wb 0.03087` vs `0.05235` [-41.0%], `spec_gap_real_regio_wb +0.01185`) and lifted live-FP16 standalone `W1 C3/np` by `+8..+9` hits (`50/97` masked, `46/97` v4clean vs `GC v4`'s `41/97`, `40/97`; `0` leaks, `100%` FP16 valid), yet missed the `masked z_np` kill gate (`32-33/204 [15-16H]` vs `GC v4`'s `39/204 [19H]`, `0` foreign) because `wrong_bond_weight=6.0` shifted donor-bond logits down relative to fixed `rewrite_thresholds` and non-AR 12-round pair decoding still produced `0/204` `empty_only` hits on heavy `z_np` without a retrieved compatible core. [GC v6 record](../experiments/2026-12-05_specworld_gc-v6-fullcorpus-n2.md).

### 2026-12-05: SpecDelta v2-FullCorpus — Scaled 261.5k Owners + Neutral-Loss & Vanished-Ion Contradictions + Sibling-Contrast Transformer

Failure locus: none (shipped; beats SpecDelta v1 across all panels and passes 4/4 strict SwapGuard)

Scaled `SpecDelta` `5.45x` to `261,528` strictly V4+H2-clean `library_open_v2` owners (`M=8`
query-only `SpecEmbed-v3` analogs, `303` embargoed hard rivals dropped via live `bytes`-decoded
`metric_keys()`), extended the Numba physics kernel to `44` dims (adding conserved/shifted
neutral-loss delta alignment intersected with exact complementary neutral-loss atom conservation
`comp_cons(C \ F)`, plus strong and `+Delta_m` vanished-peak contradictions), and upgraded the
neural scorer to `SpecDeltaNetV2` (`2.64M` params, `4L` Cross-Analog + `2L` permutation-equivariant
Sibling-Contrast Transformer with per-analog within-slate relative centering, `0.60 GiB` FP16
VRAM, `1.20 s` W1). Replacing `w_perm_var=0.15` (which collapsed `606/942` permuted slates to
constant `0.0`) with `w_perm_var=0.0` + anti-collapse hinge `w_perm_floor=0.25` achieved 4/4
strict SwapGuard PASS on both closed-Kuhn (`k128 perm=0.05808`, `med_rho=-0.00520`, `z=-0.00567`,
`93.6%` cov) and registered `table_perm` (`97.1%` cov), and beat `SpecDelta v1` across every panel:
`W1` `+0.06277` on `Fwd6b` (`0.41173`, `16.58%` SF gap, `sf_auc 0.8201`, `+0.03059` MRR on `Fwd6b`
errors), `H1` `+0.02378` on `Fwd6b` (`0.35028`, `+0.0507` `sf_auc` on `Fwd6b` errors), `NP500`
`sf_auc 0.8014` (`+0.0326` vs v1, `mrr 0.21248`, `+0.0336` `sf_auc` on `Fwd6b` errors). Inside
`Clean Slim-Stack Issuer v2.1`, all 3 SwapGuard gates passed cleaner than v1 (`term_right 0.77234`,
`term_perm 0.07782`, `db_rho 0.01070`), lifting `W1 C2` to `0.87145` (`+0.01591` vs `v13`),
`W1 C3` to `0.48269`, `H1 DB u_phys` to `0.64392` (`+0.01100`), and `NP500 DB u_full` to `0.84001`
(`+0.00633` vs `v13`).
[SpecDelta v2-FullCorpus record](../experiments/2026-12-05_specworld_specdelta-v2-fullcorpus.md).
