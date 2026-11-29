---
idea: c3-seeded-graph-bridge
title: Refine the actual C3 engine slate with a whole-graph bridge
status: open
since: 2026-11-28
pitch: Train a joint seed-to-truth graph transition on the incumbent C3 outputs and their measured spectral residuals, retaining all original candidates.
---

# Refine the actual C3 engine slate with a whole-graph bridge

## Claim

C3 engines already propose chemically plausible structures from complementary evidence. A supervised whole-graph bridge can use each proposed structure as a starting graph and the spectrum's disagreement with that graph to decide which bonds to preserve and which to change. An unrestricted all-pairs readout can reconstruct bonds, rings and fragments missing from a seed. Keeping the incumbent graphs in the candidate union preserves their oracle reach and exposes the refinements to the same judge.

## 2026-11-28 design and deciding read

Use a signed replay of the deployed engine routes as the source distribution. Record the exact engine checkpoint, route, rank, formula, drawing and its physical spectrum acquisitions before joining a target. Require key-disjoint and copy-disjoint engine exposure for held evidence. For the measured training roster, use out-of-fold or otherwise independently qualified engine outputs with the same per-route caps and formula hypotheses as serving. Include high-ranked near misses and exact seeds at their observed rates. Synthetic corruption can supply a controlled copy curriculum alongside this tape.

Represent seed atom identities and bond orders explicitly, including observed absences. Reindex paired training targets into seed slots by an element-preserving structural alignment using the target only for label construction. Seed-only inference defines the same slots and allows extra formula atoms. Preserve confident seed bonds during early denoising and allow revision across every candidate pair. Retain the original candidates as a separate path so the denoiser can abstain. Compute peak residual and unmatched predicted fragment evidence from the candidate and its measured scans. Supply that evidence with the spectrum, the frozen substructure posterior and admitted analog context. Use supervised clean-graph denoising with an explicit copy target on unchanged pairs, including exact-seed cases.

The next read starts with exact and masked oracle copies, then real donor distance strata. The deciding comparison for a new fit holds the seed slate, formula and spectrum inputs fixed and measures incremental exact-key reach at matched latency. Report the raw graph and repaired lanes, scaffold-disjoint hits, and paired rank rescues and losses. Candidate retention guarantees oracle recall of the untruncated union. The ranker and any final list cap can still lose an incumbent exact hit, so the scoring comparison needs its own paired read. No structure-prior pretraining before the copy and distance diagnostics.

## Attempts

### 2026-11-28: Seeded Pairformer with learned copy residual

Train a three-evaluation full-graph bridge on 236,586 signed fit owners with unchanged targets, positive-bond masks, valence-preserving synthetic switches, measured near analogs and issued AR-proxy graphs. The deployed C3 checkpoint inventories overlap the locked role. The fit used the AR tape as an explicitly in-sample engine proxy and reached its fixed held-loss plateau after 24,000 updates. The model copied 312/768 exact oracle seeds at K1 and recovered 3/56 real near truths after projection, versus 5/56 for the frozen posterior-only baseline. None of the three development gates passed. [Experiment and receipts](../experiments/2026-11-28_specworld_gen-v4-c3-seeded.md)

Failure locus: implementation. The final graph field changed 4,681 correct observed bond labels with an exact seed, including 2,993 added and 1,629 deleted bonds. Positive-only masks exposed missing edge locations and made the synthetic dose curve easier at doses one to three. The real near cohort also contains pairs whose seed-slot alignment exceeds the fit distance cap. The experiment measures this copy and corruption objective and the measured/AR proxy seed mixture.

### 2026-11-28: One-pass keep/change head on the frozen field

With the original seed held fixed, time zero copied 530/768 oracle seeds and time two thirds copied 678/768. Feeding the scheduled sampled states into the late field yielded 312/768. A separately fitted keep/change head with a selection-calibrated threshold and no inference schedule copied 757/768 (98.57%, 95% CI [97.45%, 99.20%]). The next dose rose to 764/768, missing the preregistered monotone gate. On 377 fully observed switched seeds it gained nine exact keys and lost six. [Fixed-point probe](../experiments/2026-11-28_specworld_gen-v4-fixed-point.md)

Failure locus: training-signal. One-pass copy calibration suppressed collateral errors in the frozen field. Positive-only masks still disclosed the edge to fill, and the repair head recovered only 250/1,508 incorrect observed bonds on fully observed switched seeds. The measured net exact gain there remains uncertain. This small probe left the joint field frozen.

### 2026-11-28: Calibrated keep head with three self-fed repair calls

Fit one bridge to a signed V4 mixture of identities, swaps and observed wrong labels, using real fit seed errors to weight the corruptions. At the held-loss plateau, the combined fit copied 736/768 untouched oracle seeds and recovered 146/377 fully observed four-label switches. The switch gain over Gen-v4 was +19.36 pp (paired 95% CI [14.06, 24.67]). On 55 historical W1 queries with a retrospectively selected Writer V5 graph within six edits, the combined bridge recovered zero truths at K16. The parent recovered one raw and two after projection. [Experiment and receipts](../experiments/2026-11-28_specworld_gen-v5-combined-repair.md)

Failure locus: training-signal. The keep head retained 45 known non-exact Writer seeds, including both parent-hit cases. The fit used measured near analogs and issued AR proxy draws alongside synthetic corruptions. Calibration on exact signed identities did not transfer to the historical Writer error distribution. The gated W1 assay leaves the unconditional repair reach on retained seeds unresolved.

### 2026-11-28: Actual clean z_np draft distance after V5 and MSG

Among 131 formula-routed V5/MSG misses, 12 have a verified ≤6-change
clean V5 parent, and 11 already have it at K16 in the deep tape.
The same 12 have a same-formula witness. The full K48 gives 12 near,
60 far and 59 unresolved. All 174 V5/MSG misses give 14 near.
The current geometry input census fails the 25-query witness gate
and assigns no edit or ranking credit.

Failure locus: inputs for witnessed short-draft reach

[Current z_np Writer geometry](../experiments/2026-11-28_ideate-reach_current-z-writer-geometry.md)
