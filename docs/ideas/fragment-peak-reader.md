---
idea: fragment-peak-reader
title: Read structures by matching the measured spectrum to their fragments
status: open
since: 2026-11-28
pitch: "Rank isomers by which fragments explain their observed peaks and which expected fragments are missing."
topics: architecture, forward-model, neural-ranker
---

# Read structures by matching the measured spectrum to their fragments

## Claim

A spectrum reader can distinguish isomers by identifying which candidate
subgraphs could produce each observed ion at the measured collision energy.
The reader learns to assign the observed intensity to compatible fragment
structures, penalize expected ions that are absent, and account for ions
that need rearrangements beyond the enumerated cuts. Train this decision on
exact-identity rivals so that the same observations can arbitrate between
catalogue candidates and newly generated structures.

## Attempts

### 2026-11-28: Native reader preflight

The [Arm A implementation](../experiments/2026-11-28_specworld_specreader-frag.md)
uses sparse formula-grouped attention over native fragment origins and
a soft all-fragment path. Matched ions explain peak intensity, and
unobserved valid variants contribute missing expected fragment mass.
The full-peak packed update replay measured 11.24 ms and 70.72% warm GPU
activity across 4,096 updates on 64 V4 owners.

Failure locus: data. The current archive leaves three-cut
overflow drawings and the full training proposal pools unresolved.
The profile measures execution on the legacy-rival slice. Ranking
accuracy and shortcut behavior on the frozen panels remain open.

### 2026-11-28: Fold 0 update and overflow checks

The [fold 0 debug](../experiments/2026-11-28_specworld_specreader-frag.md#fold-0-optimizer-and-mining-debug)
verified current-model negative selection and finite, changing AdamW
and EMA weights with weight decay disabled. The same update path
worked on native packs containing repaired three-cut truth drawings.

Failure locus: pending. These checks establish execution. The shared
training roster, full V4 fit and held comparisons are still pending.

### 2026-11-28: Sealed three-source fold 0 debug

The [combined-roster check](../experiments/2026-11-28_specworld_specreader-frag.md#shared-fold-0-three-source-debug)
verified CUDA mining and optimizer updates on catalogue, Writer and
edit rivals from the same signed roster. Five captured calls averaged
16.13 ms wall on the 32-owner check.

Failure locus: implementation. The check reused two fixed tiles and ran
zero V4 epochs. A full fit still needs the all-fold seal, compact
acquisition and drawing staging, and a measured live refresh path.

### 2026-11-28: Quarter-data fit preparation

The [quarter-data record](../experiments/2026-11-28_specworld_specreader-frag-quarter.md)
binds the fold 0 drawing and acquisition banks and the locked W1
and SwapGuard replay. The drawing bank has exact three-cut geometry
for every selected proposal. The epoch descriptor census covers
59,741 training owners, with 1,200 separate selection owners.

Failure locus: pending. Input preparation is complete and the live
GPU qualification and plateau fit are queued. Ranking, throughput,
and the shortcut gates still need measurements on this path.

### 2026-11-28: Quarter-data plateau read

The [quarter fit](../experiments/2026-11-28_specworld_specreader-frag-quarter.md#rosterw1-gap-diagnosis)
reached a plateau at epoch 26 and scored W1 MRR@25 .258 against .457
for Forward-v4.0, a paired -.200 [-.224, -.176]. SwapGuard perm
was .111 against the .090 limit. The reader falls to chance under donor
spectra by construction of its null loss. It scores W1 queries at .639
when their pools are cut to ten random rivals. Its deficit to Forward grows from -.07 at four rivals
to -.20 at the full 111.

Failure locus: data and model. The training rivals sit far from their
truths, and half of them are graph edits that the reader already
separates. The reader also loses to 13.2% of the W1 rivals that
Forward-v4.0 ranks below the truth, so it is broadly weaker on W1.
Its donor null is flat by construction and does not show that it reads
the spectrum. Near-first negatives are necessary but not expected to be
sufficient.

The quarter attempt's locus was revised the same day after an
independent review of its gap diagnosis.

### 2026-11-28: Candidate-local isotope availability

W1 C1/C2 M+1 true-spacing support has .02309 of top-five opportunity above mean nearby offsets. H1 is much weaker, and this read provides no candidate-level attribution. Compare exact candidate fragment formulas at the same observed anchor mass before using the channel. [Spacing audit](../experiments/2026-11-28_ideate-system_fragment-isotope-eligibility.md)

Failure locus: pending

### 2026-11-28: Fix the monoisotopic anchor and compare candidate isotope geometry

Among 1,449 W1 and 134 H1 exact packed finalist pairs, one per panel has disjoint natural M+1/mono ratios for a fragment both candidates can explain. Only one supports a visible satellite and none recovers a rank-two truth. [Fixed-anchor audit](../experiments/2026-11-28_ideate-system_isotope-assignment-contrast.md)

Failure locus: inputs
### 2026-11-29: Frozen-Forward anchor with a listwise residual

The [anchored fit](../experiments/2026-11-28_specworld_specreader-frag-quarter.md#2026-11-29-frozen-forward-anchor-and-listwise-residual-stopped-at-epoch-2)
added a gated reader residual to frozen Forward-v4.0's per-acquisition
log-likelihood on near-first rivals. Epoch 1 scored W1-200 .58378
against .58329, a paired +.00049 [−.0025, +.0042]. Epoch 2 scored
−.00068 [−.0019, +.0003] while validation loss rose. Most of the
change came from the anchor scale, which reached 3.12 and then 3.78
while the gate stayed near zero. Over the five-checkpoint Forward
ensemble, the epoch-1 residual added −.00025 [−.0104, +.0100]. Its
scores were uncorrelated with the ensemble's correction (−.018).
Epoch 2's residual added +.0046 [−.0010, +.0126] over the ensemble
while scoring −.00068 on stock. The stack's sign changed between
epochs, and every interval spanned zero.

Failure locus: objective. The frozen-Forward listwise residual learns
only a temperature, and the variance the ensemble removes is not
learnable by a residual head on one Forward.
