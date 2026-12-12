---
idea: absent-peak-evidence
title: Predicted-but-absent peaks disprove candidates
status: open
since: 2026-11-27
pitch: a rival that predicts strong peaks the spectrum lacks is disproved by them; observed-peak-only scoring never sees that evidence
topics: forward-model
---

# Predicted-but-absent peaks disprove candidates

## Claim

Coverage is permissive: on 74 of 100 NP500 queries that every engine misses, the rank-1 rival explains more of the
observed intensity than the truth (80.0% vs 77.9%) while predicting more peaks that are not there. Scores that read
only observed peaks reward a structure for being able to make the spectrum and never charge it for what it would
also have made. The absent predicted peaks are evidence against the rival, and on close isomers (ortho/para) they
are often the only evidence. The right home is a normalised forward likelihood (`shared-lattice-forward`), where
absence is a cost by construction, with the weight learned; a hand-set penalty is a probe.

## Attempts

### 2026-11-27: zero-parameter penalty on frozen Forward-v4.0 (lead, mlq 27824/27828)

fwd_ll - 3 x unmatched predicted intensity: NP500-table .5968 -> .6164 (top-1 +3.4 pp), table_perm .0938 -> .0921,
median rho .2075 -> .1780; fwd_ll + log_seen lifted the H1 E2E blend .3092 -> .3160. But on the NP500 E2E blend raw
fwd_ll (.6842) edged both variants (.6821, .6791), and the weights were chosen and read on NP500. A standalone gain
that the fusion does not keep, from a weight fit on its own panel. Mixed in fusion, per the lead; why the blend
does not keep it is unexplained.

Failure locus: unexplained

### 2026-11-28: exact v7-fix rival coverage

On 87 W1 reached losses matching both keys to the independent v2 peak
assay, median differential observed-peak support is zero. The assay
tracks mass density at observed peaks. It cannot measure unobserved
but predicted emissions. The positional-only rank-one recovery oracle
is +.0270 on the W1 class mix and +.017–.020 if true hidden absences
receive no transferable gain.
[Record](../experiments/2026-11-28_ideate-order_shelf-audit.md)

Failure locus: inputs

### 2026-11-28: positional witness correction

Bind the literal native Stage-2 drawing. One W1 pair moves from
same-heavy-skeleton to positional, yielding 76 positional losses
and a +.02745 class-mix ordering oracle. The absent-transfer
sensitivity remains +.017–.020.
[Record](../experiments/2026-11-28_ideate-order_shelf-audit.md#2026-11-28-attack-result)

Failure locus: comparison

### 2026-11-28: transport the differential penalty to native top two

The archived Forward-v4 penalty applies to five W1 rank-two truths
with exact drawing and owner coverage. Rank rescue is capped at
+.00130 [0,+.00259], and the incremental decision replay loses
−.00074 [−.00239,0]. The earlier positive PP/PA comparisons read
other slates. [Record](../experiments/2026-11-28_ideate-order_missing-ion-transport.md)

Failure locus: inputs

### 2026-12-11: Include weak predicted ions before learned occupancy

[Weak-ion discovery](../experiments/2026-12-11_v33_weak-ion-discovery.md) tests whether both the pre-binning lane filter and the post-binning intensity threshold can be removed within the existing disagreement budget. A low intensity does not imply a low probability of observation. The model can learn this difference only on columns it receives.

Failure locus: inputs

### 2026-12-11: Equal-fill diagnostic on real training spectra

[Weak-ion profile](../experiments/2026-12-11_v33_weak-ion-profile.md) used eight K128 training bags. Both learned occupancy and all-positive intensity had zero weak winners at 486 legacy slots. All 24 new weak winners at cap 64 came from one underfilled bag. After rematching, 20 remained weak. A separate three-scan bag lost 66 packed observations by quota. Changing absent selection cannot restore them. No ranking or generalization read.

Failure locus: inputs
