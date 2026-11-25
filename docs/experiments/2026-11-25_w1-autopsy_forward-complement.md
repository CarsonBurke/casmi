---
date: 2026-11-25
line: w1-autopsy
arm: forward-complement
status: running
result: unknown
topics: ranker-gbdt, forward-model, eval-protocol, likelihood-q
code: scripts/w1_autopsy/forward_complement.py
scratch: data/tmp/w1_autopsy_20261125/forward-complement/
---

## 2026-11-25 · Fixed-score complementarity of V3 and forward intensity

The [parent cell ledger](2026-11-25_w1-autopsy_cell-gap.md) seals
V3 R4 on 351,632 physical W1 rows and reports .41350 on the broader
copy mask. The [forward-only refit](2026-11-25_w1-autopsy_family-refits.md)
scores .34748 with the 18 forward columns under family-OOF folds.
Earlier [FCP complements](2026-10-24_legacy_october24-what-the-judge-s-bars-mean-fcp-architecture-and-c3.md)
used different data and scorers. The [guarded forward study](2026-11-24_simdata_matched-forward-read.md)
compared independent model scores on NP500 and H1. This read
tests joint evidence on the exact held W1 candidates.

Evaluate V3 R4, the authenticated forward-only OOF ranker and raw
`fwd_ll`, `fwd_explained`, and `fwd_readout` from the signed ranker
matrix. For each forward signal add its within-bag standardized
value to each V3 logit at a fixed weight of half the within-bag
V3 score standard deviation. Report fixed .25 and 1 weights as
sensitivities for the OOF score and raw LL. Missing forward scores
contribute zero and a constant feature contributes zero. No label
enters this score transformation. This also avoids retuning an OOF
combiner on other folds whose input scores came from fits including
the held families. Report expected-tie MRR@25, paired family 95%
intervals, distinct query rescues and an oracle which chooses the
higher RR of the two single readers per bag. The oracle measures
error complementarity under reader selection.

Primary scopes are 2,736 broader-copy-guarded bags and 1,713
candidate–donor-key-disjoint bags. Also report the historical guard,
NP and public nonmembers, the off-role exact donor cohort, and
all crossed cells. Keep absent truths in every denominator.
Expect fixed fusion to gain .02–.07 overall and .03–.08 on
key-disjoint W1. Enveda C2/sk=F should benefit most from forward
strength. Require positive gains on both main scopes with family
intervals to justify a guarded intensity intervention. The V3
checkpoint failed true permutation at .1208, and its R4 branch
has off-role reference access on some W1 bags. Archived forward
features have historical fit and slate ancestry. This diagnostic
measures frozen score fusion, with training absorption and strict
transfer still to measure separately.

**Admission.** One signed V3/R4 replay and a three-column mmap
gather, followed by grouped ranks and bootstraps, cost an expected
7–25 CPU-s (floor 5) and 1.15–1.7 GiB anon (floor .75).
Use two CPUs, 3.5 GiB cap, 110 s, zero GPU. Focused fixtures
cover forward masking, constant-signal parity and bag-wise scaling
with two CPUs, 1.5 GiB cap and a 70 s attempt.
