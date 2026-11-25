---
date: 2026-11-25
line: w1-autopsy
arm: forward-complement
status: completed
result: "Fixed .5× family-OOF forward fusion raises diagnostic V3 R4 .41350→.44943 (+.03593 [.03027,.04168], 2,736 W1) and .32289→.36689 (+.04400 [.03634,.05175], 1,713 donor-key-disjoint). Raw LL adds .00597/.00789 and peak readout .01165/.01356."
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

### 2026-11-25 · Measured W1 complementarity

CPU 26145 authenticated both input tapes, reproduced V3 per-bag
ranks, and projected all 351,632 rows from the fit-bound forward
matrix. Each native channel was finite for every projected row.
The lease used 12 wall-s, 6.50 in-scope CPU-s, 1.27 GiB sampled
anon and 2.25 GiB inclusive. No new model fit or GPU work.

| Fixed score | W1 n=2,736 | Donor-key-disjoint n=1,713 | W1 vs V3 | Disjoint vs V3 |
| --- | ---: | ---: | ---: | ---: |
| V3 R4 | .41350 | .32289 | — | — |
| Family-OOF forward | .34748 | .34882 | −.06602 | +.02593 |
| Native forward LL | .31889 | .32007 | −.09461 | −.00282 |
| Native peak readout | .36613 | .36356 | −.04737 | +.04067 |
| V3 + .50 × OOF forward | .44943 | .36689 | +.03593 | +.04400 |
| V3 + .50 × native LL | .41946 | .33079 | +.00597 | +.00789 |
| V3 + .50 × native peak readout | .42514 | .33645 | +.01165 | +.01356 |
| V3 + .50 × explained intensity | .41116 | .32181 | −.00234 | −.00108 |
| Reader-selection oracle, V3 or OOF forward | .50407 | .42682 | +.09058 | +.10393 |

Paired family 95% intervals for OOF fusion are
[+.03027,+.04168] and [+.03634,+.05175]. Raw LL intervals
are [+.00336,+.00869] and [+.00507,+.01083]. Peak-readout
intervals are [+.00894,+.01466] and [+.01015,+.01720].
The .25 and 1 OOF weights yield .43706/.45944 overall
and .35030/.38414 donor-key-disjoint. They were fixed
sensitivities. The .50 fusion exceeds OOF forward itself by
.01807 [+.00161,+.03443] in the disjoint cohort. Against
the stronger native peak readout there, its advantage is
.00333 [−.01198,+.01868].

On the full scope, 132 bags rank their truth in the top 25
only under OOF forward, and 197 only under V3 R4. In the
disjoint cohort the counts are 87 and 85. The .50 blend
ranks 1,875/2,736 and 1,034/1,713 truths in the top 25,
compared with 1,818 and 998 under V3. Enveda C2/sk=F has
the largest broad cell gain, .60770→.69312, +.08542
[+.06813,+.10349]. Forward alone is stronger there (.73054).
The blend gains .06248 [+.02808,+.10150] in NP-member
C2/sk=F, .03381 [+.02187,+.04675] in public-member C2/sk=F,
and .01799 [+.00900,+.02794] in public nonmember C3.
It loses .01260 [−.02627,+.00083] on out-of-role C2/C3
exact truth references.

The continuous LL and peak-readout channels both carry extra
signal. The larger family-OOF increment is for the entire
learned forward score, which includes same-formula and slate
relative features. It does not identify their individual
responsibility or the gain of absorbing peak intensity into
the neural trunk. A guarded teacher/reader comparison should
preserve candidate-level per-peak density and its rival-relative
context. Measure the raw likelihood, peak reader and contextual
aggregation on identical held rows and require the accepted
checkpoint's permutation admission before a serving decision.

[Signed paired score and cell ledger](../../data/tmp/w1_autopsy_20261125/forward-complement/read.json)

### 2026-11-25 · Direct receipt binding

The first receipt's `candidates` role points to the native
packed list because its name collided with the projected row
table. The projected table was verified through the signed
V3 read and actual row equality. Give it a distinct receipt
role and bind the V3 permutation report directly. Repeat the
same read at its registered budget and expect identical ranks
and paired values.

CPU 26157 emitted bit-identical per-bag parquet bytes and
identical scope and cell values. The sealed receipt names
both input rows and the failed V3 permutation control. It
used 6.31 in-scope CPU-s and 1.21 GiB sampled anon.

[Directly bound score and cell ledger](../../data/tmp/w1_autopsy_20261125/forward-complement-sealed/read.json)
