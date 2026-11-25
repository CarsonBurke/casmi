---
date: 2026-11-25
line: w1-autopsy
arm: cell-gap
status: completed
result: "K128 V2 gap +.32719 raw and +.28444 nopop over no-RAG on 2,736. On 1,713 donor-key-disjoint bags R4 adds .00079 V2 versus .03461 [.02634,.04301] V3; nopop still leads V3 R4 by .20644. V3 fails permutation .1208 against .1100."
topics: ranker-gbdt, eval-protocol, dev-panels, shortcut-leakage
code: scripts/w1_autopsy/report.py
scratch: data/tmp/w1_autopsy_20261125/
---

## 2026-11-25 · Account for the fixed-slate W1 gap

The [bounded prior read](2026-11-25_bayes-posterior_board-safe-catalogue-prior.md)
could not explain the W1 NP nonmember gap. Its .69892 and .47346 numbers
are the archived LightGBM plus writer overlay. Raw LightGBM was .66252
and .43825 in those cells. The [previous ranker family read](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md)
masked TreeSHAP contributions of base e-m1 on a wider slate. It did not
refit released e-m1:mk and does not measure matched Stage 3 gap shares.

Authenticate the fixed 351,632 W1 K128 physical candidate rows and their
truth metric keys, family labels and archive row ordinals. Bind historical
family-OOF e-m1:mk@300, the exact 28-column nopop refit and the distinct
45-column noprov refit. Read raw ranker and fixed +2q writer overlays as
separate arms. Compare both no-RAG and original R4 Stage 3 V2 reads, with
their exact score, checkpoint, canonical bag, graph and sidecar receipts.
Keep the historical 2,740-query bridge and the latest common 14-query
copy quarantine with 2,736 remaining. Both use the same fixed K128 slate.
The legacy fitted ranker feature values retain wider-list context and
historical upstream guided-pool dependencies.

C2/sk=T means the metric-equivalent truth candidate receives an
archived same-key donor. A distinct flag records any exact candidate
reference in the bag. The R4 archive admitted independent cross-collection
truth references in C2 and C3, so raw R4 is diagnostic outside its
task role. Read the matched pure-analog subset excluding any exact
candidate reference, and a matched role-authorized sensitivity of C1
plus any-exact-free C2/C3. Membership is the signed intersection
of PubChem and COCONUT or LOTUS. It is not a citation-popularity cut.

Partition strict W1 by observed pool (NP, public, Enveda), membership
and C1/C2 sk=T or F/C3. For every real cell report support, expected-tie
MRR@25, paired family intervals and exact whole-panel contribution
n_cell/n_panel times mean gap. Their sum must reproduce the unweighted
full gap. Omitted empty cells contribute zero. Keep unscored and
unsupported queries in the denominator. Register new V3 tapes only
after job 25997 produces both authenticated mode receipts. It uses R4.
R25 and Omni V4 input availability alone give no new W1 rank evidence.

**Prediction.** Exact-reference R4 benefit will concentrate in C1 and
the diagnostic C2/C3 exact-reference cells. A substantial gap survives
both the no-popularity cut and the pure-analog subset. At least half the
NP nonmember raw gap remains with the archived nopop treatment.

**CPU budget.** Baseline alignment, sparse sidecar projection, full-list
writer normalization and grouped rank/bootstrap on the fixed slate
are the only computations. Estimate 9–40 CPU-s (floor 4) and 1.0–1.9
GiB anon (floor .55) under a 3 GiB cap, two CPUs and a 120 s attempt.
The optional V3 tape adds two score vectors at fixed membership.
No new ranking model or GPU pass in this read.

### V2 exact comparison

CPU 26040 verified 351,632 physical rows, 2,736 guarded queries and
2,094 supported truths. It used nine lease-s, 3.97 in-scope CPU-s
and 1.24 GiB peak anon. The historical 2,740-view reproduces the
earlier .61708/.62921 raw/+2q and .28988 no-RAG scores.

| Cohort | N | Raw e-m1 | Raw nopop | V2 no-RAG | V2 R4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All common copy-screened W1 | 2,736 | .61713 | .57438 | .28994 | .35515 diagnostic |
| NP nonmember | 97 | .66252 | .63326 | .30002 | .46074 diagnostic |
| Public nonmember | 598 | .43870 | .44438 | .22091 | .30478 diagnostic |
| No candidate exact donor | 2,017 | .58398 | .53982 | .29222 | .29296 |
| C1 or no candidate exact donor | 2,120 | .59530 | .55186 | .29065 | .30781 |
| C2/C3 exact truth donor diagnostic | 372 | .80893 | .75460 | .33554 | .72535 |

Raw full and nopop leads over no-RAG are .32719 [.30882,.34436]
and .28444 [.26570,.30373] by paired family bootstrap. On NP
nonmembers, .33324 [.24030,.42331] survives nopop. The full
writer overlay increases raw .61713 to .62957 and NP nonmember
.66252 to .69892. On bags with no exact donor on any candidate,
R4 gain is .00074 [−.00144,+.00322], with .24686 residual gap
to nopop [.22476,.26821]. On the role-authorized sensitivity,
R4 gains .01716 [.01194,.02277] and trails nopop by .24405
[.22358,.26617]. The 372 same-key truth donors in the wrong role
gain .38981 [.35068,.43396] on their own denominator, accounting
for .05300 of the full .06522 diagnostic R4 lift.

The largest contributions to the exact .32719 whole-panel gap
are public-member C2/sk=F (.10712), Enveda C2/sk=F (.06346),
public nonmember C3 (.04666), public-member C2/sk=T (.02759),
and public-member C1 (.02084). These five account for .26568.
All 13 observed cells and paired interval rows are in the read.

[Signed V2 cell table](../../data/tmp/w1_autopsy_20261125/stage/read.json)

### Complete crossed cell ledger

Contributions sum across rows to .32719 for full and .28444 for
no-pop. R4 values in C2/C3 cells may use out-of-role exact
references. The signed ledger also carries family intervals.

| Pool | Member | Role | N | Supported | Full | Nopop | No-RAG | R4 | Full gap share | Nopop gap share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pub | no | C3 | 580 | 404 | 0.44176 | 0.44876 | 0.22166 | 0.30691 | +0.04666 | +0.04814 |
| pub | yes | C1 | 133 | 128 | 0.66811 | 0.64879 | 0.23931 | 0.40256 | +0.02084 | +0.01991 |
| e180 | no | C3 | 464 | 111 | 0.19482 | 0.19553 | 0.12024 | 0.11749 | +0.01265 | +0.01277 |
| np | yes | C2/sk=T | 60 | 60 | 0.90479 | 0.77698 | 0.33942 | 0.67351 | +0.01240 | +0.00960 |
| e180 | no | C2/sk=F | 536 | 514 | 0.89870 | 0.86451 | 0.57476 | 0.57606 | +0.06346 | +0.05677 |
| pub | yes | C2/sk=F | 615 | 550 | 0.72895 | 0.62123 | 0.25240 | 0.25398 | +0.10712 | +0.08290 |
| np | no | C3 | 97 | 92 | 0.66252 | 0.63326 | 0.30002 | 0.46074 | +0.01285 | +0.01181 |
| pub | yes | C2/sk=T | 140 | 140 | 0.87375 | 0.77665 | 0.33449 | 0.74741 | +0.02759 | +0.02263 |
| np | yes | C2/sk=F | 53 | 46 | 0.73176 | 0.62611 | 0.12225 | 0.11563 | +0.01181 | +0.00976 |
| pub | no | C2/sk=F | 14 | 6 | 0.21667 | 0.16531 | 0.10119 | 0.07143 | +0.00059 | +0.00033 |
| np | yes | C1 | 40 | 39 | 0.93000 | 0.83378 | 0.18675 | 0.51406 | +0.01087 | +0.00946 |
| pub | no | C2/sk=T | 2 | 2 | 0.54545 | 0.57143 | 0.06250 | 0.62500 | +0.00035 | +0.00037 |
| pub | no | C1 | 2 | 2 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | +0.00000 | +0.00000 |

### 2026-11-25 · Refine the donor identity guard

The R4 packer's `same_key` requires both metric-key equality and
an exact-channel authorization bit. The 2,017-bag V2 result
above is exact-channel-free. A key join to the authenticated
R4 donor ledger found 304 of those bags with at least one
cross-ion or otherwise ineligible identity match to a rival.
The analog branch can see its candidate–donor similarity.
None of the 304 has an identity donor for the truth. The
13 crossed cells keep their original authorized `sk` definition.
The fully identity-disjoint cohort has 1,713 bags. Read it and
the updated C1-or-identity-disjoint sensitivity alongside the
2,017-bag bridge. The fixed candidate universe and refit plan
remain bound to the original stage receipt.

Use the same budget as the V3 cell read and only the signed R4
donor key projection. Adding one sparse membership pass is
subsecond on 351,632 candidates and at most 11,000 donor slots.
The held ranking is unaltered. Prediction is that stricter donor
disjointness still leaves V2 R4 with less than .01 lift and a
nopop gap above .20. Include both no-RAG and R4 gap shares if
job 25997 publishes its two authenticated tapes.

CPU 26110 completed in nine lease-s and 4.57 in-scope CPU-s,
with 1.28 GiB sampled anon. The 304 ledger matches added to the
audit are all rivals. All 351,632 candidate rows are readable.

| V2 scope | N | Supported | Full | Nopop | No-RAG | R4 | R4 gain, paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exact-channel-free bridge | 2,017 | 1,430 | .58398 | .53982 | .29222 | .29296 | +.00074 [−.00144,+.00322] |
| All candidate keys disjoint from donors | 1,713 | 1,183 | .57309 | .52933 | .28853 | .28932 | +.00079 [−.00184,+.00328] |
| C1 or all candidate keys donor-disjoint | 1,821 | 1,291 | .58703 | .54392 | .28701 | .30690 | +.01990 [+.01404,+.02600] |

The nopop lead over R4 stays .24000 [.21781,.26300] on the
strict donor-disjoint cohort. Its key cells include public-member
C2/sk=F (.62584 vs .26126, n=422) and Enveda C2/sk=F (.86672
vs .58522, n=433). The NP nonmember slice shrinks to 23, so
its .48080 vs .10428 is a conditional diagnostic.

[Signed donor identity and V2 cell read](../../data/tmp/w1_autopsy_20261125/stage-identity/read.json)

### 2026-11-25 · Fixed V3 W1 read and admission

Job 25997 published both 351,632-row score tapes from the fixed
9,576-update V3 checkpoint. CPU 26128 verified its physical
candidates, acquisition roster, unchanged Omni V2 backbone,
scoring settings and exact R4 sidecar. The read used 4.30
in-scope CPU-s, nine lease-s and 1.32 GiB sampled anon.
The separate true-permuted-proposal control 25996 fails the
checkpoint gate at .1208 versus .1100, with median permuted
`r_iso` rho .1473. Every V3 result below is diagnostic. The
between-checkpoint comparison includes training changes besides
the donor readout. The within-checkpoint R4 toggle fixes those
changes and tests enabling the recorded sidecar.

| V3 scope | N | No-RAG | R4 | R4 gain, paired 95% CI | No-pop lead over V3 R4 |
| --- | ---: | ---: | ---: | --- | ---: |
| Broader copy screen | 2,736 | .28911 | .41350 | +.12438 [+.11298,+.13586] | .16088 |
| Historical screen | 2,740 | .28890 | .41328 | +.12438 [+.11227,+.13640] | .16064 |
| Exact-channel-free bridge | 2,017 | .29362 | .33165 | +.03803 [+.02980,+.04677] | .20817 |
| All candidate keys disjoint from donors | 1,713 | .28828 | .32289 | +.03461 [+.02634,+.04301] | .20644 |
| C1 or all candidate keys donor-disjoint | 1,821 | .28689 | .34550 | +.05862 [+.04837,+.06896] | .19842 |
| C2/C3 truth has an identity donor | 372 | .32268 | .90036 | +.57768 [+.53625,+.61894] | −.14576 |

V3 increases R4 MRR by .03357 [.02282,.04406] above V2
on donor-key-disjoint queries. The within-V3 R4 increment
there is .05510 [.03629,.07395] on public-member C2/sk=F
(n=422) and .03250 [.02117,.04399] on Enveda C2/sk=F (n=433).
The 372 out-of-role truth identity donors account for .07854
of the .12438 overall R4 increment. With every candidate key
disjoint from its donor roster, the no-pop lead remains .20644
[.18722,.22593]. The admitted V4 rank effect remains open.

The following weighted shares sum to .20363 raw and .16088
no-pop versus diagnostic V3 R4. The signed ledger also
contains the no-RAG shares, totaling .32801 and .28526.

| Pool | Member | Role | N | V3 no-RAG | V3 R4 | Full gap share | No-pop gap share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| pub | no | C3 | 580 | .22312 | .35586 | +.01821 | +.01969 |
| pub | yes | C1 | 133 | .23232 | .46227 | +.01001 | +.00907 |
| e180 | no | C3 | 464 | .11938 | .13729 | +.00976 | +.00988 |
| np | yes | C2/sk=T | 60 | .29384 | .91110 | −.00014 | −.00294 |
| e180 | no | C2/sk=F | 536 | .56968 | .60770 | +.05701 | +.05031 |
| pub | yes | C2/sk=F | 615 | .25500 | .31132 | +.09388 | +.06966 |
| np | no | C3 | 97 | .32682 | .59518 | +.00239 | +.00135 |
| pub | yes | C2/sk=T | 140 | .32327 | .92152 | −.00244 | −.00741 |
| np | yes | C2/sk=F | 53 | .15009 | .17593 | +.01077 | +.00872 |
| pub | no | C2/sk=F | 14 | .06269 | .06626 | +.00077 | +.00051 |
| np | yes | C1 | 40 | .19181 | .67248 | +.00376 | +.00236 |
| pub | no | C2/sk=T | 2 | .02778 | 1.00000 | −.00033 | −.00031 |
| pub | no | C1 | 2 | 1.00000 | 1.00000 | .00000 | .00000 |

[Signed matched V3 cell read](../../data/tmp/w1_autopsy_20261125/stage-v3/read.json) ·
[V3 permutation gate](../../data/tmp/gemini_20261125/stage3_v3/eval/np500_true_perm_report.json)
