---
date: 2026-11-25
line: w1-autopsy
arm: cell-gap
status: running
result: "V2 fixed K128 gap: raw LightGBM +.32719 and nopop +.28444 over no-RAG on 2,736. R4 adds .00074 on 2,017 exact-donor-free bags; nopop leads by .24686 there. V3 job 25997 is pending."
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
