---
date: 2026-11-25
line: bayes-posterior
arm: w1-beam-calibration
status: completed
result: "Fixed 550-request Stage 3 V2 posterior lowers absence NLL .92342→.53196 but misses promotion: +.003481 strict W1 MRR@25 [+.001715,+.005513], requested present −.009936, versus native +.008341 and −.018139. Mixed generated competition contributes −.022784 on present requests."
topics: c3-absent-truth, catalogue-prior, shortcut-leakage, eval-protocol
code: src/casmi/absent/posterior.py, scripts/bayes_posterior/beam_read.py
scratch: data/tmp/bayes_posterior_20261125/
---

## 2026-11-25 · Calibrate source mass on the signed live request support

The [exact live policy](2026-11-25_c3-iterate_w1-live-score.md) gains .008310
at its frozen 550-query request budget. It loses .018139 on 322 requested
queries that held their truth in the original slate. Only three truths are
evicted, costing .000137 on the full denominator. The [archive injection](2026-11-25_c3-iterate_w1-beam-injection.md)
selected already-known catalogue misses, so its +.031356 cannot rank a
label-free routing decision. The live tape reaches 47 newly supported
truths, giving a .01709 full-W1 rescue bound with unchanged incumbent RR.
On this request support, +.02 needs a gain among incumbent truths or more
scored requests. The [prior probes](2026-11-24_lead_board-member-advantage-from-nopop.md)
and [evidence-only regime design](2026-11-20_omni-full_a-regime-aware-decision-layer-design-probes-pre.md)
motivate separate calibration with fixed within-source ordering.

Bind the sealed Stage 3 V2 no-RAG control, its corrected acquisition-permuted
K64 gate (.1098471123), the signed unchanged request prefix and the whole-bag
scored replacement lists. Match exact metric keys and physical drawings.
Keep the same 2,750-query archival replay as a checksum. Leave nine exact-key
Stage 3 copied acquisitions and the separately audited V2 backbone query
2603 out of all fit and strict result rows. The strict target has 2,740
queries. Use its signed five family folds, with an exact-key/family-disjoint
train/test assertion. Candidate selection never uses outer labels.

Estimate the source of the damage by successively measuring the original
list, original scores on retained candidates, mixed scores on the retained
subset, and the mixed native list. Decompose on the same 322 triggered
truth-present queries and compare with the 228 originally absent requests.

Fit the natural-list absence probability on the training folds only.
Compare raw absence odds, an affine calibrated raw logit and a regularized
logistic fit with the same raw logit, pre-beam top margin and normalized
entropy. Compute raw logit as z_absent minus logsumexp of original scores
and verify it against the signed P(ABSENT). Use training-fold standardization
and fixed ridge .01 on slopes. Leave donor evidence out of this first read
because archived exact-library context in some W1 slices is not a valid
uniform spectral feature. On the observed requests with any finite new
candidates, use a Beta(1,1)-smoothed training-fold rate of finite generated
truth support among originally absent queries. Assign zero hit mass when
no finite generated candidate exists. Fit one temperature per source using
the same folds, conditional list NLL, and fixed .005 squared log-inverse-
temperature regularization within exp(−4) to exp(+4).

Score the full original DB list with its original within-list score order.
Append the exact-key new candidates using their existing signed mixed-list
scores. Softmax inside each source and distribute 1−p_absent to the original
list, p_absent times the conditional hit probability to generated rows,
and the residual to the unissued outcome. Freeze the original request set
and use archived mixed contexts. Compare unit temperatures and paired
fitted temperatures. Report an incumbent-top-one preservation diagnostic
for the same posterior, with a deterministic tie rule that keeps every
incumbent tied for first above any generated row. Its rescue ceiling is
half the 47-hit bound wherever a finite incumbent exists.

**Prediction.** Expect fold-held absence NLL to fall versus raw odds. The
fixed-DB posterior should reduce the .0181 present loss, with full-W1 lift
+.004 to +.012. For advancement to wider scoring, require at least +.008
full strict W1 MRR@25 vs original control, a positive paired 95% lower bound,
and requested truth-present point loss no larger than .002. Read the point
and interval on strict nonmembers and requested truth-present queries even
when the overall criterion passes. Report expected-tie reciprocal rank,
truth support, Brier and log loss, reliability and exact per-query outputs.
The first objective selects no wider request threshold.

**CPU budget.** One pass binds the small receipt documents and projects
roughly 420,000 score rows. Five small logistic and temperature fits
each reuse the packed score arrays. The analytic floor is about 2 CPU-s
for hash walks, rank/spread calculations, small fits and family aggregation,
and .45 GiB for the projected tables and numerical work. Forecast 8–35
CPU-s and .6–1.1 GiB peak anon. Declare 2.5 GiB, two CPUs and 90 s through
cpujob with CUDA hidden. Focused numerical tests should use under 12
CPU-s (floor 3), .55 GiB anon (floor .35), two CPUs and 1.5 GiB, zero GPU.

CPU 25991 passed four numerical fixtures, including independent source
gauge invariance, outside mass, empty lists, and list-score alignment.
There is one original W1 query without a scored incumbent. Its calibrated
absence is structural, and it remains unrequested with the original rank.
The producer validators from commit `a1ff8737` authenticate the archived
live experiment before its score rows enter the replay.

### Signed read and decision

CPU 25993 ran for eight lease-s, at 5.68 in-scope CPU-s and .90 GiB
anonymous peak. It reproduces the original 2,750-query MRR@25 change
.28983735 to .29814778. Ten copied acquisitions are unrequested. The
strict denominator is 2,740, with all 550 original requests, 322
originally present and 228 originally absent. Exact generated support
reaches 47 of the absent requests. Expected ties and family bootstrap
intervals use the signed original folds and query groups.

| Strict W1 replay | All W1 delta (95% family CI) | Requested present delta | Requested absent delta |
| --- | ---: | ---: | ---: |
| Native replacement | +.008341 [.004529,.012449] | −.018139 | +.125853 |
| Raw odds mass, original DB | −.009529 [−.014773,−.004053] | −.191847 | +.156433 |
| Affine calibrated odds, original DB | +.002379 [.001050,.003969] | −.013183 | +.047212 |
| Margin/entropy calibrated, original DB | +.002310 [.000976,.003892] | −.013612 | +.046982 |
| Calibrated, both temperatures fitted | +.003481 [.001715,.005513] | −.009936 | +.055867 |
| Same with DB top-one protection | +.003299 [.001743,.005111] | −.009159 | +.052578 |

For the original truth-present requests, evicting the tail while holding
original scores raises RR by .005594, including the three lost truths.
Rescoring the retained rows changes RR by −.000949 and allowing generated
competition by −.022784. Their sum is the signed −.018139. On strict NP
nonmembers the best calibrated variant loses .000632 [−.001757, 0],
compared with native −.007806 [−.020841,+.000424]. On strict public
nonmembers it gains .003766 [+.000896,+.007140].

Raw, affine, and margin/entropy absence NLL are .92342, .53630 and .53196.
On the fixed request subset they are 1.74790, .69003 and .68409. Better
pre-beam probability calibration reduces incumbent damage while also
throwing away most native rescue rank. Both ranking thresholds miss.
The wider request tape remains unopened for this policy.

[Signed read](../../data/tmp/bayes_posterior_20261125/beam/read.json)

### Top-one diagnostic correction

The first diagnostic used one floating-point step to cap generated
scores. That step is within the rank reader's tie tolerance, so the
displayed top-one arm is a tie-aware cap and fails its intended strict
leader invariant. Shift the entire generated group below the full
incumbent leader tie block by more than the tolerance. This keeps
generated order and gives the advertised protection. Replay it during
the registered mixed-evidence read with the same inputs, positive-arm
selection, and denominators. The native and other source-mass results
are unaffected.

The raw-gauge replay leaves all four unprotected policy ranks exactly
equal on the 2,740 guarded queries. The corrected protection changes
six query ranks. Its strict lift is +.003099 [+.001698,+.004749], and
requested truth-present change is −.008383 [−.011238,−.005968].
The promotion result is unchanged.
