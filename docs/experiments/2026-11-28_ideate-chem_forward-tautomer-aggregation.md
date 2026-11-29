---
date: 2026-11-28
line: ideate-chem
arm: forward-tautomer-aggregation
status: completed
result: "Family-held max over up to eight exact-key tautomers lowers locked W1 MRR@25 .45740→.45510 (−.00229 [−.00994,+.00547]); NP500 SwapGuard passes (perm .09190, rho .20000). Fails W1 gate."
topics: forward-model, metric-key, eval-protocol, shortcut-leakage
---

## 2026-11-28: forward-tautomer-aggregation (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before evaluating alternate literal drawings

Lock the 132,312 candidates and 327,674 measured candidate/scan
terms in 1,181 W1 bags. Freeze both archived NP500 K64
right and official wrong lanes independently. For each literal
original draw, enumerate one state set with the metric key's RDKit
tautomer rules and keep up to eight unique forms including the
original. Require the exact original competition identity, formula
and net charge. Compute the true key independently of the capped
enumerator. Deduplicate exact drawn forms and score each unique
new form against the same acquisition bag. Reuse identical
archive entries. Validate stock BF16 monoisotopic native14
arithmetic on a fixed copied-original sample.

Forward-v4 conditions on acquisition adduct, polarity, CE,
domain, source and precursor m/z. It aggregates graph
pathways over fragment composition and carrier channels.
It has no observed or externally set protonation-site
coordinate. An explicitly protonated graph would change the
neutral graph and cause the [M+H]+ channel to count a proton
again. Skip explicit protonation-site variants.

Test raw logsumexp, arithmetic mean, max, and normalized
logsumexp as the count-corrected likelihood mixture. Use
stock scores for unchanged and unsupported forms, including
the original exact spelling. Use one owner-level score per
original candidate before ordinary exact-key pooling.
Choose on other W1 molecular families and evaluate held
families, with stock .4573960312 and paired family
95% intervals. Hold NP500 out of selection. Report
both MRR variants and within-query rho from the official
fixed K64 guard with .100/.25 gates. Kill if held delta is
≤+.005 or its lower bound is ≤0. Only then test whether the
state score can stack with the five archived checkpoint
scores, replacing stock by its state aggregate without
rescoring the four other endpoints.

Prediction +.006 W1 (P=.60 positive); P=.30 for the full
W1 gate. Normalize expected form multiplicity because raw
logsumexp may pick strongly tautomerizable rivals with no
gain in relevance. Predict that log-mean-exp or mean is
chosen on a majority of training folds (P=.60). Stock's
wrong correlation may persist even after resolving state
variance. Predict both SwapGuard gates pass (P=.45).
Keep H2 sealed and corpus/copy exclusions fixed.

CPU floor one lookup/parse for each unique literal and a
cache fill once per new fragment record. Forecast 0.2–0.9
CPU-h enumerating and validating, plus 0.2–2.0 CPU-h for
new cached graphs if needed. At most eight CPUs, 5 GiB
including file cache, ~2 GiB anon. Score only the extra
unique candidate/acquisition pairs; initial estimate
0.4–1.1M terms W1 plus guard combined, against 667k
archived original terms. The primary hardware reference is
86–180 seconds for 327,674 terms and up to 4.22 GiB device
reserved on the wrong-view stock scorer. Price final
GPU resources from the sealed CPU witness counts before
submitting. Priority 3 authorized by lead message 4c801bf6.
No training.

[Checkpoint ensemble](2026-11-28_ideate-system_forward-checkpoint-ensemble.md) ·
[Prior alias-only pooling](2026-11-28_ideate-order_metric-key-order-statistic.md)

The external aggregator is the modal choice across W1
training folds. Break ties by W1 aggregate MRR, then the
registered ordering. Verify optional numerical corrections
on W1 anchors before reading any RR. The original stock
likelihood on the same signed graph is the reference.
The metric-level decision stays on the original issued
drawing coordinates. This scores states and does not emit
them as extra keys.

The conditional stack also reports an additive state
correction on top of the fixed five-checkpoint mean,
at weight one in the original LL units. The replacement
arm contributes the same state correction at weight
one-fifth. Neither scale is fitted. Both preserve the
W1 held-family state selection.

### Bound benchmark inputs

The frozen W1 nomination join covers all 132,312 approved
literal candidates. The original NP500 right and official
wrong score tapes each contain 24,787 candidates and
171,915 / 167,285 candidate-acquisition terms. Use their
separately nominated candidate lists. The archived native
packed table predates the current raw verifier rows file.
The signed compact NP500 drawing and key projection
supplies the literal witness instead. The archived device
rebind receipt preserves the original acquisition and row
file identity after remount.

The scoring path requires a contiguous signed owner
segment. An alternate lane can skip many of its owners
without issuing scores for them. Requests keep the
original qid, competition key and exact literal ordinal.
Different forms with the same key travel in separate
lanes and aggregate only once the exact graph scores return.
Original-form and one-state aggregation fixtures pass.

### Preparation cost correction before scoring

The capped enumeration finds 469,239 alternate links across
171,252 literal/key coordinates. The expensive part is independent
exact-key verification. Cache misses require the stereo-free default
enumerator even though the proposal enumerator produces at most eight
forms. With four admitted CPUs the measured early rate is about
110 verified spellings per second. The resulting estimate is roughly
one hour elapsed for verification alone and replaces the initial CPU
forecast. Retain exact verification because capped enumeration can
be asymmetric and can return forms with different metric keys.
The priority-2 CPU job 30092 keeps the same four-CPU, 5 GiB grant.
No alternate score has been read.

### Exact-byte replay and conditional external stack

Native stock's preflight refused the archived peak sidecar because
the enclosing Collator file changed after feature extraction. The W1
and K64 receipts pin the same old and new source hashes as the
existing archive compatibility path. Reuse its digest and physical
array checks. CPU job 30142 binds the exact checkpoint and all three
acquisition populations without CUDA.

The four ensemble members now have signed K64 right and wrong
copies. If the W1 gate passes, score the normalized stock-member
replacement and the full additive state correction on those
archives using the W1-selected aggregator. Refreeze the .100 /.25
SwapGuard thresholds and compare to the fixed five. Predict W1
replacement gain below +.005 even if the stock-only change passes
(P=.65). Predict the replacement also passes the official guard
(P=.65, conditional on the stock-only guard passing). The external
stack adds fewer than 50,000 projected coordinates, one pass across
each of four archived tapes per lane, and no GPU work.

### 2026-11-29 · Sealed preparations and GPU admission

The preparation keeps 467,607 of 469,239 proposed literal-to-state
links after exact metric-key verification. The stock scorer receives
893,989 W1 terms, 519,823 K64 right terms and 499,152 K64 wrong
terms, including 437 sampled stock anchors across the three lanes.
Every requested graph has a supported Forward record. The 24
requests separate same-query equal-key drawings into distinct
scoring lanes. All 1,181 W1 acquisition lists match the archived
physical IDs. The K64 wrong replay uses the same 2,796 donor
acquisitions, with identical conditions, packed peaks and native14
features, as the separately packed wrong archive.

Preparation job 30092 took 15,514 scoped CPU-s and peaked at
3.97 GiB anon. Key verification dominates. The graph pass over
the cache misses took 187 elapsed seconds. The added 1,912,964
physical terms exceed the initial estimate. The exact term count,
the archived replay rate and per-lane capture allowance set a
1,430 s lease, with 5 GiB gpuscope host memory, 6 GiB VRAM and
two CPUs. Replay 30197 runs at priority 3. Reducer 30198 depends
on the sealed score session. Both use the stock checkpoint.
[Preparation receipt](../../data/tmp/forward_tautomer_20261128/prepared.json) ·
[Preparation code](../../data/tmp/forward_tautomer_20261128/prepare.py) ·
[Admission receipt](../../data/tmp/forward_tautomer_20261128/admission.json)

### 2026-11-29 · Numerical control correction before ranking

The first sealed W1 replay part has 87 original-form anchors.
Eighteen differ from the archived score by more than .006,
already enough to fail the full 237-anchor p95 gate.
Its maximum difference is .02445 and its p95 is .01334.
No candidate ranks or alternate-versus-truth outcomes have been
read. Before ranking, replay the exact original for each origin
receiving a newly computed form in all three lanes. Keep the
archived stock score for the original and transfer the
native alternate-minus-native original difference onto that
scale. Continue to use the exact archived score for an alternate
whose literal already has one for this query. This keeps the stock
reference at .457396 and removes between-reader numerical
offsets from each treated candidate. Report copied-original parity
for both passes and the native corrected comparison. An
unmatched origin or a change of signed physical scope invalidates
its comparison. The model, metric, folds and promotion thresholds
remain fixed.

At most the 666,874 stock candidate-acquisition terms need to be
read. Include only origins that have a newly scored form. All
archived acquisition and model checks remain active through
the original request protocol. The baseline replay's lower-bound
work is one lookup per such origin, one per absent exact record
and one likelihood per required physical pair. Pin the actual
lease to the sealed count, using the measured native replay
capacity. This is a numerical control for the authorized stock
intervention and uses the same compute path. It adds no new arms
or training.

The original-form control seals 513,305 physical terms. They use
existing graph-cache rows and took 1.50 scoped CPU-s to prepare.
Jobs 30222 and 30223 replace the old reducer with the matched
native control. The W1 family-held read also stresses each
multistate score by ±.025 in the favorable and unfavorable truth
directions. Keep the fold choices fixed in this sensitivity. The
original maximum-anchor tolerance supplies the scale, with no claim
that all numerical errors are bounded by it.

## 2026-11-29 · Held results

| W1 score on 1,181 bags | MRR@25 | Paired Δ [95% family interval] |
| --- | ---: | ---: |
| Stock Forward-v4.0 | .45740 | |
| Family-held max | .45510 | −.00229 [−.00994,+.00547] |
| Log-mean-exp | .42945 | −.02794 [−.03981,−.01608] |
| Arithmetic mean | .41789 | −.03951 [−.05310,−.02624] |
| Raw logsumexp | .32167 | −.13573 [−.15456,−.11772] |

Five of five training folds select max. It gains 16 first places
and loses 19. The 1,020-family interval crosses zero and the point
estimate is below the +.005 threshold. There are 106,586 multistate
candidates across 1,166 of the 1,181 bags. Max raises 63,849
candidate scores, including 55,302 by more than the largest
observed W1 disagreement between native passes. The failure
persists across all four aggregators. The predeclared ensemble
test stops at the W1 gate.

| Official NP500 K64 | Right MRR@25 | Wrong MRR@25 | Common-row median rho |
| --- | ---: | ---: | ---: |
| Stock Forward-v4.0 | .59727 | .09589 | .20140 |
| W1-selected max | .59871 | .09190 | .20000 |

Right and wrong MRR each agree with their frozen-tail variants
to the digits shown. Both SwapGuard limits pass on the 500 wrong
owners and 9,629 common drawing scores. The +.006 W1 prediction
and the preference for normalized or mean pooling missed.
The SwapGuard result was less likely than failure in the prior
(.45). The joint W1 gate was assigned .30 and failed.

All 437 copied anchors replayed. The W1 alternate-versus-original
native runs differ at p95 .01206 and maximum .03218 after
replacing the archived-to-native comparison. Native p95 across
the two NP500 lanes is .04480 right and .03646 wrong.
The ±.025 W1 stress yields −.08534 to +.10555 under two
deliberately truth-directed perturbations. It moves even
multistate candidates whose max came from the original. This
demonstrates sensitivity to tightly spaced scores and is broader
than a perturbation of the measured alternate likelihoods.

Both GPU jobs completed with no unsupported graph or missing
original; peak reserved device memory was 3.49 GiB for
alternates and 1.82 GiB for originals, with sampled peaks of
3.14 and 2.46 GiB host anon. CPU reduction took 4.61 scoped
CPU-s and 1.19 GiB anon. No fit or H2 read.
[Paired results](../../data/tmp/forward_tautomer_20261128/report.json) ·
[Reducer](../../data/tmp/forward_tautomer_20261128/read.py) ·
[Matched original scorer witness](../../data/tmp/forward_tautomer_20261128/replay-original/prepared.json)

Failure locus: objective. Pooling exact-key neutral tautomers
with fixed arithmetic, maximum, or equal-prior likelihood rules
did not meet the held ranking gate. The tested score has no
protonation-site input or learned physical state distribution.

### 2026-11-29 · Score-noise sensitivity

A post-outcome, label-blind sensitivity keeps the archived
original whenever the maximum native alternate advantage is
inside the copied-original disagreement. Thresholds at the
observed W1 p95 (.01206) and maximum (.03218) produce held
deltas of −.00230 [−.00998,+.00551] and −.00253
[−.01015,+.00530]. At both scales the W1 decision is unchanged.
The wide truth-directed stress therefore describes rank
sensitivity under simultaneous perturbation of many candidates.
Suppressing the small measured state differences does not
explain the gate failure. The exact-state reduction in CPU job
30272 took .66 scoped CPU-s, and a compact-score projection
reproduced both numerical results.
[Sensitivity receipt](../../data/tmp/forward_tautomer_20261128/deadband.json) ·
[Reducer](../../data/tmp/forward_tautomer_20261128/deadband.py)
