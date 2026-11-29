---
date: 2026-11-28
line: ideate-chem
arm: forward-tautomer-aggregation
status: planned
result: unknown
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
