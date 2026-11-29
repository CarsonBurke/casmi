---
date: 2026-11-28
line: ideate-order
arm: writer-margin-forward-intersection
status: completed
result: "High native gap AND F0 gives H1 +.01894 [−.00430,.04733], NP500 +.00033 [−.00298,.00402]. Retains 89.1% of H1 high-gap gross benefit. All three proxy predictions hit; W1 fixed publication and wrong-observation read pending."
topics: writer, decision-layer-2q, eval-protocol
---

## 2026-11-28: writer-margin-forward-intersection (ideate-order)

### Cycle 18 · Predictions before the read

High native gap and F0 alone each recover H1 placement regret
with weak paired intervals, while F0 alone hurts NP500. Freeze
their intersection, using the earlier exact finalist evidence
and original unlabeled median-gap flag. Restore the native
winner only where both strongly separated Stage 2 and higher
native F0 support it. Compare the overlap of positive and
negative RR changes with the two marginal rules. The maximum of
these alternatives is an oracle, not a served selector. No
further policy search after the result.

Predict P=.70 that the conjunction's H1 gain exceeds +.01,
P=.75 that NP500 lower CI passes −.01, and P=.65 that it retains
at least half of the H1 high-gap marginal's gross benefit.
Kill the combination if H1 or NP500 misses their gate. Even if
both pass, it is a stress-panel result without a W1 fixed
publication test. Expected under 10 CPU-s, .6 GiB RSS, floor
roughly .2 CPU-s to join already scored owner rows. No fits/GPU.
[Native-gap control](2026-11-28_ideate-order_writer-placement-regret.md) ·
[F0 control](2026-11-28_ideate-order_writer-finalist-independent-read.md)

### Result

All three forecasts hit. The conjunction restores ten H1
keys, five gains and three harms, giving +.01894
[−.00430,+.04733]. Gross +.02652 retains 89.1% of the original
high-gap gross .02976. NP500 restores three, one gain and one
harm, +.00033 [−.00298,+.00402]. H1 union gives +.02960
[−.00265,+.06750], while NP500 union gives −.00511
[−.01345,+.00364] and violates the transfer bound. The two
signals do have partial complementarity, but combining them
by union transfers H1's unfavorable safety behavior. The
intersection largely retains high-gap behavior.

Failure locus: none

The intersection passes the registered point magnitude and
NP500 noninferiority tests. The H1 paired interval still
crosses zero, there is no exact W1 issued comparison, and
the NP500 wrong-observation lane is untouched. This is enough
to test the archived permutation safety next. It is not a
+.01 board estimate or independent confirmation of an H1 gain.
[Exact pair gates](../../data/tmp/ideate_order_20261128/paired-writer-gates.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/paired-writer-gates.json)
