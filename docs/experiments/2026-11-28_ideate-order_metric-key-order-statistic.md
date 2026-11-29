---
date: 2026-11-28
line: ideate-order
arm: metric-key-order-statistic
status: completed
result: "W1 exact native 853,685 drawings / 820,643 keys. Max→log-mean-exp Δ −.00658 [−.00912,−.00232], count penalty −.00987 [−.01421,−.00718]. Oracle removes all multiform false keys +.00905 [.00531,.01874], adjusted +.00760–.00798."
topics: metric-key, neural-ranker, eval-protocol
---

## 2026-11-28: metric-key-order-statistic (ideate-order)

### Cycle 8 · Predictions before the read

A metric key can have several distinct scored drawings. Max assembly
rewards more scored interpretations even when the individual
interpretation scores are exchangeable. The published alias work
verified identity/issuance parity, leaving winner selection open.
Existing route multiplicity evidence can help truths, so freeze
every drawing score and route feature. Pool strictly by the
competition key. Distinct native drawing coordinates are the
multiplicity witnesses, rather than counting repeated rows from
the same route.

On exact v7-fix W1 native Stage 2, reproduce max aggregation.
Compare stable log-mean-exp with temperature 1 in native score units
and a count-only max-minus-log-count placebo. Compute a deliberately
generous all-rank oracle by removing every multiform false key while
keeping every true key. It bounds this kind of downward-only
multiplicity correction, including its opportunity when a multi-form
rival did not win rank one. Keep missing truths in all denominators.
No filters based on the truth in either replay arm.

Predict 75% probability that the oracle is below +.010 on the W1
class mix and 70% probability that log-mean-exp has |Δ| <.003.
The archive score is a ranker logit in arbitrary units, so this
tests one interval scaling and a sign diagnosis. It cannot establish
a normalized chemical ensemble likelihood. If the multiform oracle
cannot reach +.010, kill multiplicity correction as a material
v7-fix W1 intervention. CPU projection 3–20 s, 1 GiB anon,
floor ~1 CPU-s for the two signed ranking projections and keyed
reduction. No fits, GPU, or new draws.
[Alias parity](2026-11-24_iso-kaggle_metric-slots.md) ·
[Route evidence](2026-11-25_w1-autopsy_route-evidence.md)

### Result

The max baseline reproduces the recorded owner RR exactly.
853,685 score rows represent 820,643 keys. The 17,759 multiform
keys touch 1,547/1,713 owners and win on 140. There are 124
truths with multiple scored forms.

The first prediction hits at the point estimate. Removing
every multiform false key and preserving all true scores
recovers +.00905 [.00531,.01874], or +.00760–.00798 if
true PubChem absences contribute zero transfer. The 95%
family interval includes +.01. The second prediction misses.
Log-mean-exp costs −.00658 [−.00912,−.00232] net (26 improve,
42 worsen); the count penalty costs −.00987 [−.01421,−.00718]
(29 improve, 48 worsen). A multi-form true key can legitimately
score well from one drawing, so demotion damages ordering more
than it reduces lottery-ticket wins at this scaling.

Failure locus: inputs

The frozen-score alias correction loses. A physically normalized
state model that adds predictive states could still help by a
different route. The measured oracle applies to corrections
that only reduce observed multi-form scores; it cannot bound
novel protomer spectra. CPU 29860 used .68 scoped CPU-s and
.72 GiB sampled anon. All analysis uses one form per scored
standard InChIKey14 and groups by the exact metric key.
[Reproducer](../../data/tmp/ideate_order_20261128/form-ensemble.py) ·
[Input bindings and result](../../data/tmp/ideate_order_20261128/form-ensemble.json)
