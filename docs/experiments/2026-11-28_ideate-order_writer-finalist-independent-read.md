---
date: 2026-11-28
line: ideate-order
arm: writer-finalist-independent-read
status: completed
result: "Exact A′+F0 agreement restores one H1 winner without rank gain and four NP500 with +.00067 [−.00267,.00403]. F0-alone H1 +.02642 [−.00519,.06357], NP500 −.00611 [−.01443,.00219]. Dual sign fails H1 target."
topics: writer, forward-model, decision-layer-2q, eval-protocol
---

## 2026-11-28: writer-finalist-independent-read (ideate-order)

### Cycle 17 · Predictions before the read

Publication fields already include A′ and F0 conditional
likelihoods on their actual drawings. Use the exact
native-vs-issued finalist disagreements from cycle 15.
Require equal formulas and finite A′ and F0 on both drawings.
Restore the native winner only if both A′ and F0 independently
prefer it. Compare F0 alone and A′ alone on the identical
coverage. The heads have overlapping inputs and are not assumed
independent in a probabilistic sense. This probes whether
their joint sign serves as a conservative publication check.

Predict P=.60 that H1 dual sign gains ≥+.01, P=.70 that the
NP500 lower CI passes −.01, and P=.70 that the stricter H1
dual sign triggers on fewer than 18 queries. Kill the fixed
rule if H1 gain is insufficient or NP500 noninferiority fails.
No hyperparameter changes relative to the observed signs.
Report oracle support with both fields finite. Expect <10 CPU-s,
under 1 GiB anon, floor one read of the literal slot projections,
without fits or GPU.
[Writer conditional control](2026-11-28_ideate-order_writer-conditional-restoration.md)

### Result

The H1 gain forecast misses. NP500 safety and the small H1
move count hit. All prior exact pairs have finite A′ and F0
(55 H1 and 73 NP500). H1 A′ alone favors reverting twice
with no rank change. F0 alone reverts 34, gains nine and
harms ten, net +.02642 [−.00519,+.06357]. The joint sign
allows one H1 revert with no rank change. NP500 A′ alone
is +.00067 [−.00371,+.00505], F0 alone −.00611
[−.01443,+.00219], and their joint sign +.00067
[−.00267,+.00403]. NP500's fixed joint gate is safe here
because it acts only four times.

Failure locus: inputs

A′ agrees with the published writer choice nearly everywhere
on H1. The v7-fix publication model's other writer head
therefore cannot arbitrate this problem by agreement. F0
looks more useful on H1 but shares the negative NP500 transfer
of PMI and the scaffold-only intervention. One joint test
of native margin and F0 can ask whether they retain independent
benefit while protecting the NP500 winners.
[Reproducer](../../data/tmp/ideate_order_20261128/writer-finalists.py) ·
[Digest receipt](../../data/tmp/ideate_order_20261128/writer-finalists.json)
