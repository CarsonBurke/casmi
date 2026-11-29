---
date: 2026-11-28
line: ideate-order
arm: writer-physical-aa
status: completed
result: 'Physical NP500 A/A re-key: 4/376 sources change first key, 3 new to the right list; source-weighted RR Δ and mean absolute Δ +.0000063 [0,.0000192]. q, prior and A′ exact on shared finalists.'
topics: writer, metric-key, eval-protocol, shortcut-leakage
---

## 2026-11-28: writer-physical-aa (ideate-order)

### Cycle 24 · Predictions before the read

Treat re-keyed NP500 as two publication runs on the
same physical observation. Restore the perm receipt's
source qid for truth and match its ordered spectrum
list to its signed right source. Verify the perm
native prewriter ancestry is derived from the same
signed right ranking. Compare actual issued base
lists and archived literal finalist slots. Repeatability
on three same-identity W1 replays was byte-exact.
This test changes recipient identity and workflow
lane, while retaining the same ordered measured scan
IDs and frozen native prewriter ancestry. The two
publisher contexts may differ.

Report same first literal, same first metric key,
exact first-key churn, which perm first keys had no
key match anywhere on the corresponding right issued
list, conditional truth RR on both issuances and absolute
RR disagreement. Equal-weight the 376 physical sources
before estimating summary quantities and family intervals.
On literal candidates in the union of both top-three
slots, compare q, formula prior, A′ and F0 where both
publishers recorded them. Count shared key reordering
separately from entries into the right-issued universe.
The truth label is used only to price the read. Do not
count remapped truth RR as an identification null.

Predict P=.60 that the first exact key changes on fewer
than 5% of physical sources, P=.70 that the absolute
source-weighted point RR delta is below .01 and P=.65
that among changed firsts, at least half of the new
winners occur elsewhere on the original right-issued
list. If first-key churn is negligible with shared
evidence parity, kill publication instability as a
general ordering mechanism in this geometry. Material
churn alone cannot explain its cause or improve the board.
Estimate 15–60 CPU-s, floor ~6 CPU-s for projected score
joins and exact key matching, <1.8 GiB anon. Use
priority 2 CPUjob and no fits/GPU.
[NP500 re-key record](2026-11-28_ideate-order_writer-restore-permutation.md) ·
[Same-identity repeatability](2026-11-28_makefast-eval_c2-identity.md)

### Result

The two release manifests share writer and spectrum store
digests, and all 500 source-rekeyed ordered spectrum lists
match their right source exactly. There are 376 distinct
physical sources. Both lanes descend from the exact same
right native prewriter. Four physical sources (1.06%)
change the first metric key, including exactly the same
four literal changes. Three winners are absent from their
paired right issued list and one is a within-list reordering.
That misses the third forecast, which required at least
half of changed firsts to be present in the right list.

Source-weighted original RR is .8115174 and the second
read gives .8115237. Both point Δ and mean absolute
paired RR difference are +.0000063 [0,+.0000192]. Both
magnitude forecasts hit. Among the 1,584 paired finalist
literal coordinates, both lanes have finite q on 1,473,
prior and A′ on 1,414 each and F0 on 1,490. All finite
common q, prior and A′ values are exact. F0 max difference
is .00003052, with three above .00001. Those are
diagnostic differences on the stored finalists, with
no attribution of the four winner changes to the scorer,
the new draws or the rekeyed workflow.

Failure locus: inputs and comparison

Physical repetition under changed recipient identity adds
almost no measured truth-rank error on this NP500 subset.
It cannot explain H1-only restoration gains. The subset
omits 124 original right sources, and the rekeyed
comparison gives neither a fixed-candidate wrong spectrum
read nor an H1 repeat. CPU 29969 took five wall seconds
and .34 GB anon.
[Reproducer](../../data/tmp/ideate_order_20261128/writer-physical-aa.py) ·
[Outcome receipt](../../data/tmp/ideate_order_20261128/writer-physical-aa.json)
