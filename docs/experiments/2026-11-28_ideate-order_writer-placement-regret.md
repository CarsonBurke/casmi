---
date: 2026-11-28
line: ideate-order
arm: writer-placement-regret
status: completed
result: "Restore the native top key on above-median gap: H1 +.02211 [−.00169,.05063], NP500 +.00133 [−.00201,.00569], W1 2q-only +.00043 [−.00134,.00141]. H1 perfect restoration oracle +.05850 [.02755,.09541]; NP500 .00933 and W1 2q .01354."
topics: writer, decision-layer-2q, kaggle-serving, eval-protocol
---

## 2026-11-28: writer-placement-regret (ideate-order)

### Cycle 14 · Predictions before the read

Separate ranking on the native shelf from moving and adding keys
during final publication. Bind the native Stage-2 order and the
actual completed v7-fix issued lists on H1 and NP500 right.
For W1 separately use the archived held-fold within-formula 2q
scores on the same native shortlist. W1 omits final writer
insertion and is a mechanism comparator only.

Fallback policy: where the top native score gap exceeds the panel
median, restore the original native top key to slot one, keeping
the issued order of all other keys and preserving the native
candidate if absent. This frozen rule tests whether a strong native
margin identifies when writer placement should yield. It retains
alternative generated keys except for any at the output cap.
Compute rank after exact key dedup, including newly displacing a
rank-25 truth. The all-case perfect choice between observed issuance
and this one-key restoration is an oracle, with separate absolute
native preview and final metrics.

Predict P=.65 that H1 fallback gains at least +.01. Predict P=.65
that NP500 fallback is nonpositive. Predict P=.75 that H1 oracle
exceeds +.02. Kill using native confidence alone as a transferable
fallback when sign differs across controls or its scope is too small
to clear +.01. Raw margins are panel-calibrated, not a guarantee
of posterior confidence. Estimated 5–60 CPU-s, 1.8 GiB anon,
floor about 3 CPU-s for frozen shortlist projection and cached key
lookups. No fits or GPU. H2 sealed.
[Archived slot-fill control](2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md)

### Result

The H1 gain and oracle forecasts hit. The predicted nonpositive
NP500 sign misses, although the interval includes zero. All CIs
use paired family resamples. W1 weights are the signed classes.
H1 and NP500 use the native completed issued list and exact metric
keys. The unmodified control RR matches the archived audience.

| Scope | Native preview | Writer order | Fixed restoration gain [95% CI] | Perfect restoration |
| --- | ---: | ---: | ---: | ---: |
| H1 complete issued | .52724 | .48523 | +.02211 [−.00169,+.05063] | +.05850 [.02755,.09541] |
| NP500 right complete issued | .78847 | .82126 | +.00133 [−.00201,+.00569] | +.00933 [.00397,.01600] |
| W1 same-shelf 2q only | .59629 | .61519 | +.00043 [−.00134,+.00141] | +.01354 [.00842,.02283] |

H1 restores 14 native winners, rescues six and harms four.
NP500 restores four, rescues two and harms one. W1 2q restores 24
with three gains and three losses. Fully swapping out publication
helps H1 by +.04201 [−.00073,+.08953], but harms NP500 by −.03279
[−.04723,−.01865]. That full earlier-stage contrast differs
from the head-only restoration. The latter retains written keys
except for any displaced last slot. The H1 oracle describes
a much greater placement problem than the NP500 native order.

Failure locus: data

The fixed intervention has H1-specific upside. The W1 same-shelf
result and NP500 issued cap provide little evidence of +.01
under board transfer. H1's release regression can be investigated
directly without assuming the competition shares its acquisition
and standards populations. Next test whether the two finalists'
writer conditional preference survives subtraction of its
formula-only prior.

MLQ 29904 reused signed native and issued score files. A full
literal-key pass over every top-64 entry exceeded the projected
cost and was replaced with exact truth-sharing and duplicate
checks only on the relevant prefixes, plus exact native top keys.
[Reproducer](../../data/tmp/ideate_order_20261128/writer-regret.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/writer-regret.json)
