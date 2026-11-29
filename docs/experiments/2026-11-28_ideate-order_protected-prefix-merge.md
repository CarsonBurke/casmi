---
date: 2026-11-28
line: ideate-order
arm: protected-prefix-merge
status: completed
result: 'Protect rank one and promote the first unlocked native key: W1 C3 −.01598 [−.02124,−.01086], H1 +.01456 [−.00069,+.03212], NP500 −.00630 [−.00945,−.00333]. W1 C3 union rank-two oracle .05839 conditional.'
topics: decision-layer-2q, writer, board-probes, metric-key
---

## 2026-11-28: protected-prefix-merge (ideate-order)

### Cycle 23 · Predictions before the read

Protect strong published decisions while exploiting
disagreement about the remaining order. Previous restoration
asked whether to take first place away from the publisher.
Earlier slot-fill asked whether newly written candidates
could fill the lowest hypothesis slots. Here the source is
the earlier native shortlist and one alternative occupies
the first unlocked final slot. Preserve the actual 25-key
issuance budget. Test exact released W1 C3, H1 and NP500
right. C1/C2 full issued lists remain unavailable.

Primary lock slot one. Sensitivity locks slots one to
three. The proposed key is the best of the first four
distinct native keys absent from the locked prefix.
Insert or promote it at the first unlocked slot and preserve
relative order of the other issued keys. Remove duplicates.
Drop anything beyond 25. Keep rows lacking an offer as they
were. The control is identical issuance before this move.
No gap, F0, formula, or popularity gate is tuned.

Separate recalls from reprioritizations. Compute the
optimistic unlocked-head allowance from the union of the
original issued list and native prewriter top 25. Give the
true key the first unlocked slot only if this helps and
does not replace a locked truth. Report previously missing
and already reached contributions of this oracle. Also
report the much narrower gross of the actual one-key
offer. Inputs to the rule cannot use either oracle.

Predict P=.70 that frozen one-lock W1 C3 net × .39 stays
below +.01, P=.65 that the W1 C3 one-lock gross from
previously missing truths × .39 stays below +.005, and
P=.60 that the H1 one-lock net exceeds NP500's since H1
has much more gross native restoration opportunity. Kill
the static policy for board advancement if its paired C3
upper at .39 is below +.01 and neither exact transfer
panel has a +.01 point gain. Resource forecast 18–80 CPU-s,
<2 GiB anon, minimum ~8 CPU-s for two-lane slate ranks
and key matching. Priority 2 CPUjob only. No fits or GPU.
[Native publication regret](2026-11-28_ideate-order_writer-placement-regret.md) ·
[Exact C3 restoration](2026-11-28_ideate-order_writer-restore-c3-issuance.md) ·
[Novel bottom-slot append](2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md)

### Result

| Panel | Locked ranks | Actions | Rescues / harms | Net paired Δ [95%] | Gross | Union oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 C3 | 1 | 472 | 12 / 126 | −.01598 [−.02124,−.01086] | .00514 | .05839 |
| H1 | 1 | 104 | 10 / 20 | +.01456 [−.00069,+.03212] | .02360 | .13165 |
| NP500 | 1 | 286 | 3 / 32 | −.00630 [−.00945,−.00333] | .00100 | .03274 |
| W1 C3 | 3 | 600 | 10 / 50 | +.00029 [−.00113,+.00191] | .00200 | .01509 |
| H1 | 3 | 126 | 7 / 19 | +.00483 [−.00100,+.01186] | .00791 | .04561 |
| NP500 | 3 | 409 | 0 / 18 | −.00076 [−.00123,−.00037] | .00000 | .00824 |

The signed parent ranks reproduce per owner. No locked
true rank moved. No original truth fell outside 25.
Rank-one locking newly reaches two W1 C3, two H1 and
zero NP500 truths. The actual W1 C3 gross from these
newly reached truths is .00135, or .00053 at weight .39.
Its missing-only upper allowance anywhere in the union
of top-25 menus is .00338 conditional or .00132 at .39.
The full W1 C3 rank-two oracle is +.02277 [.01915,.02665]
at .39. If the effect applied to genuine absence at weight
.20–.27, its ceiling would be +.01168–.01576.
The actual static policy contributes −.00623
[−.00829,−.00424] at .39. Three locks leave only +.00588
union allowance at .39.

All three forecasts hit. The conjunctive kill condition
does not trigger because H1 has a +.01456 point gain.
Both exact comparison panels outside H1 weigh strongly
against general transfer and the H1 interval crosses zero.
Keep the H1 observation as a diagnostic. The positive
H1 result adds little to board odds without a portable
way to identify a credible alternate.

Failure locus: inputs and objective

Protecting a slot bounds harm to that slot, while the
one alternate's source order produces many small right
tail displacements. The new key coverage is far too narrow.
An improvement would have to recognize and value an
already issued candidate deeply enough to promote it
selectively. The large rank-two oracle uses the true key
to do that and cannot choose the next slot in production.

CPU 29948 stopped on a Polars string-literal comparison.
CPU 29951 was cancelled after inefficient local key
resolution exceeded the first estimate. The shared cache
read 29962 finished in 68 wall seconds at 1.32 GB anon.
A final 15-second replay, 29967, corrected a double .39
scaling in the preliminary intervals and checked the
same point estimates. It used 1.28 GB anon.
[Reproducer](../../data/tmp/ideate_order_20261128/protected-prefix.py) ·
[Outcome receipt](../../data/tmp/ideate_order_20261128/protected-prefix.json)
