---
date: 2026-11-25
line: bayes-posterior
arm: w1-wider-support
status: completed
result: "Frozen W1 20–40% archive adds 41 unscored newly reached exact truths on 548 guarded requests, bringing the whole 40% profile to 88 and a .03212 strict W1 rescue-only ceiling. 432 extension requests already hold their truth."
topics: c3-absent-truth, shortlist, retrieval-recall, eval-protocol
code: scripts/bayes_posterior/wider_support.py
scratch: data/tmp/bayes_posterior_20261125/wider/
---

## 2026-11-25 · Identify the reach ceiling beyond the scored W1 request tape

The [live nomination archive](2026-11-25_c3-iterate_w1-live-beam.md)
froze 1,100 requests on the original label-free raw absence gate.
The [ranked archive](2026-11-25_c3-iterate_w1-live-score.md) scores only
the first 550. Mixed-evidence ranking misses its gate within those 550.
The remaining fixed requests can answer a support question with no
new generation or model passes.

Verify the full original archive's output digests, exact ranked pre-beam
gate, query acquisitions, nested prefix, rank cap and exact-key anti-join
against the incumbent slate. After binding the candidate roster, join
the signed truth keys and apply the same ten W1 copy quarantines.
Read prespecified original 20%, additional 20–40% and cumulative 40%
support with fixed candidates. Report newly reached exact keys, originally
present/absent request counts and the rescue-only best possible full W1 MRR
gain if existing ranks are kept unchanged. Preserve the original support
of the legacy LightGBM comparisons separately. Do not use the census to
fit or set a gate. Newly issued rows may still fail graph or scorer
admission, so their key count is only a structural upper bound.

**Prediction.** Most of the current 47 new keys lie in the high-absence
prefix. Expect 4–25 further exact keys beyond the first 550; at least
eight are needed to make a .02 pure rescue-only lift possible on 2,740
strict queries. No wider GPU run is authorized by this census alone.

**CPU budget.** One pass over the already sealed 1,100 request ledger,
the original score roster and fewer than 27,500 frozen raw candidate keys.
Use existing signatures and no graph parsing. Forecast 4–14 CPU-s,
floor 2, and .65–1.0 GiB anon, floor .4. Two CPUs, 2 GiB cap, 75 s attempt,
zero GPU.

### Exact support count

CPU 26020 used seven lease-s, 1.07 in-scope CPU-s and .80 GiB peak
anon. The original scored support reproduces all 47 new exact keys.
The 550 additional requests contain two quarantined queries. Of the
548 guarded requests, 432 already held their truth and 41 acquire an
exact-key novel truth through the fixed nominated beam. The remaining
strict denominator is 2,740 throughout.

| Budget | Guarded requests | Newly reached truths | Rescue-only W1 MRR ceiling |
| --- | ---: | ---: | ---: |
| Scored 0–20% | 550 | 47 | .01715 |
| Unscored 20–40% | 548 | 41 | .01496 |
| Full 0–40% nominal | 1,098 | 88 | .03212 |

The +.020 target is structurally possible across the wider roster.
It requires averaging .623 reciprocal rank over all 88 newly
reached truths if incumbent ranks stay fixed. This archive does not
establish that the generated candidates can attain that rate, and
the larger protected incumbent cohort still needs a ranking policy
that meets the measured gate.

[Signed reach read](../../data/tmp/bayes_posterior_20261125/wider/read.json)
