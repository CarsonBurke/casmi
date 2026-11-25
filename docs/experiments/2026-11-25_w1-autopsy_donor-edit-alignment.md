---
date: 2026-11-25
line: w1-autopsy
arm: donor-edit-alignment
status: completed
result: "On 97 W1 NP nonmembers, R25 formula-exact one-edit reaches 21 truths, seven via ≥2 distinct donors (R4 10/0). Single-witness bonus −.00547. Second-owner confirmation +.04004 [.00921,.08165] over max Flash × Morgan, +.00905 [−.00090,.02302] over Flash⁴ mean, late diagnostics."
topics: analogs, generation, metric-key, eval-protocol
code: scripts/w1_autopsy/donor_edit_alignment.py, scripts/w1_autopsy/donor_edit_read.py
scratch: data/tmp/w1_autopsy_20261125/donor-edit-alignment/
---

## 2026-11-25 · One-operation reach from measured R25 donors

The [historical route study](2026-11-21_ranker_route-evidence-without-the-count-read.md)
uses archived catalogue generation counts. The [mapped-fragment study](2026-11-24_analog-ctx_mapped-fragments.md)
found weak K3 peak localization on guarded near-isomers under one
atom correspondence. This diagnostic asks whether a different
structural signal, a short exact graph path from a physically
measured donor, supplies independent ranking evidence. The
[mainline Flash pack](2026-11-25_iso-rag_v4-flash-analog-readout.md)
provides raw entropy and matched Morgan similarity for the same
physical donors and W1 candidate drawings.

Use all 97 NP nonmember W1 bags under the broad copy guard.
Bind their exact K128 candidates, graphs, owner keys and donor
positions to the signed W1 and R25 receipts. Globally exclude
the metric keys of all truths in the target W1 families from
the reference donor population. Exclude candidate self-key
matches for every score. Use the same remaining measured,
positive-Flash donor positions for the graph and Morgan
controls. Report the R4 prefix and R25 when scopes permit.
This guards the declared W1 families and known copies. It
inherits the broader archive and remains a W1 diagnostic.

Use the 11 historical guided operations in the existing
generator. An operation is eligible only when its signed
formula delta reaches a nominated formula. No truth target
selects candidate formulas or operations. Dispatch each
distinct donor drawing and operation once through the shared
edit cache and join projected products by exact metric key
and candidate formula. Count raw hits, distinct donor owner
keys and distinct operations per candidate. Read how often
the truth has ≥1 or ≥2 donor owners, including misses in the
97-bag denominator, and report corresponding rival incidence.

Use `max(Flash × Morgan)` and the Flash⁴-weighted Morgan mean
as controls. Compare exact donor-owner count and the fixed
addition of .50 times the strongest witnessed Flash score
to the max-Flash-Morgan control. No fitted weights. Report
expected-tie MRR@25 and paired family intervals. A positive
proof of broad consensus needs more than typical one-owner
coverage. Expect sparse coverage from these exact measured
founders, no more than 15 supported truths and few with two
owners. This measures a direct one-operation signal. MCS,
two-edit search and the historical seed-density mechanism
remain separate questions.

**Admission.** Maximum 2,425 donor slots before guard and
26,675 operation checks. Formula filtering should dispatch
hundreds to a few thousand distinct cached tasks. Reuse the
existing product cache and compute metric keys only after
the shared composition/skeleton gate. Read one signed
~571 MiB feature map plus its small ledgers, projecting data
only for the selected bags. Expected 25–320 CPU-s (floor 8),
.9–2.8 GiB peak anon (floor .65), four CPUs and 4.5 GiB
cap with 450 s attempt, zero GPU. The primary read consumes
the full target cohort. Fixtures, if added, use the existing
two-CPU, 1.5 GiB cap and 70 s attempt.

### 2026-11-25 · Exact measured-donor read

CPU 26190 found 21/97 truth keys reachable from at least one
measured R25 donor and seven reachable from at least two,
on 92 truth-supported bags and 12,416 physical candidates.
The first four slots reach 10 truths with one or more donor
owners and zero with at least two. Across all R25, 595/12,416
candidates have a witness and 66 have at least two owners.
The candidates include their truth rows.

| Score | NP nonmember MRR@25 |
| --- | ---: |
| Max(Flash × Morgan) | .22135 |
| Flash⁴-weighted Morgan | .24066 |
| Distinct exact one-edit donor owners | .12258 |
| Max(Flash × Morgan) + .5 × best witnessed Flash | .21588 |

The fixed witness increment is −.00547 [−.04063,+.02582].
There were 2,291 observed positive-Flash donor slots across
96 bags and no observed overlap with the 224 blocked W1
family truth keys. Formula compatibility issued 194 routes
from 190 distinct drawing/operation tasks. These emitted 2,120
distinct product drawings, 609 sharing a nominated key before
the bag, formula, and owner joins. The CPU lease took eight
wall-s, 6.20 in-scope CPU-s, .39 GiB anon and 4.28 GiB
inclusive. The wide file hashes drive its page cache.

[Signed measured-donor witnesses](../../data/tmp/w1_autopsy_20261125/donor-edit-alignment/read.json)

### 2026-11-25 · Distinct-owner consensus check

The first fixed witness bonus treats a single donor as
sufficient. Test the specific independent-owner hypothesis
using the same signed witness rows. Replace its increment
with .5 times the second-strongest distinct owner's Flash
value, zero if fewer than two owners. Keep the same original
Morgan baseline and weight. Measure raw route multiplicity
against distinct owner incidence and count distinct edit
operations. Report this late mechanistic contrast separately
from the primary test. Expect a smaller intervention and
uncertain effects with only seven multiply witnessed truths.
One signed rank read, floor 1 CPU-s and .3 GiB anon, forecast
2–8 CPU-s and .4–.9 GiB anon. Use two CPUs, 2 GiB cap, 75 s
and zero GPU or graph generation.

CPU 26197 found .26139 with the distinct-owner requirement,
+.04004 [+.00921,+.08165] over the matched max-Morgan
baseline. Across physical candidates, 69 have two raw route
rows but 66 have two owners. On truths those counts are
eight and seven. This result favors confirmation over the
single-witness bonus on this small W1 diagnostic.

As a late sensitivity, retain the same fixed second-owner
increment with the already reported Flash⁴-weighted Morgan
comparator. Count gains and losses by query, and measure
how much mean lift comes from the seven confirmed truths.
Use the same CPU budget and signed witnesses, with no new
selection or graph operations. This is sensitivity on the
same 97 bags after the max-Morgan result.

CPU 26198 reproduces the original controls and the max-Morgan
increment. For max-Morgan, five of the seven confirmed truths
improve and zero queries lose RR@25. The entire .04004 gain
comes from confirmed truths. The weighted-mean comparator
changes .24066→.24971, +.00905 [−.00090,+.02302], with three
gains and two losses. Its seven confirmed truths contribute
+.00997 before rival effects. The signed witnesses include
10 operation types. Group moves account for 436 witness rows
and attachment for 251, across truths and rivals.

The same measured donors carry a sparse candidate-specific
exact graph signal, especially when a second distinct owner
agrees. The lift is sensitive to the Morgan aggregation.
Both confirmation reads are late W1 diagnostics. They justify
testing a zero-initialized second-owner channel on frozen
guarded rivals. Use a formula-exact edit certificate and the
raw Flash strength of the second owner, with separate donor
and founder multiplicity. Require incremental gains over a
strong weighted Morgan control on independent clean panels
before a learned readout or serving decision. The evidence
does not assign the historical catalogue route gain to this
channel or measure MCS and two-operation paths.

[Distinct-owner comparison](../../data/tmp/w1_autopsy_20261125/donor-edit-alignment/consensus.json) ·
[Morgan-control sensitivity](../../data/tmp/w1_autopsy_20261125/donor-edit-alignment/consensus-wide-controls.json)
