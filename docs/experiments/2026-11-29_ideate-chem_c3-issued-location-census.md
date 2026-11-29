---
date: 2026-11-29
line: ideate-chem
arm: c3-issued-location-census
status: completed
result: "Exact v7-fix C3 issuance .63606 on 1,146 owners: 604 rank 1, 376 rank 2–25, 26 shelf 26–500, 24 upstream and 116 nowhere. Nominal headroom .08544 in-list vs .03948 no-pool. Held Stage-2 control .35470. Same-formula leaders 374/376."
topics: shortlist, retrieval-recall, c3-absent-truth, catalogue-prior, eval-protocol
---

## 2026-11-29: c3-issued-location-census (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before opening the C3 outcomes

On 1,146 C3 owners predict 305 at issued rank 1, 345
at issued ranks 2–25, 180 in the remainder of the
500-row reader shelf, 95 upstream but off-shelf, and
221 with no exact witness in archived pools. The rough
rank-1 and top-25 counts imply .355 MRR if the weighted
mean RR among ranks 2–25 is .296. Predict at least half
of currently missed truths are reachable on the shelf
or upstream (P=.55). Predict the 23 independently
certified PubChem-absent members have at least twice the
outside-pool rate of the PubChem-present masked members
(P=.65). Predict the plurality of reached masked truths
has a V5 witness and a majority of issued rank 2–25
losses have a same-formula leading rival (P=.60 each).

Use the seven exact v2 v7-fix comparator lanes, independently
certified unmasked membership by competition key and the
signed v2 reader labels. Test ordered issued RR against the
archive. Shelf means the exact ordered 500 slot-fill inputs
before final placement, with one position per physical row.
Honor first eligible occurrence if a key has aliases. An
unissued shelf key at a raw shelf position ≤25 is a placement
miss. Report it separately from shelf positions 26–500 rather
than classifying it as absent or claiming literal position 26.
Keep all upstream truth matches by metric key, and distinguish
V5 writer outputs from guided or edited PubChem molecules
and direct lookup. Preserve multiple source witnesses and
show unresolved flags. A frozen v7 list and its score order
can differ after placement. Report issued leader and all
above-truth rival sources, same-formula flags, and native
top-two and leader-to-truth score gaps with their exact
score stage and coverage.

Size nominal board headroom as .39 × sum of lost
reciprocal-rank credit in a bin / 1,146. No external scale
or transport claim. Also show the .20–.27 genuine
PubChem-absence sensitivity under the separate assumption
that all genuine absence lies in board C3. Use conditional
means in the two unmasked strata, never simulate extra
absent owners. Count an unissued owner at zero RR.

CPU floor one exact issued projection and one narrow streamed
read of wide candidates surviving skeleton prefilter. Expect
15–115 CPU-s and <2.8 GiB anon once candidate coordinate
joins run in bounded batches. Use two CPUs and a 4 GiB cap.
C3 priority does not change the scheduler's priority-2 CPU
admission. No GPU, fits, H2, new inference or board read.
[Present-class census](2026-11-29_retrieval-tail_incumbent-locations.md) ·
[Certified membership](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)

## 2026-11-29 · Exact location and nominal board credit

The 1,146 C3 lists reproduce the archived v7-fix exact-key
issuance with no fallback. The quoted .355 is the **held
Stage-2 control** (.35470) on the signed shelf, before the
writer and issuance. On those same labels, raw Stage 1
scores .22816 and the deployed five-booster Stage 2 scores
.45437. Exact deployed issuance scores **.63606** after
the writer and slot fill. The deployed ensemble uses W1
for fitting, so this census describes location in released
lists and an optimistic ordering baseline. It gives no
held-release comparison between .35470 and .63606.

| Location | PC present, masked | PC absent | Total | Nominal board RR credit | Nominal board RR headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| Issued rank 1 | 597 | 7 | 604 | .20555 | .00000 |
| Issued ranks 2–25 | 366 | 10 | 376 | .04251 | .08544 |
| Final shelf rank 1–25, unissued | 0 | 0 | 0 | .00000 | .00000 |
| Final shelf rank 26–500 | 26 | 0 | 26 | .00000 | .00885 |
| In upstream pool, outside final shelf top 500 | 24 | 0 | 24 | .00000 | .00817 |
| No witness in incumbent pools | 110 | 6 | 116 | .00000 | .03948 |

The table ranks the literal slot-fill rows by the final
answer score. That working set can contain 500 parent
rows plus up to 50 writer candidates. There were five
truths in pre-placement positions 1–25 that fell to
final shelf positions 26–500. The 26 shelf misses include
16 with a native Stage-2 witness. The outside result
covers the final candidate shelf, Stage 2, expanded
ranked pool, and raw stock writer archive. It is relative
to those observed pools.

The nominal decomposition allocates **60.2% of remaining
credit to ordering already issued candidates**, 12.0% to
moving a shelved or upstream key into the list, and 27.8%
to finding a new key. Within the 166 unissued cases, only
50 are already reachable in those pools. The 6/23
outside rate among genuinely PubChem-absent truths is
2.66 times the 110/1,123 rate for masked-present truths.
All 23 remain a small observational stratum. Under the
scenario where .20–.27 of total board weight is genuinely
PubChem-absent and lies within C3, in-list headroom is
.10909–.11771, shelf plus upstream .00534–.00846 and no
incumbent witness .07078–.08219. These are perfect-repair
ceilings. They assume portability of W1's conditional
rates and carry no estimate of achieved board gain.

## 2026-11-29 · Source and rival breakdown

| Reached bin and unmasked status | Graph generated | Incumbent C2 writer | PubChem-flagged | Other or unresolved |
| --- | ---: | ---: | ---: | ---: |
| Rank 1, PC present | 311 | 138 | 0 | 148 |
| Rank 1, PC absent | 0 | 5 | 0 | 2 |
| Rank 2–25, PC present | 111 | 203 | 1 | 51 |
| Rank 2–25, PC absent | 0 | 10 | 0 | 0 |
| Shelf 26–500, PC present | 12 | 10 | 0 | 4 |
| Upstream, PC present | 10 | 14 | 0 | 0 |

Source uses the deepest matching literal row, or the
observed upstream witness when no row is shelved. The
seven base lanes use stock C2. Neither published V5 offer
archive contributes to their provenance. Independently
matched V5 offers at K16 cover 503 rank-1, 254 lower
issued, four shelf, six upstream and **25 of the 116
outside** owners. The full archived prefixes contain 27
outside truths. Only one of the six genuine-absence
outside cases has a V5 K16 hit. Perfect placement of
all 25 incremental K16 keys is at most .00851 nominal
board RR. Both V5 tapes reuse the actual ordered physical
bags and together cover the full W1 roster.

PubChem-flagged describes a row's frozen catalogue flag.
The guided merge discards seed IDs. Exact PubChem seed
ancestry is unavailable for graph-generated and guided
rows, so those sources cannot be claimed as PubChem
derivatives. Keep the unmasked truth certificate
separate from candidate source.

For the 376 lower issued truths, the winner is
**same formula in 374 cases**. Leading rivals are
245 PubChem-flagged, 65 stock C2 writes, 26 graph
generated and 40 other. Both different-formula leaders
are PubChem-flagged. Of the 40 other leaders, 39 carry
the guided flag on the matching Stage-2 row. Across all
1,396 above-truth rival positions, 1,381 are same formula.

Among 152 exact leader–truth pairs scored at both
Stage 1 and Stage 2, median leader-minus-truth gaps
are **1.809 and .884 raw** or **1.786 and .519
within-query SD**, respectively. Stage 2 flips 27
Stage-1 losses in the truth's favor, and six the other
way. All 152 still lose to the issued leader. The
median first-minus-second issued score gap is 1,
the ordinal slot scale. For the 208 issued top-two
pairs with both native scores, the matched raw first-minus-
second medians are .662 at Stage 1 and .592 at Stage 2.
These score stages have distinct scales.

Start with same-formula in-list discrimination. Run
reach in parallel on the 116 no-witness cases, separating
genuinely absent structures from masked catalogue
positives. Moving an existing off-list candidate into
the issue has a smaller W1 ceiling than those two
targets. Rank 1 and pool-miss counts differ markedly from
the preregistered .355-based forecast, because that anchor
was a prewriter held control. The predicted majority
same-formula rival and the higher genuine-absence miss
rate both hold. The predicted V5 source plurality fails.

Successful census 30400 used 53.89 scoped CPU-s,
2.26 GiB anon and 3.81 GiB with cache. The initial
all-owner pool scan was stopped after measuring repeated
cache work. The final scan resolves metric keys in one
pass per lane for owners without a shelf or issued hit.
When one emitted literal has multiple ordinary archived
IDs, attach the highest final score with the deterministic
ID tiebreak. This keeps literal issuance stable and
preserves separate shelf coordinates. No H2, GPU,
additional fitting or board read.
[Exact owner and rival bindings](../../data/tmp/c3_issued_census_20261129/binding.json) ·
[Counts, source splits and margins](../../data/tmp/c3_issued_census_20261129/report.json) ·
[Held Stage-2 comparator](../../data/tmp/c3_issued_census_20261129/stage2-control.json)
