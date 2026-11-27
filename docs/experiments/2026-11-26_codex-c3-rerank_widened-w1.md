---
date: 2026-11-26
line: codex-c3-rerank
arm: widened-w1
status: completed
result: "Guarded 50% routing with K16 verifiers lifts full W1 .69240→.71165 (+.01925 [.01460,.02435]) and disjoint .66206→.68614, with zero top-25 evictions and 0/154 H1 admitted. Selection-negative fallback .71173."
topics: c3-absent-truth, eval-protocol, writer, shortcut-leakage
code: scripts/c3_rerank/widen.py
scratch: data/tmp/c3_rerank_20261126/widened-w1
---

## Prediction and decision

Freeze the complete W1 pre-insertion ABSENT gate ranking by descending
finite score and ascending qid. Use deployment budgets 550, 962 and 1,375
from the 2,750 original requests. Use the signed strict projection for all
reported metrics (2,736 bags, intact 1,371,319-row +2q archive).
The strict prefix has 549 queries. The 20–50% suffix has 822 and the
20–35% suffix 410. The previously decoded 892 queries include only
384 of the 962 and 506 of the 1,375 new request universes. The archive
selected all 531 parent misses, 111 prunes and 250 present controls
using outcomes. Its blind top-1 formula recipe is a decode reference.

Generate the complete 822 suffix with analog_v4_24k, 512 draws on the
highest K128 formula by max archived full_analog_mixed. Use 3 library
waves, four single DB seed waves and one four-seed wave, fixed Q32.
No truth formula or outcome-sampled decode. No usable formula means
no proposal. Canonicalize unique spellings once, remove full-parent
metric keys, and nominate the 16 highest conditional sequence-score
keys. Score this physical context with certified Omni V4 FP16 and E2E
v7 without RAG. Use the existing acquisition guard, exact signed scans,
zero own-scan copies or fit-role overlap on the forward readers, and
the independently certified writer build. Keep the 20% candidate,
slot and action policy fixed throughout. Fit suffix placement in the
five pre-existing family folds. Compare writer-only and matched
verifier-aware placement. Evaluate strict, disjoint, C1/C2 drag,
calibration, and explicit top-25 evictions on all 2,736 bags.
H1 must stay 0/154 admitted under the same acquisition predicate.
The incumbent W1 ranker and the formula and ABSENT tapes are frozen
historical inputs. Their training folds are independent of placement.

The 822 new strict requests contain 143 parent absences. Even recovering
every one at rank one yields at most +.0523 MRR via that mechanism;
on the 35% prefix the corresponding 76 misses cap this at +.0278.
Predict +.008–.022 net W1 from the 50% budget over guarded writer
(.69035) and positive disjoint lift. Require zero C1/C2 top-25 truth
evictions to advance. The .715 goal requires either large held-family
rescue rates or a material contribution from beyond-top-25 truths
with a parent candidate. Also score delta to the actual K16 E2E W1
anchor (.69240). Compare +2q parent .65619. Stage no submission.

## Compute

One exact decode per suffix request, 420,864 trajectories maximum.
Measured 26948 produced 627,968 blind trajectories in 322.65 useful
decode wall s, with total 461.26 s including the oracle stage, seed-bank,
checkpoint and tape write. Predict 220 GPU-s lower bound for this
schedule, 250–400 s wall, 7.9 GiB device and 2.7 GiB host peaks.
Declare 10 GiB VRAM, 3.6 GiB host, four CPUs and a 10m lease.
CPU build estimates .20 CPU-h floor .07 and 2 GiB anon floor 1 GiB
for validated draws, label-free incumbent subtraction, native geometry
and exact edge counts. CPU pack/read use four workers and 5 GiB cap.
GPU reader useful-work floor 23 s, forecast 65–410 s wall from physical
K16 predecessor including graph compile, 3.5 GiB device, 3.9 GiB anon.
Use up to 4.5 GiB device, 5 GiB host, 10m. CPU OOF and replay estimates
.025 CPU-h floor .008, 1.6 GiB anon and 3 GiB cap.

[Writer portfolio and sampled reach](2026-11-26_writer-analog_w1-c3-rescue.md) ·
[Full-parent W1 placement](2026-11-26_codex-c3-open_w1-c3-oof-placement.md) ·
[Physical K16](2026-11-26_codex-c3-rerank_physical-k16.md)

### Prespecified supplemental reads

Measure archive-only exact-key reach within the score-ranked suffix
before opening the new draws. This ceiling uses the sampled tape and
an oracle slot-one action for each reached parent-absent query after
the acquisition filter. Present controls are excluded from the ceiling,
so their outcome-selected availability cannot estimate action cost.
Compute allocation is one metadata join and one parent-key projection
(.006 CPU-h, floor .002, under 1 GiB anonymous memory).

Report held query-softmax NLL and Brier with the explicit noncandidate
outcome. Determine top-16 and all-draw novelty ceilings on the complete
new tape. The fixed verifier displacement multipliers 2× and 4× are
sensitivity diagnostics. Keep the fixed 1× primary and show all measured
evictions. Parameter tuning does not read held outcomes.

### Route and custody

CPU 27093 sealed all 822 strict suffix queries with a blind formula
and exact physical acquisitions. All 822 retained scan lists match
the first up to nine scans in the frozen W1 physical ledger. The
measured-CE/instrument guard admits 341/410 strict suffix requests
at 35%, and 681/822 at 50%. The original guarded prefix is intact.

CPU 27110 audited the writer lineage on these 822 requests and
1,965 distinct physical scans. No measured-fit truth keys, raw
fit scans, positive S1 targets or same-key analog donors overlapped.
C3 truths had zero unblocked exact literal prior rows and zero
synthetic inventory rows. Existing C1/C2 truths had eligible
catalogue prior rows (44/54 C1 and 375/447 C2) and synthetic inventory
(39/54 and 234/447). Eligibility alone cannot identify optimization
draws. S1 selection contains 15 exact truth keys as negatives for
other queries (one C1, 10 C2, four C3). Prespecify a sensitivity
with these 15 removed from suffix fit and issuance while preserving
the original 2,736-query denominator and immutable prefix.

CPU 27111 measured the outcome-selected tape on frozen score ranks.
Among guard-admitted parent absences, blind top-1 reaches 52/68 and
92/127 at K16 in the 35% and 50% budgets. The latter gives a .72603
strict oracle over the .69240 physical K16 prefix, and 74/92 reached
truths are in the disjoint panel. The 35% corresponding oracle is
.71141, so .715 at that budget would need additional recovery from
truths already in the parent. Blind top-3 reaches 55 and 97 under
the same K16 restrictions. These ceilings give every reached truth
rank one and omit displacement costs. They use archived draws.

[Writer lineage](../../data/tmp/c3_rerank_20261126/widened-w1/writer-lineage.json) ·
[Archive ceiling](../../data/tmp/c3_rerank_20261126/widened-w1/archive-bound.json)

### Serving budget envelope

For the 400-query placeholder, 50% routing requests at most 200
bags, including 80 legacy requests and 120 additions. Keeping the
legacy 80-draw prefix plus 512 per addition gives 67,840 draws.
A K16 verifier on all requests reads at most 3,200 molecules. The
historical Kaggle v7 run took 14,080 s, leaving 18,320 s in a 9 h
slot. With a 1,200 s allowance for extra setup, the whole added
decode and rerank stage can use 85.6 s per routed bag on average.
The local comparison is .362 s of online writer work per bag for
the wider 704-draw archive and .081 s warm K16 verifier work.
Even a sensitivity of 20× those local rates plus the setup
allowance totals 1,200 + 200 × 20 × (.362 + .081) = 2,972 s
added on that placeholder. This is capacity arithmetic with an
older T4 baseline and local rates. Exact T4 decode dispatch,
peak memory and same-precision reranking remain unqualified.

[Completed T4 v7 profile](2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md)

Independently materialize the primary and displacement-sensitivity
suffix actions with the full W1 tie evaluator. Check each per-query
RR against the analytically placed replay. Reuse the independent
slate assembler from the frozen prefix study. CPU cost is one full
parent pass and nine touched-query insert reads (floor .002 CPU-h,
estimate .01 CPU-h, under 1.3 GiB anon).

### Queued decode

27094 was cancelled before it started. The replacement 27115
freezes the same 822-route plan and configures the CUDA allocator
before computing the DB seed emissions. The independent native
preflight verified all 3,278 distinct seed identities, the 822
guarded analog requests and all 1,965 raw acquisitions. No suffix
truth or acquisition overlapped either neural verifier's audited fit
or validation roles. K16 reuses the original true-width native
reader contract. CPU 27116 passed all 10 rerank tests.

### Decode and exact-key preparation

27115 completed all 420,864 blind draws, with .9966 completing the
grammar. There were 1,849 graph-backed DB seed contexts among 3,278
distinct seed IDs. Seed simulation took 136.3 s and the eight sampled
waves took 278.8 s. The whole lease took 447 s at 40% GPU busy,
9.0 GiB device peak and 2.5 GiB anonymous host peak. The fixed budget
and identical rule on all 822 routes were preserved.

To avoid canonicalizing every spelling after nominal rank 16, resolve
draws in descending score until 16 distinct, formula-valid keys survive
the full parent anti-join. Use cached keys with a text/skeleton gate to
count all same-key supporting draws. The reader sees the highest scoring
exact spelling for each nominated key. Audit the untrimmed truth reach
after the raw tape and K16 shortlist are signed, via the same exact
text/skeleton key lookup against the held truth drawing. This measures
all-draw reach even though nonmatching lower-scored keys have no rank.
Truth geometry enters this late reach count only. The writer arm and
verifier arm use the same fixed K16 pool.

### Results on the complete strict parent

All rows use the same 2,736 strict W1 queries, 1,371,319-row
incumbent source, family folds, acquisition guard and physical
K16 writer–E2E prefix. The 35% and 50% budgets add 410 and 822
strict requests. The primary, verifier 50%, issues 999 keys in
451 of 681 eligible suffix bags. It issues 85 exact truths.

| Suffix placement | Routing | Strict W1 | Disjoint W1 | Suffix truths issued | Top-25 truth evictions |
|---|---:|---:|---:|---:|---:|
| Frozen writer–E2E prefix | 20% | .69240 | .66206 | — | 0 |
| Writer only | 35% | .70299 | .67523 | 48 | 1 C2 |
| Omni and E2E | 35% | .70350 | .67606 | 51 | 0 |
| Writer only | 50% | .71011 | .68414 | 83 | 1 C2 |
| Omni and E2E | 50% | .71165 | .68614 | 85 | 0 |
| Omni and E2E, 2× displacement | 50% | .70592 | .67933 | 84 | 0 |
| Omni and E2E, 4× displacement | 50% | .70500 | .67783 | 84 | 0 |

Versus the physical K16 prefix, the primary adds +.01925 strict
(family 95% CI [.01460,.02435]) and +.02408 disjoint
([.01784,.03099]). On the frozen guarded writer-only prefix, the
same suffix actions lift strict .69035 to .70960 and disjoint
.65937 to .68345. The primary reaches .71165 versus the brief's
nominal .6915, a delta of +.02015, and misses .715 by .00335.

C1 changes −.00016 across 175 queries. C2 changes −.00059
across 1,420. C3 gains +.04693 across 1,141. The strict replay
has 85 gains and 36 losses, all losses retaining at least some
top-25 rank mass under the exact tie evaluator. H1 rejects all
154 acquisitions on both full and K128 views. The guarded 50%
verifier posterior improves held categorical NLL from .33318
to .29471, Brier from .14491 to .13243, and none-of-the-K16
Brier from .06272 to .05899.

Excluding all 15 audited S1 validation negatives from fit and
suffix actions gives .71235 strict/.68674 disjoint on the
2,721-query qualified roster. Falling back to the original
prefix on those 15 gives .71173 strict/.68626 disjoint over
all 2,736. Both reads preserve zero top-25 evictions. The
same-action comparison uses archived upstream ABSENT, formula
and incumbent scores. The family-held guarantee applies to
the newly fitted placement models. Literal prior-key audit does
not resolve every alternative drawing.

### Reach and transfer

The complete held score-only tape reaches 52/68 guard-admitted
parent absences at K16 in the 35% arm and 93/127 in the 50% arm.
Across all draws these counts rise to 54 and 96. Oracle slot-one
placement of all reachable K16 keys caps strict W1 at .71141
and .72639 for the two routing budgets on this prefix. The
primary converts 85/93 selected truth keys into issues. The
remaining K16 margin is mostly rank and placement. All-draw
reach beyond K16 adds at most .00110 at 50%.

Enveda-180 accounts for 74/85 exact issues, PubChem for 11/85
and the held NP cell for 0/85. Within these cells, mean deltas
are +.04738, +.00357 and −.00007, respectively. This W1 lift
primarily measures transfer to the Enveda-180 cohort. H1
demonstrates guard preservation.

### Compute and independent verification

27132 examined ordered prefixes of 69,286 of 250,285 distinct
query spellings, then resolved additional exact same-key
support only when the text/skeleton gate matched. It produced
12,630 nominees in 818 nonempty bags, with all 822 requests in
the denominator. The nomination took 914 CPU-s and 1.09 GiB
anonymous peak. Native packing took 40.1 s across 30,156
candidate–scan pairs. The combined CPU job peaked at 1.8 GiB
anonymous memory. Exposure checks found zero true-key or
acquisition overlaps in the fixed verification roles.

GPU 27134 scored all 12,630 candidates in both readers.
Isotope counting took 9.59 s, Omni 92.23 s (including 88.15 s
of graph preparation), and E2E 57.54 s. The 172-s lease used
3.4 GiB peak device and 4.1 GiB anonymous host memory. It spent
11% of the lease in GPU kernels. Cold graph compilation
dominated that number. This supports measuring the wider route
without establishing live latency or T4 dispatch parity.

CPU 27139 fitted and evaluated the family-OOF actions, then
independently reconstructed nine emitted slates. Their expected
RR differs by at most 2.22e-16 from analytic placement. Report
and verification used 33.7 CPU-s and peaked at .79 GiB
anonymous memory. The 10-test rerank suite passed in 27116
and the revised exact-prefix tests passed 3/3 in 27133.
The 50% arm clears both W1 research advance gates and
retains the acquisition fallback. Physical T4 qualification
and staging are pending.

[Signed replay](../../data/tmp/c3_rerank_20261126/widened-w1/report/report.json) ·
[Materialized slate check](../../data/tmp/c3_rerank_20261126/widened-w1/materialized-verification.json) ·
[Decode receipt](../../data/tmp/c3_rerank_20261126/widened-w1/decoded/decode.json) ·
[Nomination receipt](../../data/tmp/c3_rerank_20261126/widened-w1/pool/pool.json) ·
[Native admission](../../data/tmp/c3_rerank_20261126/widened-w1/exposure.json) ·
[K16 scores](../../data/tmp/c3_rerank_20261126/widened-w1/scores/scores.json)
