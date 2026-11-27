---
date: 2026-11-26
line: codex-c3-rerank
arm: widened-w1
status: planned
result: unknown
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
