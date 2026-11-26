---
date: 2026-11-26
line: codex-c3-open
arm: w1-issued-replay
status: completed
result: "Blind v4 fixed slot 5 lifts exact full-W1 .65619→.66338 (+.00719, family CI [.00575,.00872]) and disjoint .61066→.62095, reaching 145/203 gated C3 parent misses and issuing 98. Oracle issues 102 C3 and lifts W1 to .66367."
topics: c3-absent-truth, generation, eval-protocol, retrieval-recall
code: scripts/editsearch/c3_w1_writer_issue.py
scratch: data/tmp/c3_open_20261126/issuance/
---

## 2026-11-26 · Fixed-slot writer issuance on full W1

Compare blind top-five formula allocation and oracle formula capacity at 80 draws per request, with
16 attempts per blind formula and one 80-attempt oracle prompt. Use the signed Stage 3 v2 no-donor
ABSENT posterior to request the same top 550 of 2,750 W1 bags for both arms, with ascending qid for
ties and complete physical acquisition matching. Apply the strict 2,736-bag roster only at the
outcome read. Oracle formula is a headroom control. Generation, metric deduplication and the
issuance decision for the blind arm consume no label columns.

Primary policy issues at most one new exact metric key at rank five, after preserving complete
ties containing any of the first four incumbent keys. Sort by sequence log likelihood within
formula, then interleave the formula ranks in hypothesis order. Reject incumbent keys from the
entire parent slate before choosing the first remaining valid drawing. The comparator takes
the maximum legacy +2q drawing score per metric key, preserving its score ties. Rank one and
rank twenty-five are diagnostic insertion policies using the same chosen key. The lookup
keeps the full denominator and reports per-class net gain and displacement. Any sampled truth
in a parent-missing bag is a reach witness. The witness is distinct from the issued truth.

Predict higher oracle reach than blind, low absolute issued truth rates, and negative net rank-five
on W1 if the proposal cannot clear the incumbent-displacement break-even. Report a paired family
CI over the full denominator. Replaying already sealed label-free live beam nominations with the
same policy is a separate comparison and does not determine any policy hyperparameter.

CPU stage floor is one projected pass of 1.37M incumbent keys and a lookup per distinct generated
drawing. Estimate 15–90 CPU-s for archived live proposals and 45–350 CPU-s for the 88,000 total
bounded writer slots, depending on valid unique keys already cached. Estimated minimum .35 GiB
resident and anticipated .7–1.7 GiB. Use four threads and 3 GiB cap, 300 s attempt for each seal.
CPU late read floor is one projected pass of full rows and one groupwise +2q calculation, around
3 CPU-s and .45 GiB. Estimate 8–35 CPU-s and .7–1.6 GiB. Use four threads, 3 GiB, 100 s cap, zero GPU.

## 2026-11-26 · Archived beam and frozen writer-read additions

Jobs 26797 and 26798 reproduced full W1 +2q .656186526650 on strict 2,736. There are 549 strict
requests, including 214 historical parent misses. The archived beam reaches 46 new truth keys in
its full nominee set, while the first admitted exact key is right only twice in 531 issues. Rank
five gains .00003085 (family CI [−.00014516, +.00027752], 2 gains and 19 losses). Rank 25 gives
+.00002924. Rank one loses .04751423. This uses fixed-slot insertion into the full archive and the
historical beam order. The separate K128 reranking result used a different issue policy and scorer.
Late read used 3 s wall and .61 GiB anon peak. [Read receipt](../../data/tmp/c3_open_20261126/issuance/beam-read/issued.json)

Before generated writer truth is opened, seal a second blind issue policy using joint log formula
posterior plus raw sequence log probability. This inter-formula score has no learned calibration.
The primary one-key policy remains fixed. Also include a late perfect-selector reference that
issues only sampled truth keys in parent misses, at the same fixed slots. This measures the cost of
selection and false positives conditional on the archived draw support. Report requested C3 parent
misses separately. Exact keying of every sampled structure is unnecessary. Use the shared key cache on
only the ordered candidate prefix until a novel key is selected. At the outcome read, exhaustively
screen draws in parent misses through shared composition/skeleton/metric-key lookups against the
signed truth. This preserves exact reach and insertion selection while limiting tautomer enumeration.

## 2026-11-26 · Late lineage check after sealing issued results

The writer rescue count substantially exceeds archived beam and the clean-z writer rate. Audit exact
query scan ordinals against the guarded measured training roles and each truth against active
measured key, formula prior key, synthetic target key and the actual retrieved measured analog
identities. Compare splits by parent missing C3 outcome, guard membership and issuance. The exact-key
prior/synthetic probe uses the archived 64-bit keys. It cannot rule out unrecorded tautomer or
near-relative exposures. One indexed pass of the two eligibility arrays and lookup in the known
gate route is the analytic minimum. Estimate 3–12 CPU-s and .4–.9 GiB anon, floor 1 CPU-s and .25 GiB.
Use two CPUs, 2 GiB and 60 s cap, zero GPU.


## 2026-11-26 · Exact issued outcome

CPU 26810 sealed both writers before reading outcomes. Blind and oracle selection used 33.49 and
27.01 CPU-s respectively, with .73 and .72 GiB anon. The strict denominator includes 549 of the
550 scheduled requests. It has 214 historical parent misses, including 203 C3. The full archive
has 1,371,319 rows including 1,364,319 in the guarded strict subset. CPU 26815 rederived
legacy +2q .656186527 from the row-aligned OOF scorer and original writer likelihoods.
The outcome read scope used 7.35 CPU-s and .64 GiB anon. The full job ran 7 s wall.

| Policy | Reached parent misses | Reached C3 misses | True issues (C3) | Strict rank-five MRR@25 | Disjoint MRR@25 |
|---|---:|---:|---:|---:|---:|
| Legacy +2q | 0/214 | 0/203 | 0 (0) | .656186527 | .610662407 |
| Blind top-five, first viable formula | 149/214 | 145/203 | 100 (98) | .663380247 | .620950287 |
| Blind top-five, joint formula posterior plus q | 149/214 | 145/203 | 102 (100) | .663526446 | .621183796 |
| Supplied formula, diagnostic | 165/214 | 161/203 | 104 (102) | .663672644 | .621183796 |

The primary blind net lift is +.007193720 (family CI [.005746,.008716]). Its 100 gains deliver
20 summed reciprocal-rank units. Twenty degraded incumbent ranks cost .317982 units, with zero
losses past rank 25. C1 loses one rank on 175 bags, net −.000079365. C2 gains two and loses ten
on 1,420, net +.000166291. C3 gains 98 and loses nine on 1,141, net +.017055017. NP nonmember
moves .763589431 to .765307644, +.001718213 (CI [−.001000,+.006522]). The 203 requested C3 parent
misses improve from zero to .096551724. Issuing exactly the same blind picks at rank one loses
.013097459 and at rank 25 gains .001461988. The late perfect rank-five selector raises the
blind lift ceiling to .010891813 for its reached support and the supplied-formula ceiling to .012061404.

CPU 26823 corroborates the strong C3 result on recorded exact-key membership. All 203 requested
C3 parent misses have zero matching measured train keys, active prior keys, eligible synthetic
keys, retrieved exact donor keys or directly used training scans. The two C2 issues with exact
truth support match active archived formula-prior keys. This differs from the C3 scope.
The independent lineage audit also processes same-formula eligible prior rows via signed exact
skeleton/metric matching. The W1 C3 benefit is predominantly Enveda-180 and the observed
strict and disjoint improvements qualify this offline replay. Hidden-domain transfer and serving
cost need a separate read.

[Full read receipt and per-query bindings](../../data/tmp/c3_open_20261126/issuance/full-read/issued.json) ·
[Complementary exact exposure census](../../data/tmp/c3_open_20261126/issuance/lineage.json) ·
[Independent lineage audit](../../data/tmp/c3_open_20261126/w1-lineage/lineage.json)
