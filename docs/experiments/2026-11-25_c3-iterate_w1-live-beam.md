---
date: 2026-11-25
line: c3-iterate
arm: w1-live-beam
status: completed
result: "Top-20% live nomination 774.30→121.38 CPU-s (6.38×), identical 550 requests and 11,399 replacements. Exact archived W1 MRR contribution +.010253; fresh policy score separate."
topics: c3-absent-truth, generation, kaggle-serving, editsearch-guided, speed, eval-protocol
code: scripts/editsearch/c3_w1_live_profile.py, src/casmi/absent/live_beam.py
scratch: data/tmp/c3_w1_live_beam_20261125/
---

## 2026-11-25 · Measure a label-free live nomination budget

The [fixed K128 decision](2026-11-25_c3-iterate_w1-beam-injection.md) has exact paired +.031356
MRR@25 over 2,750 W1 bags from the 470 archived masked catalogue misses. The
[ABSENT replay](2026-11-25_c3-iterate_w1-absent-replay.md) freezes the full pre-injection, no-RAG
Stage 3 v2 ABSENT probability without opening truth labels. Send nested top 5, 10, 15, 20,
25, 30 and 40 percent to the same bounded one-bag CPU nominator. Prescore ties take ascending
qid. Request order is a budget replay. The live API takes a scalar probability threshold.

Rebuild all requested input bags from the full signed W1 observed formula and physical scans.
Apply the same historical K8 per DB lane, Iso-RAG spectral slots and exact key/copy quarantine
as the original probe. Provide original sorted K128 incumbents, then preserve their first 32
comparative-context rows. Permit at most 25 new exact-formula rows. Deduplicate against existing
metric keys before tail replacement and leave unfilled capacity alone. Benchmark original raw
top-25 behavior with the optional open-state continuation disabled. Cache each distinct founder
wire once across the union of requests. Use no loss strata or labels in this producer.

Measure candidate issuance, CPU-s and per-bag p95 across each nested budget, plus peak anon and
cached founder work. After sealing, compare exact ordered drawing and key membership with the
archived four-reader changed W1 bags. Reuse model lift only for a matching candidate set and keep
any newly issued off-cohort effect separate. Predict top-20% will consume about 75–320 branch CPU-s
and produce at least one novel candidate for most eligible requests. The floor for the top-40%
run is one physical prompt aggregate and each admitted K8 edit/bridge menu, around 140 CPU-s
and 1.15 GiB resident. Estimate 160–650 CPU-s and 1.8–3.5 GiB anon, use four CPUs, 5 GiB cap and
a ten-minute cpujob limit with CUDA hidden. The CPU ledger and model effects use no Kaggle submission.

Job 25912 stopped before chemistry because it compared the full native bag file checksum to
the score reader's narrower bag/acquisition projection. The existing native loader proves
that projection is content-equal before use. Bind the gate to the signed narrow output digest
and to the same native evidence receipt. Use the original preregistered run and cap for the retry.

## 2026-11-25 · Bounded live request costs

CPU 25913 completed all 1,100 label-blind requests. The top-20% prefix changed 532 of 550 bags
and issued 11,399 exact-key replacements. Its call cost was 774.30 CPU-s and per-call p95 was
2.967 CPU-s. Top-40% call cost was 1,792.69 CPU-s, above its forecast. Neither count includes a
Stage 3 rerank. The complete live W1 quality read is [staged independently](2026-11-25_c3-iterate_w1-live-score.md).
[Label-free profile](../../data/tmp/c3_w1_live_beam_20261125/profile/profile.json)

Take 16 evenly spaced measured-call-cost quantiles from the actual top-20% request prefix after
its label-free nomination seal. CPU-profile the existing command's real nomination routines on
those signed bags. Hold candidate settings fixed. This diagnostic selects by cost only and
reads no labels. CPU floor 20 s and .5 GiB, estimate 25–120 CPU-s and .7–1.4 GiB peak anon (3 GiB
cap, two CPUs, five-minute attempt). Record cumulative functions from one run before changing
the live candidate algorithm. Zero GPU.

Job 25929 ended before profiling because the remote CPU job did not receive its Python stdin.
Run the same 16 real query quantiles with an explicit Python command and the unchanged resource cap.

The real quantile profile 25941 attributed 8.97 of 11.80 profiled nomination seconds (76%) to
exact key lookup and cache access. The 31 cache waves repeatedly scanned the same stable
archive shards. The edit menus took 2.44 cumulative seconds. To remove repeat index work,
resolve one shared exact lookup per active wave across 16 independently prepared requests.
Keep the same per-query issue windows, exact guards, rank ties, and replacement caps.

Run the actual top-20% prefix with 16-request waves and compare every issued physical drawing,
key, rank and retained incumbent count against the one-request baseline under the same gate.
Predict exact row parity, 140–350 call CPU-s, at least 2.2× lower call cost and 2–3.5 GiB anon.
The unshared physical edit work gives a 115 CPU-s floor with a 1.3 GiB resident lower bound.
Use four CPUs, a 5 GiB cap and a six-minute CPU limit. Shared batch cost is allocated evenly
between its requests for nested cost reads. The exact top-20% total charges every request.

CPU 25950 reduced top-20% call cost from 774.30 to 121.38 CPU-s, a 6.38× speedup. The batched
job used 141.44 total in-scope CPU-s, 43 s of queue-attempt wall time and 2.93 GiB peak anon.
All 550 request receipts, 12,218 raw ordered drawings, 11,399 replacements and retained
incumbent counts match exactly. The lowest pre-injection probability within this budget is
.859627 on W1, with the registered qid tie rule. The production API accepts a fixed scalar
threshold and waves of at most 64 requests.
[Batched receipt](../../data/tmp/c3_w1_live_beam_20261125/profile-batched-20/profile.json) ·
[Exact parity](../../data/tmp/c3_w1_live_beam_20261125/batch-parity.json)

| W1 request budget | Requests | Batched nomination CPU-s | Exact archived MRR@25 contribution |
|---|---:|---:|---:|
| 5% | 137 | 30.47 | +.004548 |
| 10% | 275 | 60.55 | +.005812 |
| 20% | 550 | 121.38 | +.010253 |

The request CPU column allocates each shared batch cost evenly across its requests. The 20%
row includes every measured call and allocates no partial batch. The archived contribution
only assigns scores to the original 470 query intervention. For the full 20% live policy, 187
exactly matching scored bags recover that contribution and 345 fresh changes await the
registered native rerank. This measures local host CPU, with no end-to-end Kaggle timing.
