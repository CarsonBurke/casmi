---
date: 2026-10-16
line: legacy
arm: executable-normalization-and-shared-memory-likelihood
status: legacy
result: no finding recorded: CPU preparation of request-driven normalizer, shared-memory likelihood consumer and spelling-control packet (24 queries, 303 strings); no quality result
topics: generation, compute-infra
moved_from: ABLATIONS.md line 5490 at b2b89c7b
---
### 2026-10-16 — Executable normalization and shared-memory likelihood preparation

Continued the two priorities with implementation rather than another model run. Main commits
`d8ff665` and `d4252e6` add a request-driven fresh-cache normalizer, the compiled GPU-only likelihood
consumer, and an immutable spelling-control sibling packet. No new quality result follows.

The normalizer preserves exact original spelling/row ownership, independently keys canonical
spellings, freezes producer/input bindings, labels pricing subsets nontrainable, and saves explicit
recovery arguments before processing. Seventeen chemistry/validation fixtures pass. The full19,372
uncached-spelling request was not executed. A separate parent-provenance audit finds80 new
query/structure pairs across79 exact canonical strings in parent hard rivals, but direct raw-to-DB
flag witnesses were not retained. These remain unresolved, with no cross-owner score reuse.

Saved generation has four truth-hit queries per U/A/F arm, but exact canonical truth spellings occur
on zero/one/one queries. A source-bound audit of all72 raw outputs recovers28 additional observed
truth spellings across those four queries. The new sibling request preserves every original
canonical target, rival and case ID, adding those spellings as positive controls under all six
arm/context treatments. Controls stay outside wrong-rival margins; their selected-success scope,
lengths and sum/mean likelihood distinction are explicit. They do not estimate identity probability
or establish chemistry failure on the seven unreached queries.

Actual packet: `data/tmp/alignment_likelihood_spelling_controls_20261016_v1/request.json`, SHA
`f84eee470ecd2b69864a57d9926345725b5a61a0a7576eff6de4f2466e4c9641`.
It contains24 queries,303 strings,1,818 sequence comparisons and87,180 active predictions. The
factorized consumer plans144 unique encoder memories in four batches and30 length-packed decoder
batches,99,648 padded positions. A named full-forward reference is retained; compiled/full-forward
and cached numerical equivalence, CUDA memory and runtime remain unmeasured. No eager/CPU model
fallback is implemented.

Independent methodology and implementation reviews approved the exact candidate. The mixed
checkout passes96 focused CPU/mock tests; an archive of committed `d4252e6` passes95 with one
local-packet test skipped. The archived consumer separately validates both actual frozen packets
and their packing metadata. Ruff passes. All60 separately inventoried unrelated dirty/untracked
files retain their hashes. No models, jobs, hold releases or queue changes occurred. Exact source,
packet and validation bindings: `docs/history/scientific-continuation-2026-10-16.json`.

