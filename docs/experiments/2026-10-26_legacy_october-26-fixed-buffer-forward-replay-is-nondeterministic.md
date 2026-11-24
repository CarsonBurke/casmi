---
date: 2026-10-26
line: legacy
arm: october-26-fixed-buffer-forward-replay-is-nondeterministic
status: legacy
result: fixed-buffer forward replay is nondeterministic: 14 routes max .007802 nats, pair 77994 flips winner on identical-buffer replay; 15094 stays failed at 23/2130 >1%; 135 cached rivals all strict wins; no architecture result
topics: forward-model, speed, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6458 at b2b89c7b
---
### October 26: fixed-buffer forward replay is nondeterministic; negative fixture audited

MLQ 15119/12058 succeeded once, 26.389 s lease/23.534 s consumer, native BF16/default compiled,
5.508 GB peak allocated, no model/precision/CPU fallback. Same 61 items/132 spectrum occurrences,
all 23 original discordant pairs plus 19 same-query stable controls; frozen buffers differ only by
one empty token row. Same-buffer direct repeat maxima A/B = .001854/.003408 nats;
captured replay = .001128/.001857 nats. Pair 77994/query 2733 changes winner on identical-buffer
replay (+.000013441 → −.000067800 nats). Only this pair changes across 14 routes; 19 stable controls
keep outcomes. A/B max = .007802 nats; repeat variation prevents isolated shape/route causality.
The preregistered OR forecast occurs, but stable-repeat assumption fails. Original 15094 remains
failed at 23/2130 > 1%; v3_set never ran. No architecture/MRR result or new numerical tolerance.

The source/exclusion auditor passes 843 unique negatives/19 owners, 692 eligible acquisitions,
2750 query + 3474 heldout graph normalizations/3650 forbidden identities. Original physical flags
and spellings are bound; only 162 exact canonical spellings have independent witnesses. Main
`a2939ba`, 13 adversarial tests + Ruff, independent raw-source review. The initial fixture work accounted
101.616 MB projected compressed reads; its closing audit took 50.94 s, zero model calls/jobs. Defer trainer:
low-mass biased fixture, and 135 cached real-corpus rivals/85 queries are all strict wins/zero
primary losses, insufficient hardness or stage-2 value evidence. No claim all real rivals are easy.
[Protocol, receipts, exact examples and next decision](docs/history/forward-numerical-contract-2026-10-26.md).

Follow-through: the 135 cached rivals are 134 far/one middle/zero near; median per-spectrum margin
+3.583 nats. A prospective 128-owner source census normalizes 5932 graphs but finds only six near
pairs/six owners, all Enveda-180. Original raw-ID/positional-index error preserved and corrected
before model use from saved positional witnesses; owner selection unchanged. Corrected source
projections 135,017,076 bytes exceed the 128 MiB target by 799,348 bytes; charged small amendment
reads bring the total to 135,279,216. Earlier within-bound claims are invalidated. No neural/training
admission or further corpus scans. Reviewed strict numerical job 15124 is queued, normal priority,
one attempt/180 s cap; no architecture comparison queued.

