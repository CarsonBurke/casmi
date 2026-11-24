---
date: 2026-10-26
line: legacy
arm: october26-archived-forward-fragment-attention-hard-rival
status: legacy
result: pre-registration only: forward-v2 vs v3_set hard-rival assay (continue if query-win delta >=.03, pair win >=.55; predicted +.02, P(qualify) .05-.10); read in 2026-10-26_legacy_october26-forward-fragment-assay-closed-at-cached-control.md
topics: forward-model, board-probes
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6404 at b2b89c7b
---
### October26: archived forward fragment-attention hard-rival checkpoint assay queued

MLQ15089, normal priority/shared1, one attempt,900s cap (SIGINT880/KILL890), no training or held-job changes.
This selected-checkpoint contrast compares forward-v2 best step5180 against forward-v3_set best step5772.
The latter was dropped after tied validation likelihood at4.7x training cost; hard-rival discrimination
was not evaluated. It is distinct from the killed inverse fragment-alternative architecture. Main lacks
its configuration, so the exact archived architecture is frozen and metadata-only strict loading
passes140/140 and166/166 tensors. No config dropping or invented replacement architecture.

Full existing assay:125684 pairs/127271 candidate rows/1587 queries/3620 spectra. Primary2130
complete-case saved A3-lost far pairs/281 queries, with C1/C2/C3 strata declared; not pristine holdout
or causal architecture/MRR evidence. Fresh control must pass frozen operational rank admission
against cached scores before arm scoring. Continue only with primary equal-query win delta>=.03,
arm pair win>=.55 and near-band conservative delta>=-.01; otherwise stop/park, no automatic stage2.
Prediction:+.02 query-win delta, arm pair-win about.391 versus cached.3709; P(qualify).05–.10.

All keys are already cached:zero new featurizations. Exactlyfive preknown unsupported rival keys
remain in secondary denominators with unconditional bounds; no new missing is allowed and primary
is fully supported. Source145bindings, selected378809peaks/CE/metadata/adduct witness and exact
checkpoint hashes verified by independent native review. Worker/thread4, compiler2 and8-CPU affinity
bound host use; native BF16/compiled scoring only. Requires22GiB free VRAM before model load.

Exact packet/protocol/review/launch/submission receipts: data/tmp/gpu_ablation_20261026/.
At this entry job15089 is queued behind existing shared work, with zero attempts; no model result.


