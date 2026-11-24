---
date: 2026-10-27
line: legacy
arm: october-27-utc-bounded-primary-packing-census-timed-out-no
status: legacy
result: bounded primary packing census (MLQ 15181) timed out after 56.272 s at exit 2 before raw-m/z payloads or N bounds; cause not attributed (fsync unmeasured); no neural admission
topics: compute-infra, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6595 at b2b89c7b
---
### October 27 UTC: bounded primary packing census timed out; no neural admission

CPU-only MLQ15181/12104 FAILED exit2 (inner GNU timeout124):56.272s scheduler lease,
55.633067s child,4.7893s CPU. It reached formula-mass payload gathering; no raw-m/z payload,
ion-edge counts, final source snapshot or N bounds completed.205,021,184cold-page bytes charged
(202,003,451logical);5372attempts/5371completions leave one charged4KiB range pending.
The newline-complete journal seal correctly fails `seal_with_pending_attempts`. Observedtree
RSS992,378,880bytes; the2GiB observed threshold was not the failure. No source writes/models/GPUs.

Independent raw audit: `data/tmp/forward_packing_cost_readiness_20261027/v2/result-review.json`
SHA380aba9912ccf263b8eaba1cf5ebb31f08709cd2fccba89f41e5880656e56d35.
[Durable summary/bindings](docs/history/forward-primary-cost-failure-2026-10-27.json).
Wait-heavy behavior is consistent with disk/journal latency, but individual read/fsync timing was
not measured. Do not claim fsync caused the timeout. Neither the old failed cap nor the missing
certificate is waived; all partial artifacts stay non-admitting.

Reviewed main readiness now includes a readonly physical-spectrum subset, exact-spelling cache
map consumer and optional DynamoFX observer before the actual default Inductor wrapper.
58 targeted CPU/META/synthetic checks pass4.74s and Ruff passes. No actual model/data/cache run
for those checks; dense-mapped synthetic Collator buffers match source bytes/acquisition order.
[Exact source/reviews](docs/history/forward-subset-fx-readiness-2026-10-27.json).


