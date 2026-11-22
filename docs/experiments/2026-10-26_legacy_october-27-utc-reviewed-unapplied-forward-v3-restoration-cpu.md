---
date: 2026-10-26
line: legacy
arm: october-27-utc-reviewed-unapplied-forward-v3-restoration-cpu
status: legacy
result: forward-v3 restoration patch reviewed, unapplied: keeps 26 trained tensors (396,640 params); v2 step5180 and v3 step5772 strict-load 140/166 META tensors; CPU/META only, no quality or GPU admission
topics: forward-model, checkpoints-ema
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6522 at b2b89c7b
---
### October 27 UTC: reviewed unapplied forward-v3 restoration, CPU/META only

Explicit restoration retains seven configuration fields and all 26 trained fragment-set tensors
(396,640 parameters); inactive unsupported optional recipes and unknown fields fail explicitly.
Nine CPU/config/source/META tests passed and were independently reproduced; Ruff and
`git apply --check` pass. Saved v2 step5180 and v3 step5772 strictly load 140/166 META tensors.
No neural forward or corpus scan was performed. The narrow trainer hunk normalizes missing
new defaults for baseline resume while preserving the progress/split checks and recipe rejection.

Patch c2336d5d1d6fcd87b856dc2929fa3f087fc3ac8dc32960a6b5974dc22bd5bd69 remains
unapplied to preserve queued15153 source. Independent review found no implementation blocker;
this is not GPU/numerical or quality admission. Full-panel packing count is absent from15094
receipts, and ordering/recursive collation differ; no defensible strict full-panel estimate follows
from its51.602s default run. Preserve15094's failed1% gate. Negative training stays deferred.
Exact patch, producers, evidence and independent scientific/implementation reviews:
`docs/history/forward-v3-restoration-2026-10-27.{patch,json}`.


