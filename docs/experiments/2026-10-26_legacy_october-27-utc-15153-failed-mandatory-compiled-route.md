---
date: 2026-10-26
line: legacy
arm: october-27-utc-15153-failed-mandatory-compiled-route
status: legacy
result: MLQ 15153 compiled-route admission FAILED: five graph breaks violate zero-break requirement though outputs byte-identical; diagnostic A/C replay speed 3.24725x only
topics: speed, forward-model, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6540 at b2b89c7b
---
### October 27 UTC: 15153 failed mandatory compiled-route admission

MLQ15153/12082 exit1,55.492s lease,54.6606s child. Exact A/B layout control passed; all three
arms completed. Independent review found all15warm/replay dictionaries/45FP32vectors finite and
byte-identical (132real/1788padding). Median replay1283.191406/1285.586182/395.161896ms gives
3.24725x diagnostic A/C speed only. Five graph breaks from Boolean warn-only/BF16 host checks
inside traced admission violate the frozen zero-break requirement; three graphs/two programs
were within bounds. Qualification FAILED, no adoption/threshold change/old retry. Maximum
observed arm allocation6,182,903,296bytes; startup-inclusive peak/final checks unavailable.

New host/tensor-boundary repair and same-input fullgraph protocol:
`docs/history/forward-host-admission-repair-2026-10-27.md`. Original raw packet/review and
scheduler-charge addendum stay in `data/tmp/forward_canonical_nn_qualification_20261027/`.


