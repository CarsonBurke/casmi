---
date: 2026-12-11
line: v35
arm: live-relation
status: completed
result: "37695 passed 5 synthetic CPU checks. All 3 relation arms matched 133 issued logits per arm bitwise and 48 live slot means within 1e−11, with identical weak orders and top 25. Scores only, no staged package or CSV."
topics: kaggle-serving, eval-protocol, forward-model
code: scripts/v35/live_relation.py, tests/test_v35_live_relation.py
---

## 2026-12-11: live-relation (v35)

### 2026-12-11 · Prediction before synthetic integration

The records search found the [V35 live reader](2026-12-11_v35_live-bridge.md)
with one Forward grid per complete block, and the [relation issuer](2026-12-11_v35_relation.md)
with physical canonicalization before pooling. The [transfer comparison](2026-12-11_v35_relation-transfer.md)
reported −.004476 strict development RR for recycled minus local. This check
concerns serving parity alone. No selection, trained asset, real observations,
historical grids, grade, protected data, release or GPU.

Load synthetic weights from immutable bytes with an independent SHA256.
Share one graph-major grid across V34 controls and all three relation arms,
using the registered issuer on the live reader's projection. Compare against
independently assembled scan-major inputs on ragged complete slates. Predict
bitwise agreement for V34 controls, absolute error ≤1e−11 for relation means
and identical weak orders, including ties at ranks 25 and 26. Check duplicate
drawings, missing scans, zero ions, reordered slots, malformed weights and
rosters wider than 42. Test the source-tree adapter only. The frozen issuer
imports historical modules so this check does not cover a staged package.

CPU fixtures via cpujob, 2 CPUs, 3G, 37s, 0 GPU-s. Minimum ~1.7 CPU-s
and .4 GiB RSS for imports and one synthetic inference. Predict 3–9 CPU-s
(.0025 CPU-h) and .9 GiB RSS including serialization and parity checks.

### 2026-12-11 · Packed fixtures and raw interface check

37680 passed four CPU fixtures, 4s wall and .47 GB peak resident and anonymous.
Repeat the same synthetic fixture budget with a fifth case using the existing
synthetic raw observations, V34 packer and local CSV validation. Predict one
Forward call for the accepted scans and rejection of relation challengers by
the unchanged submission contract. No write or use of real assets.

### 2026-12-11 · Supplied-slate scoring

37695 passed all five [fixtures](../../tests/test_v35_live_relation.py), 4s
wall, .51 GB peak resident and anonymous. The [source-tree reader](../../scripts/v35/live_relation.py)
restored all 133 CPU logits per arm bitwise against the independently
initialized issuer on the same synthetic grid. Two live Forward calls served
the same two blocks as V34, matching all physical scores and counts bitwise.
Against a single independent scan-major issue with reversed rival order,
each of the three mean vectors matched within 1e−11 for 46 supported slots
and kept two missing. All within-owner weak orders, exchanged Direct scores
and ordered indices agreed, including a 25/26 tie. Reversing slots and
repeating one drawing preserved the means. The synthetic raw observations
retained their zero-scan owner and used one Forward call.

The caller supplies the reader, verified roster, trusted weights digest
and bytes. This exercises no production assets or actual Forward network.
The adapter delegates to relation_issue.predict and relation_fit._state,
whose transitive imports include the historical issue, hold and evaluation
modules. Standalone packaging would require isolating their canonicalization,
prediction and state checks. The existing CSV contract rejects relation
challengers as verified by the last fixture. No submission support or release.
