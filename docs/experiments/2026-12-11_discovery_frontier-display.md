---
date: 2026-12-11
line: discovery
arm: frontier-display
status: completed
result: "384 synthetic JS scenarios matched exact Python within 1e-12. At .25 absent weight and .020 aggregate damage, .70 requires +.764 absent alone, impossible from .30."
topics: eval-protocol
---

## 2026-12-11: frontier-display (discovery)

Can a reader distinguish the necessary member change at a chosen absent score from the best case over unknown splits? [Previous target arithmetic](2026-12-11_board_target-score.md) found no guaranteed historical transfer. Extend the [sharp bounds](../reports/public-frontier-2026-12-11.md) with an explicit aggregate debit after both proposed group scores. Predict at .25 absent weight and .02 debit, .70 needs ≥.764 absent gain with members fixed, impossible from .30. Zero debit must recover the Python reference.

One synthetic check of [standalone HTML](../reports/frontier-2026-12-11.html) in local Node against exact scripts.discovery.score_frontier fractions for both targets, three weights, zero and positive damage and boundary cases. Test embedded checks and control changes. No labels, fit, score reads or external dependencies. Analytic minimum one page parse and constant work per case, Python and Node startup ~.05 CPU-s, ~40 MiB peak RSS. Expect .1–.6 CPU-s (≤.00017 CPU-h), 65 MiB process peak RSS, GPU 0 s. cpujob priority 2, one thread, 512M cap, 12s limit including interpreter and wrapper startup variance.
### 2026-12-11 · Synthetic verification

CPU job 37429 passed. External local Node evaluated the embedded script, including its arithmetic checks. Nine outputs per case agreed within 1e−12 with exact rational arithmetic for w = .15/.25/.39, starting A = 0/.10/.30/1, proposed A = 0/.15/.60/1, D = 0/.02/.04/.10, T = .65/.70. All four preset actions and a target change passed with simulated DOM elements. Browser layout was not measured.

At w = .25, A₀ = .30 and D = .020, the .70 threshold requires A₀ ≤ .236 for absent-only improvement. Even perfect absent recognition needs +.02133 member gain at that start. These are conditional requirements, with no estimate of transfer or actual damage. No development grades used.

Python .05583 CPU-s and 20.4 MiB peak RSS, Node .02693 CPU-s and 46.2 MiB peak RSS. Combined .08276 CPU-s, below the prediction with short interpreter startup. The wrapper reported .01 GB resident on this short job, below the per-process peak. Zero GPU. No data retained.
