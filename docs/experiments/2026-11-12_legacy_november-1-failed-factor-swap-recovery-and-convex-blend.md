---
date: 2026-11-12
line: legacy
arm: november-1-failed-factor-swap-recovery-and-convex-blend
status: legacy
result: failed MLQ factor-swap job gave no result; CPU analysis of 2,130 pairs bounds any convex v2/v3 blend at pair-win .5423, below the frozen .55 nomination gate
topics: neural-ranker, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6759 at b2b89c7b
---
### November 1: failed factor-swap recovery and convex-blend ceiling

MLQ15358/12236 failed exit2 after9.292s lease,8.7903s supervisor. Private output reached
145,765,253bytes above the128MiB admission threshold; surviving private CUDA cache files total
144,661,832bytes. Payload/runtime receipts exist, but no FX, endpoint-gate or hybrid result.
No numerical mismatch or mechanism conclusion follows. Independent review verifies38 source
bindings and10 prior primary-result bindings. Cleanup reports no remaining owned children.
No retry, resource-gate widening, cache deletion or new model execution during recovery.

New CPU-only analysis reads the719,860byte SHA-bound saved per-pair export, not original data.
Of2130pairs,975 have strictly negative margins under bothv2/v3;622 bothwin,367v3rescues,
166v3regressions. Any mathematical convex mixture of these summed-LL scores with a shared
truth/rival weight has pair-win<=1155/2130=.5422535, even allowing an inconsistent per-pair oracle.
This excludes meeting the frozen.55 nomination gate through raw convex blending alone.
It is a selected-panel mathematical ceiling, not an MRR or nonlinear-ranker ceiling. No alpha
selection or fitting occurred. Independent reviewer reproduced the counts and bound.
Live MLQ is empty; A3 jobs14787/14788 are cancelled, zero attempts. Kaggle API still shows best
W1.484 and latestW0.074, with no newer listed A13/A3/v13 submission.
[Executable source, exact receipts and review](docs/history/reboot-scientific-recovery-2026-11-01.json).

