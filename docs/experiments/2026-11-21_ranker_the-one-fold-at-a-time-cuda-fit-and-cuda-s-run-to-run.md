---
date: 2026-11-21
line: ranker
arm: the-one-fold-at-a-time-cuda-fit-and-cuda-s-run-to-run
status: legacy
result: per-fold CUDA fit anon peak 2.83 -> 1.18 GB, 735 -> 167 CPU-s; CUDA rerun is chaos: boardw +.009 [-.002,+.024], np/C1 -.025, so single-run g-* deltas under ~.01 boardw (.03 on C1) are unreadable
topics: speed, compute-infra, ranker-gbdt, eval-protocol
moved_from: ABLATIONS.md line 31479 at b2b89c7b
---
### 2026-11-21 · ranker: the one-fold-at-a-time CUDA fit, and CUDA's run-to-run noise in board units · measured, read

`_g-m1-perfold` (mlq 22855, 300 rounds, under gpuscope in mlq-jobs.slice) against g-m1's ladder to 300.
Reads: `diag/perfold_read.{json,log}`, `diag/perfold_parity.py`, `diag/perfold_byfold.py`.

**Memory, as predicted.**

| metric | g-m1 | _g-m1-perfold |
|---|---|---|
| anon peak | 2.83 GB | 1.18 GB |
| total (with cache) | 4.78 GB | 1.81 GB |
| CPU-s | 735 | 167 |
| wall | 326 s (1,500 rounds) | 79 s (300 rounds) |

**The two fits are the same computation.** Both loaded the same five binned sets (one key per fold, the files built
at 17:28 before either fit). The parameters sections of the saved models are identical, as are kish_ess,
trained_queries, copies and folds_sha256 (53565bcb…). Only the code SHAs differ, and none of those changes touch the
dataset, params or weights path.

**They still diverge from the first tree.**
- Fold 0's tree 0 already differs: leaf values at about 1e-7 relative, one split gain in the 6th digit and one
  default-left flag.
- The cause is float-atomic histogram sums. A near-tied split then flips, and the boosting amplifies it.
- At 50 rounds the per-fold max |d| is 3.4e-5, 3.1e-4, .078, .19 and 1.4. At 300 rounds it is 1.9–8.1, with no row
  bit-equal and top-1 agreement .886.
- This is chaos, not a systematic change: a systematic change would move every fold from tree 0 alike.
- The earlier "1e-5 run to run" (prof/profile_cuda.json) was `weight_swap_50r_maxabs`: one fold, set_weight against
  binned weights, where nothing happened to flip. It is not a run-to-run measurement, and the lab.py comment that
  cited it is corrected (02b6fbc7).

**In board units, one CUDA rerun is a noise draw of the size of many arm deltas.**

Rerun − g-m1 @300, +2q:

| cell | Δ [95% family bootstrap] |
|---|---|
| np·member | +.001 [−.015, +.018] |
| np·non | +.008 [−.019, +.038] |
| pub·member | +.002 [−.005, +.009] |
| pub·non | −.003 [−.013, +.007] |
| np/C1 | −.025 [−.063, .000] (raw −.035 [−.081, −.002]) |
| np/C2 | +.011 [−.007, +.028] |
| pub/C1 | +.011 [−.010, +.031] |
| boardw | +.009 [−.002, +.024] |

At 50 rounds the two agree to ≤ .004 in every population.

- The family bootstrap resamples queries, not the learner. Its intervals do not contain this term: np/C1's raw
  interval excludes 0 between two runs of the same fit.
- Every single-run g-* delta therefore carries a second, unresampled noise term. On np/C1 and pub/C1 it is
  .01–.035, and on boardw about .01.
- In particular, g-m1 − e-m1 on pub/C1 (−.029 [−.054, −.004], entry above) is within about 3× of one rerun's draw.
  It is not evidence of a CUDA-specific C1 loss.
- A g-* arm read needs either a CPU twin (e-*, deterministic) or a delta well outside this band. The CUDA seed arms
  that would have sized it are dropped (one seed per arm). This rerun is the one draw of it there is.
- Decision for the per-fold change: parity holds within CUDA's own noise, and the memory claim holds. It merges with
  the column-only variants and the bin stage.

