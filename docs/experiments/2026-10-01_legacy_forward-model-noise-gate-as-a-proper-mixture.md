---
date: 2026-10-01
line: legacy
arm: forward-model-noise-gate-as-a-proper-mixture
status: completed
result: first forward run (10911) collapsed (all-noise, val_ll stuck -5.98); bounded noise-mixture weight + LayerNorm + zero-init FiLM fix trains smoothly (val_ll -2.57/-2.32/-2.18 at 1k/2k/3k)
topics: forward-model, architecture
moved_from: ABLATIONS.md line 2338 at b2b89c7b
---
### Forward model: noise gate as a proper mixture (a fix, not a choice)

The first forward run (job 10911) collapsed:

* During warm-up the gradient norm grew from about 2 to 55, then spiked to 506 at step 1.2k.
* From step 1.3k the noise component explained every peak. Item log-probabilities went to −inf, so
  every gradient through the log-sum-exp was exactly 0.
* val_ll was stuck at −5.98, with explained 0.00.

The fix (807113c) made the collapse structurally impossible:

* The noise weight is a bounded mixture weight (about 0.25 % to 99.75 %).
* LayerNorm at the end of the condition encoder and inside the item head.
* Bounded, zero-init FiLM.

The rerun (job 10925) trained smoothly: val_ll −2.57 / −2.32 / −2.18 at 1k / 2k / 3k. It later died
at step ~11k on an unrelated Inductor bug, fixed by compiling with specialised floats.

