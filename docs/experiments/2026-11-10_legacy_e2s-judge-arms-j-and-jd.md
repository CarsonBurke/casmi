---
date: 2026-11-10
line: legacy
arm: e2s-judge-arms-j-and-jd
status: legacy
result: pre-registration only: E2S judge arms J and JD (np/pub C2/C3 macro vs fwd_ll .257, gf_ll_80 .286; lead predicts J .10-.20); read in 2026-11-10_legacy_e2s-judge-arm-j-result.md
topics: architecture, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10109 at b2b89c7b
---
### E2S judge arms J and JD (2026-11-10, pre-registered 21:25 before either arm starts)

From `t1_best_246k.pt`, 18,001 steps each: J judge-only (listwise among 16, error weight 0), JD alternating
judge and denoising steps. Decision metric: same-formula RR@25 on the A3 frozen rows, np/pub C2/C3 macro, each
arm's `best_judge.pt`, against fwd_ll .257, gf_ll_80 .286, joint_mean .24 (chance about .01; t1's e2s_lr .021).
Rank among 8 mined rivals is a training monitor only: it is the reading that failed to carry for t1.
Predictions: lead, J .10-.20; agent e2s-build, J .05-.15 (central .09), JD within .02 of J and not above it,
validation judge_rr among 8 at .55-.65 (J) and .52-.62 (JD). Control: `judge_swap` (another query's spectra);
a judge whose macro is not at least twice its swap's is ranking by structure prior. Falsifier: J below .08
means the candidate module is not reading the spectrum and the architecture, not the loss, is at fault.
Cost estimate: 2,300-3,500 GPU-s per arm on a shared card plus 400-500 GPU-s of scoring.

Step profile behind the arms (`data/tmp/e2s_20261109/profile/t1.json`, job 19544, card shared with one other
job): forward + backward of one t1 batch 115 ms eager / 48 ms compiled at 32 atoms, 91 / 37 ms at 64 atoms,
11 GiB. Forward time is spread (triangle 9, transition 7, attention 4, co-fragment 4, cross 4, trunk 3-5 ms);
the compiled kernels are many fused LayerNorm and matmul kernels of 1-4 ms with no single one above 10%. So
there is no order of magnitude left in kernels; padding (buckets) and the number of copies per candidate are
where the step-level factors are. t1 logged 10 steps/s (100 ms) while sharing the card; the gap to 37-48 ms
is not attributed.

