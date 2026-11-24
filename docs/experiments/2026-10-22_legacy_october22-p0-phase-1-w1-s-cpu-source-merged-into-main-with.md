---
date: 2026-10-22
line: legacy
arm: october22-p0-phase-1-w1-s-cpu-source-merged-into-main-with
status: legacy
result: CPU parity of W1's merge into main: rank_score bitwise equal on 1,371,319 shortlist rows, stage-2 refit byte-identical (headline 0.5415), judge log identical; no model run
topics: compute-infra, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5886 at b2b89c7b
---
### October22: P0 phase 1, W1's CPU source merged into main with parity (no model run)

W1's ranker, pools, guided generation, env prior, judge (`casmi.studies.arm_rr`, `lb_calibration`), studies and
checkpoint/cache/molstore come from the Oct 11 omni archive (`data/organization/v13-20261011/omni/source`) by a
three-way merge against `omni` 7aa6664. Parity, all on CPU:
- W1's five stage-2 boosters re-scored through main's `casmi.rank`: `rank_score` and `rank_score_non_np` bitwise
  equal on all 1,371,319 shortlist rows of `ranked_v3frag_g_s2`.
- W1's stage-2 fit rerun on main (`data/tmp/v10_g/fit.sh`, 8 threads): the five boosters and the ranked table
  byte-identical, headline 0.5415.
- Judge: main's `arm_rr` + `lb_calibration --boot 2000` give a log byte-identical to the frozen tree's, and
  W1bag's per-query RRs equal the stored `g_bag8` exactly.
- Combiner inputs (400 queries, 5.27 M rows), `molstore.build_store` (12,691 molecules, 15 arrays), transformer
  and optimisers at their defaults: equal to before the merge.

`chem.py` stays at HEAD: the corrected-corpus metric audit pins its hash, and the merge's `metric_key(stereo=)`
flag broke that pin. W1's model, scoring and submission code (`combined`, `critic`, `joint`, `omni`, `peaks`, W1's
forward/inverse trainers and scorers, `submit`) is deferred to phases 2–3. Whether the official metric keeps
stereo is still undecided; it changes 9 queries' truth keys. Report: `data/tmp/p0_parity_20261022/REPORT.md`.

P1 (W2 bags A2 mined8x and A3 mined8x + env against W1's bag C) is packaged in `data/tmp/w2_p1_20261022/`
(`run.md`, `protocol.json`). It is not run: the GPU stages are unauthorised. The CPU stage 00 reproduces C's
stage 1 and C's bag in the frozen tree before any arm output (R1, R2). Bag C was built by `data/tmp/guided/chain.sh`
with no thread setting, so at 24 threads; W1's production fit ran at 8. The arms therefore fit at 24. The
env-prior dry runs at 8 threads (`ranked_v3frag_g_s2_env*_bag8`) fail the judge checks against C: A3-like env bag
judge +0.0005, P(>0) 0.565; headline +0.0072 [−0.0002, +0.0148]; the env-novelty bag judge +0.0016, P(>0) 0.709. Their difference from C also carries the
thread-count change. Two pub C2 truths (qids 767, 1711) have stereoisomers among v3_mined8x's trainable decoys.
They are exempted, and the gate must also pass without them: a recorded deviation from the plan's leakage
precondition.

