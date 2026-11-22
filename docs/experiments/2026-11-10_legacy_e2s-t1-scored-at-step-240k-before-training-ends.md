---
date: 2026-11-10
line: legacy
arm: e2s-t1-scored-at-step-240k-before-training-ends
status: legacy
result: pre-registration only: score E2S t1 at ~240k steps (predicted np/pub macro e2s_lr .25, tour >= gf_ll_80 .279 P .5); read in 2026-11-10_legacy_e2s-t1-scored-result.md
topics: architecture, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10051 at b2b89c7b
---
### E2S t1 scored at step ~240k, before training ends (2026-11-10, pre-registered while job 19525 runs)

`runs/e2s/t1/best.pt` (EMA, best validation rr .451) on the frozen A3 rows, passes cond/uncond/tour, run beside
the trainer. Prediction unchanged from Revision 2 for the np/pub C2/C3 macro: `e2s_lr` .25 (.18-.32), i.e. near
`fwd_ll`; `e2s_tour_lr` at or above `gf_ll_80` (.279) with P = .5. C3 cells: `e2s_tour_lr` within .03 of
`gf_ll_80` on np C3, below it on pub C3 (training chemistry is furthest there). Validation says the chain-rule
rank has been flat since step 90k while pairwise accuracy rose to .73, so if the tournament does not lift the
macro by at least .02 over `e2s_lr` the pairwise signal is not reaching the ranking and Revision 3's judge is the
fix to test, not more of this training. Use decided by the result: any cell where E2S alone beats the best
single reference makes it a Stage-2 feature at once (agent e2s-serve is building that path).

