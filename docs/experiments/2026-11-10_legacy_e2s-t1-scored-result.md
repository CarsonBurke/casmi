---
date: 2026-11-10
line: legacy
arm: e2s-t1-scored-result
status: completed
result: E2S t1 prediction falsified: np/pub C2/C3 macro e2s_lr .021, tour .040, pll_cond .043 vs fwd_ll .257, gf_ll_80 .286 (predicted .25); e180 .053/.186; last 99k denoising steps not run (~4.3 GPU-h)
topics: architecture, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10087 at b2b89c7b
---
### E2S t1 scored: result (2026-11-10; prediction above falsified)

`data/tmp/serve_20261110/e2s/measure_t1_240k.txt` (job 19525; the checkpoint was `runs/e2s/t1/best.pt` at step
258,000, EMA, not 240k as the directory says; A3 frozen shortlist, same-formula RR@25, 2,153 scored queries).

| cell | fwd_ll | gf_ll_80 | e2s_lr | e2s_tour_lr | pll_cond |
| --- | --- | --- | --- | --- | --- |
| np/pub C2/C3 macro | .257 | .286 | .021 | .040 | .043 |
| e180 C2/C3 macro | .688 | .741 | .053 | .186 | .082 |
| all | .407 | .441 | .038 | .103 | .062 |

Predicted `e2s_lr` .25 (.18-.32) on the np/pub macro; got .021. The miss is a factor of ten: I read rank among
8 mined rivals (.45, chance .34) as if it carried to ~500 candidates. The ratio separates the truth from the
average row (+3.8 nats vs -0.5) and not from the best rivals. The conditional likelihood alone (.043) ranks
better than the ratio (.021), so subtracting the unconditional term adds more noise than it removes. Not
checked: whether any of this is a scorer defect rather than the model (masks are a function of the structure,
so cond and uncond terms are twinned; the judge pass will be the first independent reading of the same weights).
By the rule registered above (tournament lift .019 < .02) the judge is the fix to test. Decision: t1's last
99k denoising steps are not run; ~4.3 GPU-hours of denoising produced a ranker near chance on the real task.
Scoring cost: cond 1,166 s at 5,572 copies/s, uncond 618 s, tour 530 s with 94% loader wait (couplings in the
loader); a judge pass is one copy per candidate, 8x fewer than the chain rule.

