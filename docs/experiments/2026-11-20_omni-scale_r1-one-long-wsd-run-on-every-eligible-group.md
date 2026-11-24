---
date: 2026-11-20
line: omni-scale
arm: r1-one-long-wsd-run-on-every-eligible-group
status: stopped
result: withdrawn: 12k-step WSD run on all 34,480 groups cancelled before running (job 22416); critiques found every scorer trains on lists unlike those it serves; redirected to phase 2
topics: omni, training-recipe
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22340 at b2b89c7b
---
### 2026-11-20 · omni-scale R1: one long WSD run on every eligible group (steps x data) · planned

**Run.** `--ladder omni` (omni-kin2's recipe: E kinetics, donor matching,
group units, Q, R, scalar prior, warm from kin2's ema_16400) on
kgroups_all instead of kgroups: all 34,480 eligible groups, 1.7x the list
groups. The series guard is on. The schedule is WSD (`--schedule wsd
--decay-share 0.2`, sqrt decay over the last 2,400 steps, both the run's
and the warm start's). The run is 12,000 steps, 2.48 unit epochs at
4,845 steps an epoch (plan on CPU, `plan_long.json`). It reads S1 every
1,500 steps and every set at 3k/6k/9k/12k. There is no autocull.

**Why WSD.** The constant-phase EMA checkpoints read many run lengths
from one run. One caveat: a constant-phase read is not annealed. So the
3k/6k/9k reads are lower bounds on what a run decayed at that length
would give, and only 12k is a decayed read.

**Price.** Steady state is 30.6 ms/step on an idle host (gpufast).
omni-kin2 ran at 116 ms/step at host load 130. So 12k steps cost 6-23
min, plus 8 reads at ~20 s, plus compile, in four or five 15-min slices
with `--resume` (a checkpoint at every read). Peak VRAM for omni-kin2
was 11.9 GB, so the job runs at `--max-parallel-runs 2`.

**Prediction.**
- sel(12k) - sel(3k) = +.005, range -.005 to +.015 (held-free S1, 780
  queries).
- The NLL excess keeps falling, by more than sel moves.

**Decision rule (with R2).** I call omni under-trained or under-sized
only on one of these:
- an S1 held-free gain of at least +.010 at z >= 2;
- a W1 same-formula CI that excludes 0, with a gain of +.015 or more.

Anything less is "trained enough at this size": the next gain is in the
data, not the steps.

**Cull (lead).** If sel is flat at 6k and the full-peak arm (omni2's)
looks better, R1 is stopped there.

**Outcome: cancelled before it ran (lead, 2026-11-20).** Two critiques
(`docs/briefs/2026-11-20/macro-1.md`, `data/tmp/critic_20261120/critique.md`)
find the same defect: every scorer trains on lists unlike the lists it
serves. My own record above already says steps and NLL don't move
ranking. R2 (width) is cancelled too. Job 22416 never started. The line
is redirected to phase 2 below.

