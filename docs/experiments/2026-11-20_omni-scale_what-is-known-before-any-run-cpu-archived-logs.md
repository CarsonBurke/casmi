---
date: 2026-11-20
line: omni-scale
arm: what-is-known-before-any-run-cpu-archived-logs
status: completed
result: archived logs: omni NLL excess does not predict ranking (S1 sel and NLL move independently); train top1 .87-.90, CE barely moves; weak cell is S1 other (non-e180), so little expected from steps alone
topics: omni, training-recipe, e180
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22327 at b2b89c7b
---
### 2026-11-20 · omni-scale: what is known before any run · CPU, archived logs

- **The "gap still narrowing" is the NLL excess, and the NLL does not
  predict ranking.** Across the omni ladder, S1 sel and the NLL excess
  move independently.
- **omni underfits its own units and does not memorise them.** Train
  top1 is .87-.90 on the training lists, and the CE barely moves over an
  epoch. Train and held-out ranking sit at the same level.
- **The weak cell is S1 "other" (non-e180).** That points at what omni
  trains on (lists, inputs) more than at how long it trains.
- So I expect little from steps alone. The ladder below is built to show
  that cheaply, rather than assume it.

