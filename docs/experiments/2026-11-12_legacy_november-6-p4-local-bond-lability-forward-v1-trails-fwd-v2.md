---
date: 2026-11-12
line: legacy
arm: november-6-p4-local-bond-lability-forward-v1-trails-fwd-v2
status: legacy
result: P4 local bond-lability forward v1 culled at step 2960: ranking macro MRR@25 .131 vs fwd-v2 control .238 (val_ll -1.805 vs -1.405); underfits, ~5x cheaper per step
topics: forward-model, architecture
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6817 at b2b89c7b
---
### November 6: P4 local bond-lability forward v1 trails fwd-v2 by half at matched steps (culled)

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-05--p4-implemented-local-bond-lability-forward-model).
`runs/forward/local_v1` (mlq 18046, `architecture=local`, 55.6k params, `d_atom` 64, 2 message-passing
rounds, `d_frag` 32), same manifest, schedule and optimiser as the control `runs/forward/fcp_ctl`
(fwd-v2 recipe). Autoculled at step 2960/8910: neither raw nor EMA `ranking_macro_mrr25` improved materially
for 8 evaluations (val_ll is not monitored and kept improving); exit 3 is the cull.

| EMA, step 2960 | local_v1 | fcp_ctl | fcp_ctl best (3552) |
|---|---|---|---|
| val_ll | −1.805 | −1.405 | −1.384 |
| ranking macro MRR@25 | .131 (best EMA .143 at 1776; raw .144 at 1628) | .238 | .244 |
| np/C2 (n 46) · np/C3 (n 40) | .163 · .055 | .164 · .212 | .176 · .218 |
| pub/C2 (n 235) · pub/C3 (n 94) | .163 · .145 | .277 · .298 | .286 · .296 |

- Ranking stops improving by step about 1200 while val_ll keeps improving slowly.
- The deficit is clearest on pub (329 queries). The np cells hold 40–46 queries each, and the control's own
  np/C2 swings between .12 and .22 over the same steps, so np/C2 matching the control and np/C3 drifting
  down (.106 → .055) are within noise.
- Compute: 2,555 s of wall time for 2,960 steps, including 20 evaluations at about 40–50 s per ranking pass
  (raw + EMA), under shared load. Training per step is at least about 5× cheaper than fcp_ctl's about
  2.7 s/step, but this run does not isolate the exact ratio.

Reading (revisable): a sum of local cut-bond logits with a 2-round, 64-wide atom state can't represent
what fwd-v2's pair-coded transformer uses on pub/C3 rivals. The val_ll gap (0.4 nats per peak) says it
underfits; it is not a ranking-objective mismatch. Untested explanations: receptive field (2 hops),
no fragment-level stability term, no pair/shortest-path geometry. Its standalone score is about half
fwd-v2's, so it is unlikely to add to a stage-2 combiner either. That last point is untested.

