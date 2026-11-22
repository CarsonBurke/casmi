---
date: 2026-11-21
line: omni-scale
arm: what-the-grad-clip-clips-zero-gpu-audit-and-the
status: legacy
result: zero-GPU audit: grad clip 1.0 fires every step (core pre-clip median 2.29 kin2, 4.34 m1), near-no-op under NorMuon/AdamW; per-step norm logging built; drop clip if no spikes over 5x in retrain
topics: omni, training-recipe
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 27549 at b2b89c7b
---
### 2026-11-21 · omni-scale: what the grad clip clips · zero-GPU audit, and the no-clip arm planned (lead's "compensating patches")

**How the clip works** (`train.py` `_body`). `clip_grad_norm_(params, 1.0)` runs once per parameter set
(`OmniModel.param_sets`: core, s_state, q_state, readout, inverse, edit, prior), each set clipped to norm 1 on its own.
The logs keep only window means (100 steps, log.jsonl and tb identical) of three norms: core (`grad_norm`), prior,
and the root sum of squares of the other sets (`readout_grad_norm`). There is no per-step trace and no
breakdown below set level. So "which batches spike" and "which module inside core" can't be answered from the
existing logs.

| run | core pre-clip, window mean: min / median / max | aux sets (readout, s_state, q_state) | ce at the end |
|---|---|---|---|
| omni-kin2 (kgroups lists) | 1.78 / 2.29 / 7.17 | 0.02 / 2.59 / 3.11 | .33 |
| omni-m1 (kmine mined lists) | 3.17 / 4.34 / 12.31 | 0.05 / 5.08 / 6.22 | .61 |

**Reading.**
- Both sets are above 1 in every window after the first few hundred steps, so the clip fires every step on core and
  on the aux sets.
- Core's norm falls about 3x from the warm start to the end of the run, smoothly, without spikes in the windowed
  record.
- m1's norms are about 2x omni-kin2's throughout, which tracks its 2x higher list CE (harder, mined negatives). So
  the size is the loss's, not an outlier batch's.
- What the clip does:
  - It turns every step's gradient into a unit-norm direction per set.
  - Under NorMuon (the hidden matrices) that is nearly a no-op.
  - Under AdamW it is nearly a no-op too (lead's correction). betas are (.9, .98), so sqrt(v) tracks a 3x fall over
    the run within about 50 steps and the update divides it out. That fails only where eps (1e-8) is comparable to
    sqrt(v). Checked in m1's ckpt.pt optimiser state:
    - every used element of the emission scalars has sqrt(v) of 2e-6 to 1e-2, far above eps (the zeros are the 4
      unused domains, which get no gradient);
    - Q's and R's biases have sqrt(v) of 1e-4 to 5e-2;
    - the one exception is a (4,) readout parameter (group 4, no decay) with sqrt(v) of 7e-9 to 1.3e-8, about eps.
      It gets essentially no gradient and its updates are halved. That is a dead parameter to look at, not a clip
      effect.

    So the scalars that stop moving (log_sigma_*, t0, beta) stop for their own reason (LR, init or curvature), and
    the ones still moving at full rate are LR-limited (audit above).
- Per-set clipping also equalises sets: the readout gets a unit-norm gradient whatever its loss share.

**Plan for the next omni retrain** (behind the m1 diagnosis, alongside AttnRes; not run):
1. Logging, needed to answer the lead's question:
   - per-step pre-clip norms per set, and per module inside core (S encoder, S rows, E's acquisition scalars, Q),
     folded as window mean and max;
   - the top-5 step norms per window with their step ids, so a spike can be traced to its batch.
   Same graph, a few foreach norms (cost about 0).
   **Built** (f6c4b0f3): one row a step in the run's grad_norms.f32 (step; per set the norm the clip reads; per
   module: each S encoder block and Q block on its own, else its path to depth 2, or 3 in S's encoder). The clip is
   clip_grad_norm_'s ops unchanged, so the step stays KStep's bit for bit. result.json keeps per set its max, its
   largest ratio to its window's median and its spikes over 5x; grad_norms_summary.json has every module's and the
   top-5 steps. The (4,) dead parameter is `readout.attn.bias` (not attn_w, which moved from 0 to about .1): a per-head constant in each cell's softmax, so its gradient is 0 by construction. Removed (6c4b8b54); old checkpoints load with it dropped.
2. Lead decision (2026-11-21): no separate no-clip arm. If the per-step logging of the retrain's first slice shows
   no spikes (no step above 5x its window median), drop the clip in both arms of the retrain and remove it from the
   code. If it shows spikes, trace them to their batches first.
3. The scalar-LR group (above) stays worth reading.

