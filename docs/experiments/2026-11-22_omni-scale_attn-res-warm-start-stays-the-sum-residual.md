---
date: 2026-11-22
line: omni-scale
arm: attn-res-warm-start-stays-the-sum-residual
status: completed
result: arm A (full attention residuals in S's molecule encoder, warm from kin2) is null, S1 sel −.007 ± .006 against omni-m1 paired; the depth weights never left uniform (entropy ≥ .998), so the sum residual stayed a stationary point; closed, no from-scratch run
topics: omni, architecture, training-recipe, checkpoints-ema
parent: 2026-11-21_omni-scale_trunk-upgrade-and-a-latentmoe-arm-design.md
code: src/casmi/transformer.py (AttnRes, depth_entropy), src/casmi/omni/train.py (fresh_attn_res, load_kinetics), tests/test_attn_res.py
runs: runs/omni/ladder/omni-a-attnres (mlq 23052), control runs/omni/ladder/omni-m1
scratch: data/tmp/omniscale_20261121/attnres/a_flags.txt
---

## 2026-11-22: attn-res-warm-start-stays-the-sum-residual (omni-scale)

**Question.** Arm A of the trunk-upgrade design (parent record): does replacing the sum residual of S's molecule
encoder with full attention residuals (a learned softmax over all earlier block outputs, one zero-initialised
pseudo-query per reader, so step 0 is exactly the sum residual) improve omni on m1's recipe?

**Prediction (registered in the parent, before the run).** Against its control:
- S1 sel +.002 [−.006, +.010];
- W1 top1 +.002 [−.008, +.012];
- np/C3 .00 ± .04;
- spectrum NLL within ±.01;
- depth weights off uniform (entropy below .9 of max) in at least the last two blocks;
- falsified as a gain if S1 < 0 and W1 < 0.

**Treatment and control.**
- Treatment: omni-m1's flags plus `--attn-res`, warm from kin2's ema_16400.pt. The 13 × 256 query is the one fresh
  tensor, on the run's own schedule (AdamW, base lr 4e-4, cosine); everything kin2 loaded stays on the warm
  schedule.
- Control: omni-m1, paired step for step through `--control-dir` (same index, same plan digest, same read
  schedule).
- 2,832 steps, one unit epoch.

**Data and code.** kmine/lists_r0, edges_m1b over edges_m1 (m1's). Code as in the header.

**Evaluation.** S1 reads every quarter epoch (fast subset) and a full S1 read at the end. Paired per query against
the control's read at the same step.

| step | read | sel | vs m1 (sel) | vs m1 (NLL) |
|---|---|---|---|---|
| 708 | fast | .7173 | +.004 ± .010 | +.001 ± .006 |
| 1416 | fast | .7429 | +.003 ± .011 | −.009 ± .006 |
| 2124 | fast | .7504 | +.010 ± .011 | −.017 ± .006 |
| 2832 | full (n=882) | .7197 | **−.007 ± .006** | +.000 ± .003 |

- **Depth entropy** at the last read, per reader: 1.0, .998, .999, .999, .999, .999, 1.0, .999, 1.0, .999, .999,
  1.0, 1.0. The prediction that the weights would leave uniform is falsified at every reader.
- **Query row norms** at the end: 0 for reader 0, which reads x alone and so gets no gradient; .032–.049 for the
  rest. At RMS-normalised values, d = 256, a row of norm .045 gives logits of at most about .7 × cos. The mixture is
  the sum to within the entropy shown.
- **Calls against the predictions:**
  - S1 lands just below its band.
  - NLL holds.
  - W1 was not read: the network is m1 to within the entropy shown.
  - The falsification clause's S1 half holds, and its W1 half is unread.
  - By the +.006 rule for B (the parent), no B.

**Mechanism (the general lesson).**
- The query was not starved: it ran at the run's fresh rate (4e-4 peak, 5× the warm groups' 8e-5 peak). Over 2,832 Adam steps, a
  consistent-sign gradient would move each element about .6; the elements' RMS ended at about .003 (row norm .045
  over 256), under 1/100 of that.
- Its gradient had no consistent direction. A trunk trained to convergence with the sum residual has every
  downstream block tuned to the summed stream's scale and mixture. Any reweighting of depth first moves the stream
  off what those blocks expect. To first order, the sum is a stationary point of the warm loss in the query
  directions, and weight decay holds the query near zero.
- So a zero-init architecture addition that is exact at step 0 is safe to load, and for the same reason it is
  unlikely to be found useful by a short warm fine-tune. It tests "does the warm net want to move here", not "is
  the architecture better".
- A fair test of attention residuals is a from-scratch rung-2 run. That is a full rung-2 cost; the lead closed the
  arm without one (2026-11-22).

**Job notes.** mlq 23052, 685 s wall.
- VRAM was 16.7 G against 14 G declared.
- Host: 10.0 G resident, 8.3 G anon, reclaimed at MemoryHigh 44,658 times under its 14 G cap.
- Runs on m1's recipe are now declared at 17 G VRAM and 16 G host.
