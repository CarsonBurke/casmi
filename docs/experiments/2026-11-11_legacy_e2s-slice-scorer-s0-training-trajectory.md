---
date: 2026-11-11
line: legacy
arm: e2s-slice-scorer-s0-training-trajectory
status: legacy
result: s0 4 epochs (38,772 steps, 5.03M params) val rr .056 -> .660 (e180 .948, other .511), EMA .665, still rising; swapped-spectrum rr .175 vs chance .030; val only, not comparable to A3/W1
topics: neural-ranker, training-recipe
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10650 at b2b89c7b
---
### E2S slice scorer s0: training trajectory (2026-11-11; agent e2s-build; `runs/e2s/s0`, log `data/tmp/e2s_20261109/logs/slicetrain-s0.log`, predictions `data/tmp/e2s_20261109/train_predictions.txt`)

Tower + factorised likelihood, pair_blocks=1, 5.03M parameters, 4 epochs (38,772 steps, 16-17.5 steps/s, GPU
7.7 GiB), bf16 autocast, gradient of the mean loss clipped at 1.0 then scaled by queries/41 (per-bucket norms
3-117, so the clip always binds). Completed 19:17 MST after eight losses of the queue daemon to systemd-oomd
(resumed from 5-minute checkpoints; jobs 19664 ... 19700).
Validation only: 877 held-out queries on 32-row sampled lists. Not comparable with the evaluation, A3 or W1.

| step | rr | e180 | other | top1 | rr_swap (chance .030) | rr_vs_generated | rr_vs_np |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | .056 | | | | | | |
| 9,692 | .368 | .578 | .259 | | | | |
| 16,961 | .484 | .815 | .312 | | | | |
| 24,230 | .564 | .886 | .397 | | | | |
| 29,076 | .611 | .925 | .448 | .531 | .156 | .527 | .871 |
| 38,772 | .660 | .948 | .511 | .584 | .175 | .580 | .896 |

Final: rr without [M+H]+/[M-H]- .571; rr_vs_uniform .813; rr_vs_decoy .955; EMA rr .665; best selection .7351.
Still rising at the last epoch (cosine schedule ended). rr under swapped spectra is about 6x chance and rose
through training: some of the score is a function of the candidate alone; size not yet separated.
Open: an early scoring-path smoke (job 19689, step-4,846 EMA weights, 83 queries, ~450-row evaluation lists)
read same-formula .040 against `fwd_readout` .473. The full pre-registered evaluation and the split of that gap
(list size and rival kind against pool shift) are pending; no claim about the scorer against W1 until then.

