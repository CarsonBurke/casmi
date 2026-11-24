---
date: 2026-11-12
line: legacy
arm: fwd-v2-step-precision-film-condition-encoder-in-fp32
status: legacy
result: bf16 error came from FiLM input rounding; fp32 condition encoder + FiLM costs +0.3% and cuts max abs d spec_ll vs fp32 .46 -> .12 (fp16 .055 -> .010); all-fp32 is +29%
topics: forward-model, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10924 at b2b89c7b
---
### fwd-v2 step precision: FiLM/condition encoder in fp32 (2026-11-12, agent e2s-build; jobs 19861, 19876, 19877; `data/tmp/e2s_20261109/train_predictions.txt`)

Cause of bf16 error: not reductions (already fp32) but bf16 rounding of FiLM's input (one row per spectrum,
shifts all its pairs together, survives the item head's LayerNorm); fp32 outputs on bf16 inputs do not help
(.12-.20). Fix: condition encoder + FiLM in fp32 under any autocast. Group set GPU 1,236 -> 1,240 us/row
(+0.3 %). Max / p99 |d spec_ll| vs fp32: fragcost .46/.16 -> .12/.042; group .42/.14 -> .074/.033. fp16
(T4 serving) .055/.073 -> .010/.014. Molecule encoder + fragment MLPs also fp32: .074/.070 at +22 %; all
fp32: +29 % (step is gather/scatter-bound; pred +150-300 %, wrong). Decision (lead): fix alone; rank
agreement vs fp32 reported per checkpoint.

