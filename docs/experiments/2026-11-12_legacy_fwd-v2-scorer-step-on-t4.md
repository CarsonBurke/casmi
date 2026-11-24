---
date: 2026-11-12
line: legacy
arm: fwd-v2-scorer-step-on-t4
status: legacy
result: fwd-v2 scorer step on T4 fp16 compiled: serving shape 0.74-0.86 ms/row (1.2-1.35k rows/s), K=1024 x 400 queries ~5-6 min per T4; two T4s 2.0x; 5090 ~7.5-10x a T4; fp16 rank-identical to fp32
topics: kaggle-serving, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10880 at b2b89c7b
---
### fwd-v2 scorer step on T4 (2026-11-12, agent kaggle-ops; `data/tmp/kaggle_ops_20261112/fwdstep/`; kernel marvintmb/casmi-fwdstep-bench-run v1-v2)

fwd-v2 scorer step, T4 fp16, compiled + CUDA-graphed: fragcost shape (18.4 spectra/row) 3.55 ms/row (5.1k
pairs/s, pred 6-8k); serving shape (3.76 spectra/row) 0.74-0.86 ms/row (1.2-1.35k rows/s). K=1024 over 400
queries ~5-6 min model time per T4. Two T4s 2.0x with one process per GPU; single-process multi-GPU graph
capture fails (cudaErrorStreamCaptureUnsupported). fp16 vs fp32: top-1 identical, within-query Spearman
>= .9997, per-spectrum |d| p99 < .008 nats; fp32 2.5x slower. Peak 3.1-4.4 GiB fp16, 7.6 GiB fp32. 5090 ~
7.5-10x a T4 (contended; clean rerun 19802 cancelled as not decision-relevant). Not measured on T4: CPU
collation (~450 rows/s per core locally, so 4 vCPU ~ GPU rate: collation must move to the GPU step).

