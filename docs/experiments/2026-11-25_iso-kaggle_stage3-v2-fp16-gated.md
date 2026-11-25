---
date: 2026-11-25
line: iso-kaggle
arm: stage3-v2-fp16-gated
status: stopped
topics: kaggle-serving, eval-protocol, shortcut-leakage
code: kaggle/build_assets.py, scripts/kaggle/isoformer_fp16_parity.py
result: "Right-spectrum-nominated Stage 3 v2 permutation MRR@25 .1517 exceeded .11; the exact random expectation on that head is .12782 vs .10103 on the full DB. Shadow staging and W1 FP16 parity skipped. A full-roster model gate remains open."
---

## 2026-11-25: stage3-v2-fp16-gated (iso-kaggle)

The [signed K128 preflight](2026-11-25_iso-kaggle_stage3-library-projection.md) verified the four panels' physical candidate, acquisition and geometry bindings. Begin trained-model parity on the eight registered W1 K128 bags, covering 1,024 candidates and 2,304 counted graph–acquisition pairs. Both paths must read the same exact staged head and V2 backbone, use the same signed sidecar and compare every FP32 score and ABSENT channel bit and physical rank. Force the eager SM75 FP16 dispatch on the 5090. A physical T4 and a signed live donor producer remain separate gates.

CPU staging depends on success of owner job 25753. Verify its report's explicit gate and permuted NP500 MRR@25 ≤ .11 before copying weights. Require the held RAG score receipt to name the frozen head SHA `39e867c654a4beda05a9495370a7cde86d9c7fed6ee892c83e75e688e2217fc8` and independent V2 backbone SHA `f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea`. Stage a local shadow bundle with archived runtime `c8a6fa54` and bind the gate, source scores and weights in the qualification receipt. No upload or serving activation. Forecast 10–32 wall s, 8–30 CPU-s, .9–1.9 GiB peak RSS, zero VRAM and 0% GPU busy. The staging floor is the exact two-weight copy and overlay verification, at least 5 CPU-s and .65 GiB. Use two CPUs, a 3.5 GiB cap and 95 s through `cpujob` inside its dependent mlq allocation. [Stage driver](../../data/tmp/iso_kaggle_20261124/stage-v2-fp16-gated.sh)

The first GPU read depends on successful staging. Forecast 18–62 wall s, 16–64 CPU-s, 2.2–4.0 GiB host RSS, 4.5–9.8 GiB peak process VRAM and 20–55% whole-lease busy. The two exact comparative passes require at least 4 GPU-s, 8 CPU-s, 1.15 GiB host and 3.5 GiB device memory. Use priority 2, two CPUs, a 5.5 GiB host cap, 11.5 GiB declared VRAM, a 10.5 GiB Torch allocator cap and 100 s. Keep the native held checkpoint comparison local and separate from promotion.

CPU 25768 waits for 25753, and GPU 25770 waits for 25768. The archived scoring code and parity runner match the relevant files in frozen snapshot `b3678bcc24ac`. The latter excludes the pending isotope-column CUDA Graph change. W1 sidecar manifest SHA `ce90a61931f702acaf6862bf6e049d14ca805352eb255a28200dc4878c841264` matches the preflight. Queued dependents reserve no running CPU or GPU allocation.

## 2026-11-25 · Stage 3 v2 fails the independent gate

Job 25753 reported NP500 permuted MRR@25 of .1517 against the .11 ceiling and exited 1. Its eval lease used 230.87 wall s, 263.29 CPU-s, 3.13 GiB peak host RSS and 16.7 GiB peak process VRAM. The wrapper measured 39% GPU busy and 84,009 MemoryHigh events. Both dependent jobs skipped before admission. This checkpoint remains out of the Kaggle bundle. [Independent permutation report](../../data/tmp/gemini_20261124/stage3_v2_eval/np500_k64_perm_report.json)

## 2026-11-25 · Measure the right-nomination control's null expectation

The model owner found that 25753 scored permuted acquisitions on candidates shortlisted by right-spectrum Kin2. The top-k merge also carries the proposal's scores into the lower-ranked tail. Both paths let the original acquisitions influence the control. The old result diagnoses that specific shortlist protocol. Compute the exact expected MRR@25 of independent random ranking over the frozen ISO-scored head with its original tail policy, and over all scorable candidates in the permuted DB geometry. Use the original 500-query denominator and deduplicate by the same key used in the evaluator. Preserve empty or unsupported truth queries as misses. This measures nomination's contribution to the null and does not set a new release threshold. Forecast 2–9 wall s, 2–8 CPU-s, .35–.85 GiB peak RSS, zero GPU and VRAM. Lower bounds for the indexed join, Parquet projection and exact expected ranks are 1.5 CPU-s and .25 GiB. Use two CPUs, 2 GiB and 30 s through `cpujob`. [Audit code](../../data/tmp/iso_kaggle_20261124/audit-stage3-perm-nomination.py)

CPU 25809 verified unique `(qid, ik14)` keys. The right-nominated head scored 24,787 candidates and included 475 truths. The full permuted DB geometry contains 303,162 scorable candidates and all 500 truths. Exact null expectation is .12782 on the right-nominated head and .10103 on the full roster. The fallback tail changes no truth's top-25 reciprocal rank on this tape. The actual head read reproduces .1516946, or +.02387 over the conditional null. The .11 ceiling is below the conditional null mean, and a conditional-null draw can still fall below .11. The model must be read on the full roster to apply the intended gate. The foreground measured about one run second. The 13 ms mlq sample captured .015 CPU-s and 7.5 MB RSS before the short workload completed, so it does not establish the resource peak.

Extend the same exact minimum-truth-rank calculation to the second moment. Sum independent per-query variances for the standard deviation of the panel mean. This puts one sampled random rollout on the same scale as the exact mean. Capture the single process's full CPU and peak RSS with `casmi.usage.process`. Forecast .4–3 wall s, .35–3 CPU-s, .12–.35 GiB peak RSS, zero GPU and VRAM. Floor .3 CPU-s and .1 GiB for vector joins and reading three Parquet projections. Use two CPUs, 1 GiB and 20 s through `cpujob`.

CPU 25811 reproduced both exact means and measured random-panel standard deviations .00777 on the right-nominated head and .00644 on the full roster. The single process took .42 wall s and .59 CPU-s at .34 GiB peak RSS. Zero VRAM, GPU busy and MemoryHigh. A single random rollout can differ from its expectation. The full-roster model read still decides the registered .11 gate. [Exact null receipt](../../data/tmp/iso_kaggle_20261124/stage3-v2-perm-nomination-audit.json)
