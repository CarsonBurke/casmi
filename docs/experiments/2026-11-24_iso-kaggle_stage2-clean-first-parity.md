---
date: 2026-11-24
line: iso-kaggle
arm: stage2-clean-first-parity
status: running
topics: kaggle-serving, eval-protocol, shortcut-leakage
code: scripts/kaggle/isoformer_fp16_parity.py, kaggle/build_assets.py
result: unknown
---

## 2026-11-24: stage2-clean-first-parity (iso-kaggle)

The [Stage 1B control](2026-11-24_iso-kaggle_stage1-runtime-control.md) established exact deterministic eager FP16 parity across the visible-16 K128 slate. Repeat on the first clean Stage 2 artifact solely after the model owner's first slice and NP500 permutation gate finish successfully. This qualifies execution on a row-context head for the shadow pipeline. The final trained model, physical T4 and board activation retain their own gates.

## 2026-11-24 · Conditional CPU and GPU registrations

Wait through queue dependencies on `25334` before staging `runs/isoformer/stage2-clean/ema_s1_ep1.pt`. Explicitly check `perm_control.gate_passed` and `perm_mrr25 <= .11` in that job's report. The builder verifies the exact Kin2 backbone, training stamp and archived extractor at `c172ed1e`. Allow 9–35 wall s, 8–25 CPU-s, 1.0–1.8 GiB RSS, zero VRAM and 0% busy. The minimum is 5 CPU-s and .6 GiB for import and exact staged bytes. Use a 3 GiB / two-CPU lease, zero VRAM. The dependent command runs under `cpujob`; an unadmitted waiter holds no CPU lease.

Compare on the 16 visible queries, eight frozen NP500 queries (2–7 scans) and eight frozen H1 queries (5–19 scans). All are 128-candidate whole-query units. Reuse the registered counted packs and deterministic FP16 protocol with exact shared/native hit widths. Forecast 65–165 wall s, 52–150 CPU-s, 2.4–4.0 GiB host RSS, 3–8.5 GiB device peak, and 10–50% whole-lease busy for the small parity workload. Approximate lower bounds are 12 GPU-s, 15 CPU-s, 1.0 GiB host and 2.5 GiB device across both read paths. Use 5 GiB host, 9 GiB VRAM, an 8.25 GiB allocator cap, two CPUs, 225 s and priority 2. Exact scores and physical ranks gate the run; a failed model-owner permutation gate leaves both dependent jobs unstarted.

The first clean training slice, 25322, saved at update 1,887. CPU stage job 25422 depends on its independent permutation assessment 25334. GPU 25423 depends on successful staging and uses frozen source snapshot `e0d39921f72a`. Each starts only after its predecessor succeeds, so the two qualification jobs request their own resources after the gate.
