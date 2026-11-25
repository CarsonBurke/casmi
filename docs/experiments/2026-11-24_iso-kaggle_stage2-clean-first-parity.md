---
date: 2026-11-24
line: iso-kaggle
arm: stage2-clean-first-parity
status: completed
topics: kaggle-serving, eval-protocol, shortcut-leakage
code: scripts/kaggle/isoformer_fp16_parity.py, kaggle/build_assets.py
result: "First clean Stage 2 passed permuted NP500 MRR@25 .1082 and tail-decoy delta .0002. Visible-16, NP500 and H1 matched all FP16 score bits and ranks on 4,096 rows in 32 queries. Visible plain answers matched byte for byte. H1 peaked at 10.97 GiB on the 5090 SM75 path."
---

## 2026-11-24: stage2-clean-first-parity (iso-kaggle)

The [Stage 1B control](2026-11-24_iso-kaggle_stage1-runtime-control.md) established exact deterministic eager FP16 parity across the visible-16 K128 slate. Repeat on the first clean Stage 2 artifact solely after the model owner's first slice and NP500 permutation gate finish successfully. This qualifies execution on a row-context head for the shadow pipeline. The final trained model, physical T4 and board activation retain their own gates.

## 2026-11-24 · Conditional CPU and GPU registrations

Wait through queue dependencies on `25334` before staging `runs/isoformer/stage2-clean/ema_s1_ep1.pt`. Explicitly check `perm_control.gate_passed` and `perm_mrr25 <= .11` in that job's report. The builder verifies the exact Kin2 backbone, training stamp and archived extractor at `c172ed1e`. Allow 9–35 wall s, 8–25 CPU-s, 1.0–1.8 GiB RSS, zero VRAM and 0% busy. The minimum is 5 CPU-s and .6 GiB for import and exact staged bytes. Use a 3 GiB / two-CPU lease, zero VRAM. The dependent command runs under `cpujob`; an unadmitted waiter holds no CPU lease.

Compare on the 16 visible queries, eight frozen NP500 queries (2–7 scans) and eight frozen H1 queries (5–19 scans). All are 128-candidate whole-query units. Reuse the registered counted packs and deterministic FP16 protocol with exact shared/native hit widths. Forecast 65–165 wall s, 52–150 CPU-s, 2.4–4.0 GiB host RSS, 3–8.5 GiB device peak, and 10–50% whole-lease busy for the small parity workload. Approximate lower bounds are 12 GPU-s, 15 CPU-s, 1.0 GiB host and 2.5 GiB device across both read paths. Use 5 GiB host, 9 GiB VRAM, an 8.25 GiB allocator cap, two CPUs, 225 s and priority 2. Exact scores and physical ranks gate the run; a failed model-owner permutation gate leaves both dependent jobs unstarted.

The first clean training slice, 25322, saved at update 1,887. CPU stage job 25422 depends on its independent permutation assessment 25334. GPU 25423 depends on successful staging and uses frozen source snapshot `e0d39921f72a`. Each starts only after its predecessor succeeds, so the two qualification jobs request their own resources after the gate.

## 2026-11-24 · Recover the final CPU audit

GPU 25334 finished all three scoring arms and wrote both reports. The model passed the NP500 permutation ceiling at .1082, with median residual rank correlation .1174. The final inline Python summary failed at literal escape characters inside its f-string, so jobs 25422 and 25423 were skipped. Recompute the registered tail-decoy criteria from the existing files, on the common finite physical keys. Require every finite K64 row to be present. Bind the immutable checkpoint, both reports and all three score artifacts in the result. Forecast 1–6 wall s, .8–6 CPU-s, .2–.65 GiB RSS, zero device memory and 0% busy. Lower bounds are .6 CPU-s and .12 GiB for the indexed join and hashes. Use two CPUs and 1.5 GiB via `cpujob`. Reuse the original staging and GPU forecasts only if the recovered checks pass.

CPU 25453 recovered the gate across 24,787 common finite score rows and all 500 queries. K64 .6019, the added-random-decoy read .6021 and permuted .1082 pass the registered MRR checks. Residual absolute drift had median .00193, p99 .5293 and maximum 5.2804. The .00176 K64 advantage over Kin2 has 90% CI [−.01466, +.01817]. This is a candidate for serving qualification, with its ranking gain unestablished. The CPU-only job took 2 s in the foreground and reserved zero VRAM, with 0% GPU busy. Its reported .01 GiB RSS and .027 CPU-s came from the initial sample and do not cover the full observed attempt. [Recovered audit](../../data/tmp/iso_kaggle_20261124/first-clean-audit.json)

Run the registered CPU staging and GPU retry against this exact SHA-256 witness, with the original estimates and reservations. CPU staging verifies the recovered audit before copying anything and the dependent GPU job does not start until staging succeeds.

## 2026-11-24 · Visible and NP500 pass, H1 cap retry

CPU 25465 staged the exact audited checkpoint. GPU 25467 matched all four score channels bit for bit and every rank on visible-16 (2,048 rows) and NP500 K128 (1,024 rows). Their shared-reader calls took 25.60 s and 16.35 s. The H1 shared arm reached 8.80 GiB device use and refused a further 1.38 GiB contiguous eager gather allocation at the 8.25 GiB allocator cap. The entire attempt took 97 wall s, 102 CPU-s and 2.9 GiB peak anon, with 13% whole-lease busy. Keep the passing panels and retry only the H1 read under a declaration within the T4 envelope.

Expected H1 floor from the failed allocation is 10.18 GiB including context. Forecast 10.4–13.0 GiB device peak, 22–65 wall s, 18–55 CPU-s, 2.1–3.6 GiB RSS and 15–50% lease busy. The kernel work accounts for roughly 8 GPU-s in the 16 heavy comparative reads, with a 4 CPU-s and .8 GiB host minimum. Use 5 GiB host, 13.5 GiB VRAM, a 12.25 GiB allocator cap, two CPUs, priority 2 and 110 s. This repeats the exact eight H1 cases, the prior checkpoint and source, and the deterministic eager SM75-path policy.

CPU 25465 used 13.13 wall s, 10.03 CPU-s, 1.05 GiB RSS, zero MemoryHigh and zero GPU. GPU 25467 reserved 9 GiB and peaked at 8.80 GiB before the H1 allocator refusal. The wrapper measured 12.6% GPU busy, and gpulog measured 13.7% over 90 sampled seconds. GPU 25472 is the H1-only retry. [Visible receipt](../../data/tmp/iso_kaggle_20261124/first-clean-visible/parity.json) · [NP500 receipt](../../data/tmp/iso_kaggle_20261124/first-clean-np500/parity.json)

## 2026-11-25 · Visible answer boundary replay

Reapply the two audited visible FP16 score receipts to the archived 500-row-per-query writer input. Require its physical roster to cover exactly the archived Stage 2 shortlist and reproduce the frozen incumbent plain answers byte for byte as a control. Compare both reranked physical score tapes and both serialized plain-answer CSVs. Record queries with changed answer order or membership and answer counts. This verifies the answer boundary with clean weights on existing data. It leaves writer forward scoring and draws for the production checkpoint qualification.

Forecast 8–30 wall s, 8–36 CPU-s, .45–1.05 GiB RSS, zero VRAM and 0% GPU busy. The indexed joins and frozen metric-key deduplication across 16 shortlists require at least 3 CPU-s and .25 GiB resident including release imports. Use `cpujob` with two CPUs, 2 GiB and 65 s. Reuse the archived incumbent rows and existing qualified score tapes.

CPU 25512 reproduced the incumbent plain CSV byte for byte from the archived writer input. The shared and native FP16 scores produced identical float64 reranked scores on all 8,000 writer input rows and byte-identical CSVs using the frozen metric-key deduplication. Both had 25 valid answers for all 16 queries. Answer membership and order each changed from incumbent on every query. The replay stopped at the writer input and the plain answer path. The foreground measured 2 wall s; mlq's sample at 1.02 s captured .91 CPU-s and .13 GiB RSS. The warm metric-key cache left a single deduplication work item in the replay. Zero MemoryHigh, VRAM and GPU busy. [Replay](../../data/tmp/iso_kaggle_20261124/replay-visible-answers.py) · [Receipt](../../data/tmp/iso_kaggle_20261124/first-clean-visible-answers.json)

## 2026-11-25 · H1 passes with the larger allocator cap

GPU 25472 matched all four score channels bit for bit and all physical ranks on 1,024 H1 rows, eight K128 queries with 5–19 scans. The shared call took 26.03 s and reserved 9.55 GiB in PyTorch, and the native read took 19.17 s and reserved 10.25 GiB. The 51.4 s attempt used 55.23 CPU-s, 2.77 GiB peak RSS (2.58 GiB anonymous), zero MemoryHigh and 10.97 GiB peak process VRAM. The wrapper attributed 31.9% GPU busy to this job; gpulog measured 35.9% over 50 sampled seconds. The three panels now cover 4,096 exact candidates in 32 queries on the 5090 dispatching the eager SM75 branch. A physical T4 throughput and memory check, writer scoring and draws, and the final serving checkpoint remain separate. [H1 receipt](../../data/tmp/iso_kaggle_20261124/first-clean-h1/parity.json)

## 2026-11-25 · Mature checkpoint gate

The model owner's final Stage 2 experiment 25618 tested the 10,355-update checkpoint independently. Its NP500 K64 permutation control scored .1564 against the registered .11 ceiling. Keep that artifact out of serving. The earlier audited 1,887-update shadow checkpoint and its numeric receipts retain their original scope. [Mature checkpoint audit](../../data/tmp/gemini_20261124/stage2_clean/ep3_k64_report.json)
