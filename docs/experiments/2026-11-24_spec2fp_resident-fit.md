---
date: 2026-11-24
line: spec2fp
arm: resident-fit
status: completed
topics: inverse, training-recipe, np-chemistry
code: scripts/spec2fp/train.py
result: 16,384 updates, prior BCE .1159 and posterior .0917, 19.10% Enveda-180 scan occurrences, 3.7 GiB VRAM, 57% GPU-busy under shared admission.
---

## 2026-11-24: resident-fit (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Full resident fit

The [50-step profile](2026-11-24_spec2fp_cuda-profile.md) measured 6.84 ms per update on the [signed fit input](2026-11-24_spec2fp_resident-fit-pack.md). Run 16,384 replays plus three replay-priming updates, with fixed model, objective, split, .25 acquisition cap, and cosine learning-rate decay. This is 3.67M main bitwise bags and 524,288 additional contrastive bags. It gives an expected 123 public-NP owner presentations, 15 other-public and 4.3 Enveda-180 per owner in their own cohorts. The fit is selected by this fixed budget, with no outer tuning. Audit the separate prior, posterior and contrastive losses. Assess posterior bit calibration on the internal partition and all ranking and spectrum-use gates separately. Expect posterior BCE below the formula prior and same-formula list loss below log(16).

**Compute forecast.** At .006839 s per profile replay, the measured minimum is 112.1 GPU-s for 16,384 updates. Forecast 105–145 replay GPU-s and at least 80% GPU busy on an otherwise comparable lease with shared warm compile caches. Protect 2.5 GiB host and 4.7 GiB VRAM, from 1.7 GiB anon and 3.7 GiB process VRAM peaks with at least 25% slack. Forecast the same ~1.4 GiB input resident minimum and 2.8–3.1 GiB torch allocated peak. Set the attempt limit to 195 s to include measured staging, possible cold compilation and replay variance.

## 2026-11-24 · Full-budget timing correction

Job 25060 reused the warm compile cache and reached at least 14,848 replays within a 195 s attempt while a second training job shared the card. It reached the time cap before writing a checkpoint. The workload's observed upper estimate is 220 GPU-lease s for the replays at that contention, versus the isolated 112.1 s analytic profile floor. Retry the same fixed 16,384 updates, source snapshot and resource declarations at priority 2 with a 285 s limit. The fit and held-out gates stay unchanged.

## 2026-11-24 · Measured fixed fit

Job 25079 completed and froze checkpoint af78c6abcb2538dba0eb053060a6e4c3ce945d4d08b86065af6ddcc5b2cf080d under data/tmp/spec2fp_20261124/fit-r1/model.pt. Mean prior and posterior bit BCE were .11590 and .09172. Mean contrastive list loss was .10825. Enveda-180 contributed 1,444,441 out of 7,561,565 physical scan occurrences (19.10%) and the sampler enforced the 25% cap in every batch. Input staging took .83 s and warm compile plus priming 4.42 s. Replay wall was 186.076 s and the CUDA event window was 186.072 s. The process peaked at 1.5 GiB anon and 3.7 GiB VRAM. The audited 199 s shared lease was 57% GPU-busy, below the 80% target. Its useful kernel time is approximately 113 s from the lease audit, close to the 112 s profile projection. The extra elapsed time occurred while the replay stream and the other training job shared the card. No extra fit or outer selection was used.

The host logger sampled 200 s in the shared run and measured 454 W mean board power, 97.8% device activity and 55.0% job-attributed SM occupancy. This independently locates the utilization shortfall in co-tenancy. The process peak was 3.7 GiB device memory.
