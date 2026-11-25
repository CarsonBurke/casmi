---
date: 2026-11-24
line: omni-np
arm: v2-continuation
status: running
result: unknown
topics: omni, np-chemistry, eval-protocol, metric-key, speed
---

## 2026-11-24 · Additional updates on the exact V1 training stream

Start from the audited V1 live step-3,209 checkpoint. Keep its native optimizer, EMA and fitted gauge state. Replay the verified 3,209-stage input sequence twice for 6,418 additional updates. This holds the true/rival roster, spectra, view augmentations, exposure distribution, objective and order fixed. Use constant AdamW .0001 and NorMuon .00125 (one quarter of the original plateau), beginning after V1's completed decay. This compares additional optimization under one declared rate restart, which differs from extending the finished terminal floor. Publish both cumulative step 6,418 and 9,627 EMAs, without outer scores selecting either. No legacy weights or external learned targets. [Diagnosis](2026-11-24_omni-np_v2-diagnosis.md)

**Prediction.** Additional optimization should raise NP500 and W1 versus the original sealed EMA if budget contributes to the gap. Expect a stronger gain in W1 e180 and public/common-adduct cells than the heavy/minor H1 cell, where the unchanged draw remains thin and the observed failure is in the spectral readout. At the fixed final 9,627 checkpoint expect NP500 .589–.625, H1 .175–.231 and z_np .49–.56. A gain of at least .015 on NP500 or .02 on standalone W1 with concordant middle and final trends supports extra optimization as a contributor. Promotion has separate bars .64 NP500, .25 H1 and .55 z_np, with heavy mass and nomination checked on their fixed populations. Use the installed Kin2 and V1 score artifacts as matched controls.

**Resource prediction.** The preflight revalidates the archived plan, native shape ladder, step-offset identities and live parent SHA against the signed fit and reviewed source differences. Forecast 3–10 CPU-s, minimum 2 CPU-s, ~1.0 GiB anon (minimum .6), 3 GiB cap and two slots, 0 GPU-s. The two replay passes use the same 8.54 GB mmap store with no new shard writes or molecule gathers. Project 450 GPU-s arithmetic minimum, 465–575 GPU-s under low contention and ~470–840 s full process wall when warm. The first lease measured 214 s with cold compilation, so allow 19m30 including cache misses and observed shared-card contention. Project .09–.20 CPU-h, minimum .035 for decompression and replay, with 4.8 GiB peak anon (minimum 1.8), 10.4 GiB device (minimum 9.3), 6.5 GiB host, 11.5 GiB VRAM and four CPUs at priority 2, no exclusive reservation. Compare steady and whole-lease GPU activity.

CPU preflight `25320` accepted the 3,209-step staged archive, unchanged packed identities, the live checkpoint and its exact fit binding. It took 7 s wall at .69 GiB peak anon. Reviewed archive source differences are reader slot output, an IsoFormer validity tensor, and forward-inference batch sizing. The immutable GPU replay is job `25321` with snapshot `91c3c5a54d75`.
