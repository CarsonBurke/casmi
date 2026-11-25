---
date: 2026-11-24
line: simdata
arm: compact-np-fit
status: completed
result: "Fresh compact cuts-only fit improved internal held likelihood from -3.374 to -1.373 at EMA step 504; selected on 2,016 internal validation scans."
topics: np-chemistry, forward-model, training-recipe, shortcut-leakage, compute-infra
---

## 2026-11-24: compact-np-fit (simdata)

The NP simulator needs a fresh fit. The signed resident forward-v2 fit includes 4,802 scans from 1,502 novel-z structure/twin owners, and the eligible F0 stream includes scans from 496 np500 owners. Reuse the resident preparation and collation code with a strictly narrower fit population. The previous NP-weighted Omni continuation improved joint ranking in W1 np C2, but worsened held-out truth NLL. The cut-only fit establishes a physical likelihood and synthesis control with a fresh, NP-balanced population. [NP-relative failure diagnosis](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md) · [Existing resident compute profile](../bench-crossfit.md)

### CPU preparation registration

**Prediction.** The compact fit retains over 12,000 NP-member owners and more than 50% NP-member fit scans. The compact inputs will be under 1.4 GB and have no outer or selection owner in fit. The established guard is intersected with the measured joint gate embargo. Cluster downsampling keeps at most the greater support of small clusters and `ceil(4 sqrt(n))` representatives per large typed core. Acyclic structures retain individual support. Draw 6,000 other e180 and 4,000 other public owners. Keep up to six distinct-acquisition-preferred fit and three selection scans per owner. All choices are fixed across emission variants.

**Compute forecast.** 0.020 CPU-h at two threads, zero GPU-s. The minimum is roughly 0.007 CPU-h for one projection/gather of the existing graph and spectral columns and content-hash verification of the compact result. Expect 0.9 GiB peak anon; minimum about 0.35 GiB for the acquisition metadata, graph slices and writer buffers. Cap at 3 GiB. No graph or spectrum chemistry is recomputed in preparation.

### 2026-11-24 · compact population result and native admission preparation

Job `24791` packed 103,359 fit scans from 23,785 owners and 2,016 disjoint validation scans. NP coverage is 59,958 fit scans (58.0%) from 13,785 owners. The resident inputs total 1.033 GB. The accepted NP cluster count formula is `min(n, ceil(4 sqrt(n)))`, with all acyclic owners eligible. CPU was 7.97 s, anon peak 0.76 GiB, inclusive peak 2.85 GiB. [Compact receipt](../../data/tmp/simdata_20261124/compact-fit-v1/manifest.json)

**Prediction before the native reference build.** The CPU census of epochs 0, 1 and 29 and the actual selection schedule will find nonempty overflow witnesses for the old four-hit assumption. The current widened resident path should accept those batches and leave reference-equivalent collation for profile. Expect about 0.04 CPU-h and 1.4 GiB peak anon, with a minimum of about 0.02 CPU-h and 0.5 GiB to read the scheduled retained peaks, count analytic formula windows and write seven native-sized reference batches. Use two CPU threads and a 3 GiB cap, zero GPU.

### 2026-11-24 · resident profile and fresh cut-only fit registration

`24792` found a maximum 671,864 raw window entries in a batch, and a width of six on the widest qualifying training case (92 windows above the previous capacity of four). The GPU path binds 851,968 raw entries per batch. Plan has 37 batches per epoch and 1.90M maximum fragment/acquisition pairs per batch. The resident census took 15.1 CPU-s and 0.61 GiB anon, and the native reference was committed at 33.6 CPU-s cumulative and 0.69 GiB sampled peak anon. `mlq` measured 0.72 GiB anon and reported file-cache reclaim against the 3 GiB limit. [Reference receipt](../../data/tmp/simdata_20261124/resident-reference/manifest.json)

**Profile prediction.** Production shape and representative plus worst-window batches will have byte-equivalent host/resident fields and zero overflows. Steady-state step median should be 55–85 ms, with at least 80% GPU activity in the steady-state window. The legacy full resident profile uses 2.53 GiB peak host anon and 21.78 GiB device reserved, with 8.61 GB resident input. This compact fit removes 7.58 GB of resident input, and its non-pair dimensions are smaller. Forecast peak 2.6 GiB host anon and 14.7 GiB VRAM with context, declare 4 GiB host and 18 GiB VRAM. Useful minimum is about 1.4 GPU-s for the 20 full-size updates with collation, plus seven host/resident batch checks. This admission run also compiles the production graph. Account its initialization separately from the timed window.

**Cut-only fit prediction.** Hold the NP compact mixture and established resident graph fixed as the cuts-only comparison for later censoring/emission changes. Fresh seed, 30 epochs with the archived recipe and 1,110 planned steps. Internal validation likelihood should improve by at least .5 nats per spectrum relative to the first selection, with no claim of external gate lift at this point. The useful minimum is about 78 GPU-s for training at the archived 70.7 ms/update, plus 120 validation forward batches against a 2,016-spectrum subset and checkpoint/compile costs. Forecast 100 useful GPU-s and 0.04 CPU-h (minimum at least 0.014 CPU-h for one scheduling pass per epoch, descriptor dispatch, checkpoint and validation bookkeeping). Estimate 2.8 GiB host anon and 14.8 GiB VRAM, minimum about 0.75 GiB host for schedules and checkpoint buffers and 11 GiB device for the resident arrays, optimizer, shape and activations. Use 4 GiB host, 18 GiB VRAM and two CPUs under a 12-minute cap.

### 2026-11-24 · guard v2 rebuild registration

Cancelled both queued jobs `24795` and `24796` before start after the independent acquisition-copy review. Rebuild compact rows, raw-window census and reference buffers with v2. Expect fewer than 1% changes in counts and the same resident shape class. Predicted cost and minimum are unchanged for the compact and reference stages. Cap at 4 GiB for the initial mirror closure, sharing a two-CPU job with the v2 compact and reference rebuild; no GPU is required.

`24799` sealed a 1.033 GB compact pack with 103,652 fit and 2,016 selection scans. Fit covers 23,784 owners, including 13,784 NP members and 59,993 NP scans. The v2 schedule still has 37 batches per epoch and the reference peak window is 661,717 entries, retaining the 851,968 capacity. The combined CPU cost was 42.5 s and the largest sampled anon peak was 1.04 GiB (the mirror stage), with 3.80 GiB inclusive peak. Requeue the profile and control with the original predictions and declared limits on this sealed v2 input. [Compact pack](../../data/tmp/simdata_20261124/compact-fit-v2/manifest.json) · [Reference receipt](../../data/tmp/simdata_20261124/resident-reference-v2/manifest.json)

Snapshot `05232105b414` binds the staged CUDA admission `24801` and dependent fresh cuts-only fit `24802`.

### 2026-11-24 · cuts-only result

`24801` passed all native buffer parity checks, with no overflow. Full step median 129.2 ms, including 6.68 ms of GPU collation. The 101 s lease sampled 14% GPU busy (cold compile), 2.8 GiB peak host anon and 14.7 GiB VRAM. The production run `24802` wrote `runs/forward/simdata-cut-only-v2/best.pt`; best EMA at step 504 was −1.37319 LL and .6890 explained intensity fraction over the 2,016 internal scans. First read at step 18 was −3.37419 raw. Autocull fired at step 648 after eight non-improving reads. The fit used 93 s wall, 89 CPU-s, 2.4 GiB peak anon and 12.4 GiB VRAM. Whole-lease GPU busy was 39%, below the >=80% target. The internal validation gain prediction holds. The untouched panel scores are separate. [Training metrics](../../runs/forward/simdata-cut-only-v2/evaluations.json)
