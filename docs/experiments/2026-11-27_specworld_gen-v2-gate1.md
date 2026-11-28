---
date: 2026-11-27
line: specworld
arm: gen-v2-gate1
status: completed
result: Passed the signed oracle gate with 2,764/2,773 (99.675%) exact metric keys and connected formula-valid graphs at full locked coverage, and 3,729/3,740 on all held. Seven of nine locked timeouts were on 41+ heavy atoms. Mean neural plus chemistry latency 2.793 ms/query on RTX 5090.
topics: generation, architecture, training-recipe, writer, eval-protocol
scratch: data/tmp/specworld_gen_v2_20261127
---

## 2026-11-27: gen-v2 oracle-latent reconstruction gate

### Prediction and protocol

The [gen-v1 development diagnostic](2026-11-27_specworld_gen-v1.md) rendered 768/768 packed targets exactly. The posterior mean disconnected 672/768 graphs and the prior disconnected 1,519/1,536, with a bond-recall drop from .726 to .427. It identifies marginal bond readout as a connectivity failure even when the encoder observes the target. Test the molecular representation with the target-conditioned encoder before fitting any spectrum-conditioned latent model.

Train a graph autoencoder on the same 236,660 signed V4 fit owners using the existing packed graph arrays, with no spectral inputs at this gate. Encode charges, hydrogens, and bonds in the stable within-element packed atom order. Use four bond-aware encoder blocks and six all-pair decoder blocks at width 128. Compress to 32 continuous features per heavy-atom slot, with .04 isotropic latent noise in training. Decode all charge, hydrogen and bond logits in one neural pass. If the raw graph passes connected, exact-formula chemistry certification, accept the feasible read. Otherwise use a deterministic budgeted projection that jointly chooses edges, integer orders and supported atom valence states. A rooted graph flow enforces connectivity. Global budgets enforce formula hydrogen and predicted net charge. Atom pairs extend across the entire formula graph. All unsupported, infeasible and timed-out cases remain misses.

The gradient fit excludes the full 3,740 signed held owner set. Reserve about one quarter of its metric keys for recurring deterministic checkpoint selection and lock the rest until the oracle read. Report the locked population and the full held roster separately. Compare packed target rendering, raw decoder and projected decoder on the same graphs. Report absolute exact metric-key reconstruction, connected exact-formula validity, timeout/support coverage, paired rescues and harms, and latency across spectrum-independent encoding, one-pass decoding and CPU chemistry projection. Stratify by heavy atoms and Euler cycle rank, with aromatic and charged slices where supported. Prediction is that local atom latents and formula feasibility bring exact identity well above v1's 11/768 posterior exact hits. The flow gate requires at least 98% exact and 99.5% valid on the locked roster. Those gates are engineering pass conditions, with counts and intervals on the measured populations. W1, NP500, z_np and H2 stay sealed for this read.

After Gate 1 clears, freeze the selected decoder and fit a formula-conditioned latent rectified flow with the shared SpecAnalogTrunk. Evaluate oracle, formula-only, spectrum, and spectrum plus disjoint signed analog conditions on development before opening the blind panels. The serving target is one distilled vector-field step and one decoder evaluation. Measure full per-query latency at the actual draw budget and account for CPU projection.

### Budget before CUDA profiling

Profile 16 warm and 24 measured signed gradient batches at B128, grouping atom counts into multiples of eight. At 30 heavy atoms the encoder and decoder linear layers alone require about 45.3 GFLOP in forward and backward matmuls (6 times 12 times width squared times ten blocks times B times A). The driver's full matmul estimate is about 48.1 GFLOP before padding, optimizer and input overhead. At the proposed initial 24,000-update cap that is about 1.15 PFLOP unpadded. Use at least 6,000 updates, looking every 600 on the selection keys. Choose the EMA with the highest strictly reconstructed packed graph count, using held loss to break ties. Stop after four looks without an increased exact count or a .2% relative loss improvement at the same count, up to the cap. The 2,122,431 parameters require 42,448,620 bytes for weights, gradients, AdamW state and EMA, plus batched activations. Prior graph-roster preflight peaked at 0.95 GiB anon before CUDA model and compile workers. Profile admission is 4 GiB host, 3 GiB VRAM and four CPUs. Size the fit admission and wall limit after the warm profile. All GPU work is priority 2 with expandable segments and uses the existing shared Inductor cache.

CPU preflight 28188 verified 236,660 fit owners, 967 selection keys and 2,773 locked keys, with distinct owners for all 3,740 held keys. The first 12 B128 batches required 35.69–60.16 GFLOP of unpadded and 39.81–67.94 GFLOP of padded matrix work. The graph-only fit reads labels but leaves all spectra outside its objective. An audit for the subsequent spectral phase found 190 scans on 74 fit owners sharing a copy root with a held owner. Before fitting flow, remove these scans from both measured query input and the signed analog bank, and exclude held owners, keys and copy roots. The 28183 substructure checkpoint supervised the held owners, so a future augmentation needs a refit on compatible roles.

### Warm profile and admission (28189)

The 24 timed B128 updates on the RTX 5090 had warm medians of 6.58 ms CUDA, 8.35 ms wall and 0.024 ms loader wait. Maximum warm wall was 13.25 ms. Median matrix work was 36.10 GFLOP unpadded and 39.81 GFLOP padded, with 1.144 aggregate padding ratio. Peak host anon was 2.351 GiB. CUDA allocated/reserved peaked at .375/.412 GiB. The cold profile including warm and timed steps used 127.28 CPU-s and 71.95 wall seconds. At the initial 24,000 cap, the medians project 158 device seconds and 200 update wall seconds. Bound the fit at eight minutes from maximum warm updates (318 seconds), 72 seconds of observed setup and compile, and 90 seconds for selection checks and runtime variance. Admit at 4 GiB host and 2 GiB VRAM.

The final oracle read requires one encoding and one decoding per held owner, about .36 TFLOP in total from the representative fit matrix cost after removing the backward passes. Emit compact real-slot logits once for the CPU reader. At 26 heavy atoms, 5A(A+2) float32 values require 14.56 KiB per owner before format overhead. A CPU read certifies up to 3,740 packed targets and 3,740 raw predictions, with a 10 ms fallback solver allowance per prediction. Timing adds matched-batch CUDA transfer-inclusive neural duration and serial CPU chemistry duration. Ledger disk I/O is measured outside that serving latency.

### Gate 1 result (28200, 28201, 28218)

The 16,200-update fit plateau selected step 13,800, with 965/967 strict graph reconstructions and held loss .00004245 on the selection keys. The fit used 2,065,689 owner visits, 374 CPU-s, 179 wall seconds, and 2.41 GiB host anon. Warm medians were 7.55 ms CUDA and 13.87 ms wall. The checkpoint digest starts `74772a1b08e2`.

| Locked strata | Exact and connected formula-valid | Eligible | Timeouts |
|---|---:|---:|---:|
| All | 2,764/2,773 | 2,773 | 9 |
| 1–15 heavy atoms | 77/77 | 77 | 0 |
| 16–25 heavy atoms | 1,962/1,962 | 1,962 | 0 |
| 26–40 heavy atoms | 657/659 | 659 | 2 |
| 41+ heavy atoms | 68/75 | 75 | 7 |

Both registered locked thresholds passed. Exact and valid counts were equal in every reported stratum. All 3,740 packed targets rendered exactly, and 3,729/3,740 predictions rendered exact and valid. All successful predictions used the direct path. The fallback timed out on all 11 remaining predictions, with zero rescues or wrong valid identities. Locked aromatic charged and nonaromatic charged strata were 17/17 and 9/9. The receipt contains the full heavy-atom by Euler-rank cross table.

The warm transfer-inclusive neural path (oracle encoder plus one decoder) averaged 0.106 ms/query. The combined neural and CPU chemistry path averaged 2.793 ms/query across all held, with locked p50/p95/p99 of 1.30/6.70/25.52 ms. The CPU stage used 26.3 CPU-s and 1.08 GiB anon. This read gives decoder capacity at one oracle draw. The fallback contribution and latency at multiple sampled draws need separate measurement. The checkpoint is frozen for the [latent prior experiment](2026-11-27_specworld_gen-v2-flow.md).

Observed total-card mean power and peak memory while the respective jobs were visible to pmon were 228 W and 16.30 GiB for profile 28189, 270 W and 25.00 GiB for fit 28200, and 288 W and 19.07 GiB for decode 28201. These values include concurrent workloads.
