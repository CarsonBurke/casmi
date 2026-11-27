---
date: 2026-11-26
line: forward-v3
arm: guarded-full-model
status: completed
result: "Full guarded Forward-v3 passes NP500 perm .08679 and rho .15410, gains +.00592 with no-RAG v7, but misses W1 clean pairs .62048 vs .70220 and loses -.00316 to full_2q fusion. H1 heavy MRR .04530 vs .03581; fixed pairs miss. Do not promote."
topics: forward-model, architecture, eval-protocol, shortcut-leakage, training-recipe, speed
code: scripts/forward_v3/train.py
scratch: data/tmp/forward_v3_20261126
---

## 2026-11-26 · Guarded full-capacity forward fit

The dominant Fwd-v2 mechanism supported by the W1 ablations is the allocation of normalized ion mass to measured peaks. The archived readout also gained from comparing predicted density at each observed peak across candidates and weighting it by measured intensity. On 1,548 exposure-cleared fixed pairs, native Fwd-v2 likelihood wins .70220 and PathIon-v3 wins .60562. The 95 identical-occupancy rescues are a different subset, with native Fwd-v2 .695 and Omni .395. Conditional abundance on common ions reverses on the small H1 equal-occupancy slice. This leaves the H1 transfer of a shape-only rewrite uncertain.

Train fresh weights in the full 256-wide, six-layer, eight-head Fwd-v2 graph and 128-wide FiLM pair trunk. Use the signed 1,601,698-scan positive epoch and full legal monoisotopic ion table with the original sqrt-intensity weights. Turn off the library embedding. Use the native acquisition-and-observation-only 14-feature peak gate so a candidate cannot adjust the mass discarded as noise. Drop complete CE vectors with probability .35, including examples of the all-missing H1 regime. Retain the audited physical population for this first causal comparison. Never fit on H1, NP500, W1 or their negative roles. Preserve zero fit exposures to registered held truth keys, series and scan copies through the original positive audit. Audit fixed rivals as distinct endpoints and report both the original H1 denominator and the unseen-rival subset.

Start with `frag_layers=0`, `attn_res=False`, `rearrangement_terms=0` and the native no-query-pooling trunk. Legacy contextual fragment attention tied held NLL at 4.7× step cost. Changing rearrangements would change support geometry while this arm isolates capacity and mass allocation. Keep heavy and minor adduct acquisitions from the entire physical roster. Oversampling them would change the dose and merits a separately sealed arm. Candidate-blind peak gating and molecular gating differ in both structure dependence and probability law, so archive comparisons cannot isolate this difference. Compare the frozen learned scoring gate to a shared constant noise share when the same held emission supports it. Treat the emitted foreground as the prospective synthetic teacher. The observed-peak gate is defined only after measurement and contributes no sampling law for unseen peaks.

Use three complete shuffled passes (2,436 updates) with the same measured positives once per epoch, a fixed cosine learning-rate schedule and a terminal EMA. Use fresh initialization, no teacher or ranking gradient, fused AdamW at peak 0.0004, .01 decay and EMA .994. Check finite likelihood and gradients, exact draw counts and zero matching overflow before publishing an endpoint. Profile real representative warm steps on both physical shapes before the full run. Fit only within the verified 16 GiB device limit, with a target of at least 75% GPU busy in the warm window. Do not use profiling steps as accuracy evidence.

**Gates.** Require W1 pair win above PathIon-v3 with positive family-paired lower interval and compare against matched Fwd-v2 .70220, with .72 as the target. Report H1 K128 and heavy 49, plus native fixed pairs heavy/Na/Cl and the exposure-clean subset. Require NP500 independent true/permuted K64 MRR@25 ≤.100 on the permuted read and right-vs-perm median Spearman ≤.30. Use the sealed 500-query K128 for standalone and fixed within-slate v7 fusion. Report W1 disjoint n=1,713 against full_2q and fixed v7 combinations, with no held-data coefficient search. C3 K16 NP500 and clean-z is additional evidence subject to independent truth/series/copy admission.

**Compute forecast.** The sealed positive tape supplies 812 batches per pass, two shapes, 1.014B fragment/scan rows and 459.1M match edges per pass. The native peak features require one aligned scan pass, no new graph or match construction, and 6.24 GB of float32 payload for 111.45M fit peaks. The dominant floor is one read of these acquisitions and one full 14-feature write. Estimate .04–.35 CPU-h for positive peak features, floor .025, with six CPU slots and 2.75 GiB anon cap (floor .5 GiB). Audit predicts .005–.02 CPU-h, floor .004, 1.2 GiB anon with two slots and a 2.75 GiB cap. Held feature staging uses at most the distinct physical scans claimed by the signed lanes, with shared readers and files. Estimate up to .05 CPU-h and 1.2 GiB anon, tightening from measured membership.

Each fit pass replays 2.157 GB compressed of existing graphs, acquisitions and fragment geometry. Warm expected 120–360 ms per step (292–877 GPU-s for the preregistered fit), floor about 200 GPU-s for the fixed forward/backward pair, molecule and likelihood outputs. Cold compile forecast 100–350 s. Forecast 5–10 GiB host anon (floor 2.0) and 9–15 GiB device peak (floor 7). Reprice declarations and time limits with real profiling, including child compilation memory and the fit's 2,436-step count. Capture steady profiling windows after both shapes compile. Profile at most 64 updates, expected useful 8–23 GPU-s excluding compilation. Held lane time limit will follow counted paired instances and the measured scorer before submission.

[Exact signed positive plan](2026-11-26_path-ion-full_generative.md) · [W1/H1 equal support evidence](2026-11-26_frag-physics_equal-support.md) · [Frozen readout ablation](2026-11-26_frag-physics_w1-readout-ablation.md) · [Historical fragment attention](2026-10-07_legacy_fwd-v3-fragment-attention-throughput-and-the-evaluation.md)

### CPU admission and exact peak-feature build

CPU 27051 audited both ends of the fixed comparisons. All 1,548 registered W1 pairs and all 40 heavy and 9 chloride H1 pairs have two unseen endpoints. H1 sodium is 16 of 17 with both endpoints clean. The exposed rival accounts for four fit scans. The NP500 fixed-pair diagnostic has 455 of 475 clean, with zero truth exposures. The prescribed truth-clean 1,601,698-scan epoch stays intact. The endpoint audit used 2.02 CPU-s and .724 GiB anon.

CPU 27053 built the extra 14-column peak feature table from authoritative raw spectra in original retained order. It verified every packed coordinate and normalized sqrt weight over 1,601,698 physical scans and 111,446,308 peaks. Exactly one floating rounding boundary was checked again by the original NumPy implementation and matched. Native feature payload 6,240,993,376 B and offsets 17,478,344 B. Core CPU-s 41.37, peak anon .652 GiB. The model uses the existing sparse fused monoisotopic matcher and per-peak likelihood adjoints on the unchanged full trunk. This avoids materializing dense peak-by-window geometry. A CPU comparison checks those operands against the native reference. The initial 64-step actual-tape profile declares 11 GiB host, 15.5 GiB device, four slots and 525 s maximum. The limit covers the initial 100–350 s compilation estimate, eager/capture setup, replay and variance. No full fit is queued before the profile checks.

CPU 27056 sealed four held peak-feature packs for W1, H1, native NP500 and independently permuted NP500. They contain 50,146,496 feature bytes and 17,741,752 offset bytes, with .66 GiB peak anon. Native NP500 K64 and K128 share the same acquisition feature pack. CPU 27057 passed ten focused tests, including exact native/fused CPU equality for the candidate-blind peak gate and one-cover schedule checks. The real warm profile is job 27061. A first queue request was replaced before admission after correcting its scheduler VRAM unit.

### Warm profile and full-run admission

GPU 27061 executed 64 actual positive batches, 122,494 physical scans and both captured shapes. Across captured updates, CUDA event p50/p90 were 39.55/43.16 ms. The last 32-update window used 2.006 s wall and its event p50 was 39.86 ms, ending at .70267 explained responsibility. The run peaked at 6.79 GiB Torch reserved and 3.12 GiB anonymous host memory. The last window's event-to-wall ratio was .646. That interval includes transfer waits and the host has no per-job SM samples for 27061, so the 75% warm GPU-busy target remains unverified. The run took 169.16 s including cold compilation. Its outputs are performance evidence only.

Before a checkpoint can be released, the fit now verifies the sidecar's audit and epoch digests and its scan count. It also checks every per-parameter AdamW counter and the EMA counter against the cumulative update count after each physical pass. Held scoring requires those counters in the terminal receipt. For 2,436 full updates, the measured event floor is about 96 GPU-s and the observed warm wall pace projects about 153 s before contention. Declare 5.5 GiB host, 8.75 GiB device, four slots and a 480 s cap, allowing for cache misses and shared I/O. The held run reads five sealed lanes totaling 1,750,180 physical instances and 10,275 tiles across 15 shapes. Estimated floor 175 s native scoring plus 90–660 s of separate inference compilation and capture; declare 6 GiB host, 8 GiB device, four slots and 1,050 s. The post-score CPU read has a floor of one join over 464,268 candidate rows, with forecast 6–40 CPU-s and 1.9 GiB anonymous, under a 3 GiB cap and two slots.

Job chain 27106 → 27107 → 27108 → 27109 requires success at each handoff. It runs the tightened CPU preflight, writes the full fit under `runs/forward/v3-guarded-full/`, scores the five held lanes under `held-scores/`, and reduces them under `held-report/` in the experiment scratch root. The primary chain has no C3 bonus lanes.

The first preflight attempt found a CPU test that let the stock PyTorch optimizer query CUDA state. The assertion under test reads counters and uses a CPU-only counter fixture after correction. No GPU jobs started in that chain. Retried 27106 with the fixture fix and re-bound the same full fit, held scoring and report as 27112 → 27113 → 27114.

### Completed full fit

27112 finished in 303.50 s with three exact passes of 1,601,698 scans, totaling 4,805,094 draws and 2,436 updates. All 155 AdamW counters and the EMA counter reached 2,436. No nonfinite update, matching overflow, or coverage discrepancy was reported. Warm update event p50/p90 were 87.18/96.08 ms in this shared run. Torch allocated/reserved peaks were 6.29/6.82 GiB and application peak anonymous memory was 2.46 GiB. The final 12-update window had .80021 training NLL and .71077 explained responsibility. The host sampler had no per-job SM samples, so the warm GPU-busy target remains unverified.

Endpoint `runs/forward/v3-guarded-full/ema_fixed.pt`, SHA256 `08adddc735df64622b2cdd21340b6b106daf86088b14505ee53f39b688c19789`. Held reads use only this endpoint.

### Held reader correction

27113 attempt 1 decoded and scored 5,737 W1 tiles, with zero hit and edge overflows, then rejected the mismatch on 5,718 tiles between native monoisotopic edges and the archive's isotope-aware packing counts. The latter size the signed input tiles and use a different ion table. The retry keeps the physical roster, checkpoint, shape limits and native matching law. It seals the two edge totals separately and requires positive native coverage, zero native overflows and complete finite physical scan outputs. No initial held lane had been published.

The corrected attempt reuses job 27113 and has report job 27135 chained on success. The original report 27114 was skipped. There was no refit.

### Held result and disposition

27113 attempt 2 sealed 464,268 candidates and 1,750,180 physical instances across all five lanes, with zero matching overflows. The measured scoring scope took approximately 377 s, peaked at 3.32 GiB Torch reserve and 3.88 GiB anonymous host memory. CPU 27135 produced the paired and fusion report in 7.34 CPU-s at 1.27 GiB anonymous memory.

| Read | Forward-v3 | Comparison |
| --- | ---: | --- |
| W1 both-endpoint-clean pair wins, n=1,548 | .62048 | PathIon-v3 .60562, Fwd-v2 .70220 |
| H1 K128 standalone MRR@25, n=154 | .15428 | Fwd-v2 LL .16695 |
| H1 heavy K128 standalone MRR@25, n=49 | .04530 | Fwd-v2 LL .03581, archived readout .05067 |
| H1 clean fixed pairs, heavy / Na / Cl | 11/40 · 7/16 · 3/9 | Fwd-v2 23/40 · 10/16 · 4/9 |
| NP500 independent K64 true / permuted MRR@25 | .56177 / .08679 | Permuted limit .100 |
| NP500 common-row right-vs-perm median Spearman | .15410 | Limit .30, 416 usable queries |
| NP500 K128 standalone MRR@25 | .55990 | PathIon-v3 .54484, Kin2 .60023 |
| NP500 K128 no-RAG v7 plus Forward-v3 | .62967 | v7 .62375, +.00592 [−.00084, +.01264] |
| NP500 K128 archived RAG v7 plus Forward-v3 | .64602 | v7 RAG .63407, +.01195 [+.00428, +.02048] |
| W1 disjoint n=1,713, full_2q plus Forward-v3 | .58204 | full_2q .58520, −.00316 [−.00646, −.00015] |
| W1 disjoint no-RAG v7 plus Forward-v3 | .33038 | v7 .32839, +.00199 [−.00073, +.00462] |

The clean W1 pair gain over PathIon-v3 is +.01486 [−.00935, +.03936] and the gap to Fwd-v2 is −.08172 [−.10890, −.05434]. On the full signed 17-pair sodium slice, Forward-v3 wins 7, Fwd-v2 wins 10. The exposure-audited subgroup has the same winner counts across 16 pairs. The NP500 native and frozen-tail permutation MRRs agree. The Spearman computation uses 9,629 common finite drawing scores across 459 queries before excluding undefined correlations.

The candidate-independent gate passes both registered NP500 shortcut controls. The new positive-only fit still misses the clean W1 discrimination and full_2q fusion gates, as well as all three clean H1 fixed-pair comparisons with Fwd-v2. The H1-heavy issued MRR gain uses a different comparison from its fixed pairs. Keep the preregistered recipe below promotion. The capacity, positive dose, noise law and CE dropout differ collectively from the historical incumbent, so this does not isolate an individual cause. C3 reranking and generated-spectrum teacher quality remain unmeasured.

[Held scores](../../data/tmp/forward_v3_20261126/held-scores/scores.json) · [Held report](../../data/tmp/forward_v3_20261126/held-report/report.json) · [Fit receipt](../../runs/forward/v3-guarded-full/result.json)
