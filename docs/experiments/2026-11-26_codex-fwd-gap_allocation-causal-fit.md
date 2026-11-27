---
date: 2026-11-26
line: codex-fwd-gap
arm: allocation-causal-fit
status: completed
result: Drawing and owner-weighting main effects are −0.03/+0.23 pp on W1 and −1.40/−0.70 pp on W1 NP. All four pass NP500 shortcut gates and miss H1 overall/heavy/Cl floors. Flat tight allocation does not improve.
topics: forward-model, spectrum-density, training-recipe, shortcut-leakage, eval-protocol
code: scripts/fwd_gap/fit.py
scratch: data/tmp/codex_fwd_gap_20261126
---

## 2026-11-26 · Isolate drawing convention and owner weighting in fragment allocation

The exact W1 audit leaves 5.88 pp under a common noise gate. On W1 NP, identical tight peak geometry and a flat kernel leave 5.67 pp [−4.08, 15.49]. Legacy's denser Morgan fit coverage does not track the paired win gap. The remaining frozen-emission difference motivates a matched intervention on physical drawing convention and how the fit weights scans. These archived observations leave training-time mass effects, acquisition-conditioned fit frequencies and historical fit recipe confounded. [Differential autopsy](2026-11-26_codex-fwd-gap_differential-autopsy.md) · [Kernel and fit coverage](2026-11-26_codex-fwd-gap_np-kernel-density.md)

Compare a 2 × 2 factorial. Stage the same signed positive corpus owners and acquisitions under current kgroups training drawings and historical original corpus drawings, using existing graph stores. Audit both physical representations against the independent truth, series and copy guard. Build both arms with the same physical scan positions, update boundaries, bucket schedule and augmentation. The objective axis is native equal per-scan NLL versus equal total weight per owner, assigning each scan `N_scans / (N_owners × scans_of_its_owner)` and using the same mean-batch loss denominator. Every scan participates exactly once per pass in every arm. The objective axis approximates legacy per-owner exposure balance and does not recreate its old optimizer, likelihood gate or checkpoint selection. A missing or inadmissible alternate drawing requires a symmetric physical tape exclusion with counts and reason; check existing cache coverage before deciding. Validate exact drawing/scan identity and use the original held drawings in all four cases.

Start all arms from the signed native peak Forward-v3.1 EMA at step 7308. Freeze `offset_ppm`, `log_sigma_ppm`, `log_sigma_abs`, `peak_noise.*`, and the `cond.*` acquisition encoder it consumes. This fixes the observation law across molecules and arms. Preserve model, isotope law, update order, AdamW reset, EMA reset, clipping, CE dropout rate and augmentation mask identity. Draw the mask deterministically by physical acquisition and pass so tensor shape cannot affect it. Use three complete passes, nominally 2,436 optimizer/EMA updates, and fixed peak LR .0001 with the same warm-up and cosine schedule. Persist exact frozen tensor digest, and require the same initializer and schedule digest in each arm. The contrasts estimate adaptation after the same native-peak initializer with a frozen acquisition encoder. They do not measure the same intervention from random initialization.

Prediction. Legacy's scan cap implies that owner weighting may help W1 NP relative fragment allocation. Original spelling alone may have a smaller effect if much of the difference is chemically equivalent; the cached descriptor mismatch census makes a nonzero effect plausible. Neither contrast has a justified numerical effect estimate from the earlier cross-sectional analyses. The interaction indicates whether owner weighting acts differently under the two drawing conventions. Compare each to the matched adapted control and archived native parent. Report paired W1 1,548 and exact W1 NP 143 win changes and family confidence intervals. Evaluate on pinned W1, NP500 K128 and table/table_perm, and H1 K128 with both heavy and adduct strata. No fitted fusion coefficients. Require NP500 permutation MRR@25 ≤.100 with and without the frozen tail and median right/perm Spearman ≤.25. Require H1 overall/heavy/Na/Cl at least the exact archival native parent values .2029497683/.09971347484/.1220538721/.0600000000. Report W1 progress towards .68–.70220 and W1 NP .66434, plus NP500 standalone and archived-v7 transfer. A new architecture is out of this experiment's scope.

Fit floor from prior warm graph steps is 97 useful GPU-s per full three-pass arm. Expected 160–330 GPU-s wall per arm based on the measured native three-pass fit and smaller trainable set. Forecast 2.5–3.6 GiB host anonymous and 6.0–7.5 GiB Torch reserve. Start with a matched real-path timing read and declare fit and score caps from the data before launching all four. Held native five-lane scoring covers 1,750,180 physical instances and 254,921,876 matches per arm. Prior measured 183 s wall and 3.23 GiB Torch reserve. Floor about 106 GPU-s, forecast 170–225 warm wall, 3.1 GiB host anonymous and 4.5 GiB cap each for host and GPU. Drawing staging compute forecast follows after store and layout admission; use only admitted CPU jobs for any full tape work.

The paired mechanism read uses the existing exact 143 W1 NP pairs on fixed held drawings. Replay each arm's pre-kernel allocations under the flat tight law from the earlier experiment, with exactly the same 12,391 residual-equivalent shared bins and 141 informative pairs. A native win gain without a flat shared-density gain would qualify the rank improvement while leaving the measured allocation deficit unresolved. One traversal over 702 candidate acquisitions per arm is the analytic minimum. The prior single-arm run measured 30 CPU-s including staging and evidence reads. Forecast 75–145 CPU-s and 1.15–1.65 GiB anonymous for four arms sharing one compact stage and legacy tape, using three CPU slots and 4.5 GiB total cgroup memory.

### Drawing staging admission

Both stores cover all 240,400 guarded owners. The original `data/molstore/corpus` already has each historical graph, fragment mask, and formula representation. The offset census finds identical atom, bond, fragment and status counts per owner, with distinct formula counts on 9,226 changed drawings. Use the original 812 scan update boundaries and bucket sequence. Increase common formula row capacities where the original drawing requires more rows. Derive a conservative common native match bound from exact changes to `(mass, H, O)` formula multisets and a measured upper bound on observed peak window occupancy, with the parent native edge and hit capacities as the starting point. Geometry and staging share resident source mmaps and cached array records. No rebuild from molecular strings. The staged I/O floor is the changed graph rows and two compressed output streams, forecast about 7.5 GB source reads and 4.3 GB payload, at least 30 CPU-s including decompression and compression. Budget 150–400 CPU-s, four admitted CPU slots, 1.1–2.8 GiB anonymous and up to 6 GiB total including file cache.

The first staging attempt 27368 was cancelled after the worst-case peak-window bound yielded padded edge capacities of 2.64M/1.43M. Counting the actual legal windows for changed formulas tightens that bound before packing. Same-scan feature and peak arrays will be compared directly in the resident source and alternate batch views. The warm performance read covers 64 scheduled original-drawing owner-weighted updates on the actual shapes, with a 2.6 GPU-s minimum from the warm parent and a cold-compilation precedent of 169 s wall. Forecast 2.6–5 directly timed warm GPU-s and 90–300 s including shared cold work, 3.1–4.5 GiB host anonymous and 6–9 GiB peak reserve. Declare 5.5 GiB host, 9 GiB GPU, four slots and a 420 s cap until measured.

CPU 27372 tightens the common edge bounds to 725,568 and 766,016, +3.27% and +1.41% versus the signed parent. At most 22,968 and 10,653 additional edges can arise in the two shapes, respectively. Hit caps stay at 17. The builder compares packed scan-owner ordinals, observed peaks and spectra metadata byte-for-byte on every tile. GPU 27374 profiles the original-drawing owner arm after the staging job under snapshot `432510a9ce5f`. The profile is performance evidence. Focused CPU checks verify all 38 gate/condition/kernel tensors and 117 trainable tensors, exact owner mass sum after float32 rounding, and the frozen native held panel and permutation identities.

Staging 27372 sealed both lanes with all four physical overlaps zero, at 79.85 CPU-s inside the measured scope, .93 GB peak anonymous and 4.2 GiB compressed. The same spectra tensors remain byte-identical across all paired batches. CPU 27377 verifies all four fit preparations against the published stage. It confirms one shared physical schedule and acquisition, owner, bucket, CE-mask, guard, initializer, frozen tensor and trainable parameter manifest, the same weighting hash across drawings for each objective, and two distinct drawing tape hashes. The owner-weighted scan multipliers range .006002–6.662637 and sum to 1,601,697.98836 after float32 rounding. [Drawing admission](../../data/tmp/codex_fwd_gap_20261126/drawing-fit/admission.json)

While GPU admission drains, register four full fit jobs conditional on the successful original-drawing warm profile. Use the conservative parent-derived 5.5 GiB host, 9 GiB device, four slots and 480 s fit cap for this exact same code and shared layout. Check the profile before the first full-fit result and refine pending resource declarations from the measured shape. Five-lane native scoring depends on each arm's sealed fit, with 4.5 GiB host and device caps, three slots and 540 s including warm capture and cold misses. CPU metrics use 2.75 GiB and two slots per report, 120 s caps. The factorial held report waits for all four reports, and the common tight allocation read waits for all four fit receipts. Use one immutable snapshot and ordinary priority two throughout.

| Arm | Fit | Held native scores | CPU metrics |
|---|---:|---:|---:|
| Native drawing, scan weighted | 27381 | 27382 | 27383 |
| Native drawing, owner weighted | 27384 | 27385 | 27386 |
| Original drawing, scan weighted | 27387 | 27388 | 27389 |
| Original drawing, owner weighted | 27390 | 27391 | 27392 |

All four depend on profile 27374. CPU 27393 is the factorial held reducer, and CPU 27394 is the paired tight flat-kernel mechanism read. The two earlier frozen autopsy records are banked in commit `15d1b982`.

### Reboot recovery

The host rebooted at 22:37. Profile 27374 exited before CUDA because the first signed epoch index's filesystem device field moved from 33 to 55. The inode, byte count, modification time, change time and archived SHA remained identical. Build a path-specific, boot-bound identity rebind from the existing signed manifests. Require exact equality of each stamp suffix and content equality wherever the old manifest supplies a digest, including the three compressed fit epochs and native peak-feature sidecars. Retain the original manifests and checkpoint lineage. A failed comparison aborts admission. The recovery floor is one sequential read of about 12.7 GB of digest-bearing arrays. Forecast 15–45 CPU-s, cap 3.5 GiB total with two slots and 150 s limit. No GPU in recovery.

CPU 27404 identified that the archived compact replay predates the optional pair-admission digest field. Its signed checkpoint and W1 stage manifest agree directly with the compact stage receipt. CPU 27407 verifies 171 physical paths and 12,911,107,797 bytes from 18 archived SHA records. All changes are confined to device 33 → 55. The remaining archived paths have unchanged inode, size, mtime and ctime. Recorded CPU 7.78 s, peak .71 GB anonymous. The opt-in rebind is valid for the registered boot and exact absolute paths, and rechecks the full live stamp at each use. The update schedule remains `9bdaa0b42d3af4e1a9b8cf73e623f2793894bbd66957de63abb3357a4a6292c0`. Five receipt tests pass, including rejection after a same-size rewrite. [Recovery proof](../../data/tmp/codex_fwd_gap_20261126/device-rebind.json)

Profile 27408 and the full queue use snapshot `558308313df7` and the explicit rebind path. The predecessor chain skipped when 27374 failed. The replacement chain uses the same four arms and scientific settings.

| Arm | Fit | Held native scores | CPU metrics |
|---|---:|---:|---:|
| Native drawing, scan weighted | 27410 | 27411 | 27412 |
| Native drawing, owner weighted | 27413 | 27414 | 27415 |
| Original drawing, scan weighted | 27416 | 27417 | 27418 |
| Original drawing, owner weighted | 27419 | 27420 | 27421 |

The factorial metrics and tight allocation reads are 27422 and 27423.

GPU 27408 completes 64 scheduled updates and 129,139 physical draws on both captured shapes, with all 117 optimizer and EMA counters exact and all 38 observation parameters bitwise equal. Event p50/p90 67.75/74.49 ms, 61.90 s fit wall including compilation, 5.70 GiB Torch reserve, 6.4 GiB measured device peak and 2.91 GB scoped anonymous. The last 32 updates use 2.226 s wall, with .124 s loader wait and a .9991 event interval share. The event share includes concurrent GPU scheduling and differs from exclusive SM occupancy. The measured 6.4 GiB profile supports a 7.5 GiB admission reservation on still-queued 27419. The first three arms already held leases under their original 9 GiB forecasts, and progress across 32-update windows shows the 480 s caps remain adequate.

All four full arms sealed three passes of 1,601,698 physical scans and 2,436 AdamW and EMA updates each. All schedule digests and all 38 frozen parameter digests agree across fits. Independent post-reboot preflight 27429 reopened every original held slate and matching sidecar, covering the five expected native lanes plus the compact shape stage.

| Arm | Fit wall, s | CUDA p50, ms | Torch reserve, GiB | Peak anonymous, GB | Checkpoint SHA prefix |
|---|---:|---:|---:|---:|---|
| Native × scan | 270.36 | 103.99 | 5.70 | 2.55 | `5ca68715a969` |
| Native × owner | 270.29 | 104.01 | 5.70 | 2.56 | `28519c374c48` |
| Original × scan | 263.08 | 103.85 | 5.70 | 2.50 | `4473e3b5c02c` |
| Original × owner | 337.27 | 130.18 | 5.70 | 2.55 | `c7c2c0c0b9aa` |

### Tight shared allocation read

CPU 27423 validates the same 12,391 tight residual-equivalent product bins and 141 informative pairs from 125 families for all arms. At the flat kernel, parent wins 58.16% and legacy 63.83%. Native × scan is 58.16%, native × owner 56.03%, original × scan 57.45%, original × owner 55.32%. The paired main effects are −0.71 pp [−2.48, +1.06] for original drawings and −2.13 pp [−6.80, +2.26] for owner weighting. Interaction 0.00 pp [−3.57, +3.62]. This read supplies no positive tighter relative-yield effect for either intervention. It took 101.25 CPU-s and 1.42 GB peak anonymous. [Flat allocation replay](../../data/tmp/codex_fwd_gap_20261126/allocation-tight-shape/report.json)

### Held ranks and factorial contrasts

| Arm | W1 pairs | W1 NP pairs | H1 all | H1 heavy | H1 Na | H1 Cl | NP500 K128 | NP500 perm | Median rho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3.1 parent | 64.24% | 50.35% | .20295 | .09971 | .12205 | .06000 | .57800 | .09436 | .20706 |
| Native × scan | 64.63% | 55.24% | .19131 | .08859 | .18785 | .03409 | .56986 | .09371 | .20161 |
| Native × owner | 65.02% | 53.85% | .18787 | .06332 | .16878 | .04103 | .57583 | .09816 | .22731 |
| Original × scan | 64.76% | 53.15% | .19306 | .09700 | .18630 | .04103 | .57155 | .09313 | .21413 |
| Original × owner | 64.83% | 53.15% | .19026 | .06838 | .18466 | .03333 | .57650 | .09879 | .22161 |

| Paired effect | W1 clean, pp [95% family CI] | W1 NP, pp [95% family CI] | NP flat tight, pp [95% family CI] |
|---|---:|---:|---:|
| Original drawing main effect | −0.03 [−0.53, +0.50] | −1.40 [−3.47, +0.35] | −0.71 [−2.48, +1.06] |
| Owner weighting main effect | +0.23 [−0.88, +1.36] | −0.70 [−5.00, +3.50] | −2.13 [−6.80, +2.26] |
| Interaction | −0.32 [−1.33, +0.67] | +1.40 [−2.16, +5.56] | 0.00 [−3.57, +3.62] |

The native scan-weighted continuation gives the best W1 NP rate at 55.24%, +4.90 pp [+.69, +9.79] over the archived parent. That recovers seven of the 23 excess legacy wins on the 143 pairs. Its tight flat result stays at 58.16%. This is a gain under the matched control's continuation package, which includes resetting the optimizer and freezing the conditioner. It leaves the measured tight relative-allocation gap intact. Native owner weighting gives the best all-W1 rate at 65.02%, +.78 pp [−.46, +2.19] over the parent. The two interventions fail to produce a positive paired W1 NP main effect, and the W1 intervals rule out the specified 6 pp effect under this recipe.

All four pass both NP500 shortcut gates, with or without the frozen tail. All beat the H1 sodium floor and miss overall, heavy and chloride. All lose standalone NP500 versus the .57800 parent. Original × scan improves the fixed NP500 archived RAG-v7 blend to .64589 from the parent's .64205, with .63407 for unfused v7 RAG. The four W1 disjoint fixed full_2q blends span .58135–.58153 against unfused .58520. No promotion. The result applies to these continuation interventions on one clean initializer with a frozen acquisition encoder. It leaves cold starts, other weighting laws, and the graph/emission representation unresolved.

All five native panels per arm preserve 1,750,180 candidate acquisition instances, exact native match counts and zero edge/hit overflows. Reopened checkpoints, fit configs, update counters, shared schedule and frozen digests match the factorial receipt. [Held factorial report](../../data/tmp/codex_fwd_gap_20261126/allocation-factorial/report.json) · [Native × scan report](../../data/tmp/codex_fwd_gap_20261126/allocation-native-scan-report/report.json) · [Native × owner report](../../data/tmp/codex_fwd_gap_20261126/allocation-native-owner-report/report.json) · [Original × scan report](../../data/tmp/codex_fwd_gap_20261126/allocation-original-scan-report/report.json) · [Original × owner report](../../data/tmp/codex_fwd_gap_20261126/allocation-original-owner-report/report.json)

Summed held panel clocks are 370.48, 387.43, 385.24 and 136.98 s in table order, with the first three held lanes sharing the GPU during the fourth fit. Each held arm peaks at 3.22 GiB Torch reserve and 3.12–3.15 GB scoped anonymous. The factorial reducer takes .26 scoped CPU-s and .66 GB anonymous. Final digest checks reopened all released held tapes and both derived outputs, and record and Ruff checks passed.
