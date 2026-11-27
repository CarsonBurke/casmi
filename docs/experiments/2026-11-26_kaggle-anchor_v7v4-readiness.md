---
date: 2026-11-26
line: kaggle-anchor
arm: v7v4-readiness
status: completed
result: "Exact v7 native FP16 5090 replay passed 32 W1 and 32 H1 bags, 6.84/10.10 GiB process VRAM, zero top-key changes. Guarded W1 K128 +.02141, full-slate slot lift +.01021 [.00382,.01616], H1 unchanged. Full-slate anchor trails legacy +2q by .00805. Live combined bundle and physical T4 remain unqualified."
topics: eval-protocol, kaggle-serving, writer, speed
---

## 2026-11-26 · Local readiness and FP16 native replay

Bind the exact v7 checkpoint and its Omni V4 base to the signed W1/K128 evaluator. Bind writer v4 at 24,000 updates. Run the unmodified release builder from 6a4a9150, then stage diagnostic weight files independently. The writer staging uses its existing blind score path. It measures packaging without implying mixed-context parity. Expect the v7 live builder to reject the tuned Omni overlay and expect neither diagnostic artifact to authorize upload.

Profile the exact signed native v7 path locally on SM120 with FP16, eager axial blocks, no FlexAttention, and flash and cuDNN SDPA disabled. Keep R25, route topology, CountFP and K128. Audit 32 primary bags each for W1 and H1. Take half from the highest candidate–scan count and spread the remainder through the work distribution. Hold data and source receipts fixed. Cap the PyTorch allocator at 13.5 GiB. Record output coverage, reference score and rank differences, and actual process and allocator VRAM. Expect finite W1 coverage and possible H1 cap failure. Numerical drift versus the normal SM120 archive is an observation. This uses prebuilt evidence and does not measure live sidecar construction, the bundled kernel, or physical T4 timing.

The irreducible scoring work is one tuned backbone and axial comparison for each of the 32 whole bags, one row per readable candidate at K128, one acquisition read per candidate–scan pair, and one projection of its signed FP and donor fields. For around 4,096 candidates and up to ~80,000 candidate–scan terms per panel, target 5–65 useful GPU-s per panel (approximately 3 GPU-s for the single-pass work at the archived 5090 reader rate, before the eager kernels and the wider acquisition tail). Prepare inputs once. Expect 15–100 CPU-s per panel (minimum 6) to validate the archive and collate the profile. Minimum resident host work is estimated at .9 GiB for the models, two queued packs and indices; expect 2.5–5.2 GiB anon. Device minimum is the model and one peak/atom/row pack, estimated at 3–5 GiB before eager scratch. Reserve 6.5 GiB host and 14.5 GiB VRAM per phase with four CPUs. Limit each profile to four minutes. Stage with two CPUs, 2.5 GiB cap and zero GPU, expecting 2–15 CPU-s for checkpoint hashing, header inspection and CoW staging.

## 2026-11-26 · Measured local proxy and release blockers

CPU 26746 staged the exact diagnostic payloads in 9 s with .82 GiB peak anon. CPU 26753 verified the writer with the kernel's manifest verifier and loaded the staged source's four-slot context-v2 checkpoint. The asset builder rejected exact v7 because of its tuned Omni overlay. Live Flash, topology, CountFP row binding and writer donor generation remain separate inputs to qualify.

Jobs 26748/26749 completed with 3,976/4,096 finite rows, zero top-key changes, and 23.97/25.85 s native reader wall time. Respective process VRAM peaks were 6.84/10.10 GiB, allocator reservations 6.18/9.45 GiB and anon peaks 2.98/2.78 GiB. GPU activity was 33.2%/54.3% of the 29.4/30.5 s job window. The short representative replay includes setup outside the irreducible GPU work. Sample RR shifts were −.00004/+.00275 relative to the signed archive; score equality did not hold. The input sidecars are prebuilt. No physical T4 or integrated live result is available.

The acquisition-gated offline read preserves all 154 H1 incumbent scores and reaches .63854 W1 family-OOF against .61713, .77601 against .66252 on NP nonmembers, and .67045 against .60023 in a locked W1-fit Kin2 transfer on NP500. The emitted ranking preserves unmodified slots only once the handoff uses the exact raw score inputs. The guarded scorer returned no H1 updates on the complete archived API replay. This checks the candidate window only. See the [readiness audit](/home/marvin/Documents/repositories/casmi/data/tmp/kaggle_anchor_v7v4_20261126/readiness.md) and artifacts it cites.

The existing slot allocator on the 1.37M-row archive preserves nonnominees and falls back for tied slots. Strict full-slate W1 moves .63793→.64814 (paired +.01021 [.00382,.01616]), and NP nonmember .67983→.77327 (+.09344 [.03591,.15414]). FP16 top-25 membership changed in 10 W1 and seven H1 samples, so standalone top-one parity does not establish stage calibration parity.

On the full W1 archive the existing legacy formula-wise +2q scores .65619. The guarded slot lift loses .00805 [−.01509,−.00065] against it and .01290 [−.02032,−.00573] donor-disjoint. The fixed K128 comparison overestimates the gain against the incumbent writer policy.

Refitting with legacy +2q as active base and preserving the raw inactive fallback reaches .64566 vs .65208 guarded-legacy alone (26761). The combined 37-test regression suite passed in CPU job 26760.

## 2026-11-26 · Full-writer-shelf replacement prediction

Replay the exact +2q within-formula operator on both writer tapes across all 1,371,319 W1 rows. Add a family-OOF v7 calibration fitted on the replaced K128 base and lift only admitted slots into that full v4 ordering. Freeze the acquisition gate and retain H1 raw scores in the guarded arms. Report direct H1 v4 with partial writer coverage separately. Expect the full v4 tape to improve the old K128-only injection, with superiority over full legacy +2q unresolved. One projected source read and two full-sort fusion passes plus a K128 fit are the CPU floor (4 CPU-s and .65 GiB anon). Forecast 10–40 CPU-s and 1.2–2.4 GiB anon, two CPUs and 3 GiB reserved, zero GPU.

CPU job 26772 finished at 9 wall-s and 1.39 GiB anon. Full-shelf v4 +2q reaches .65389 vs legacy .65619 on W1 strict, and adding guarded v7 gives .64807. On the 111 truths outside K128 the full writer arms agree in mean RR (.31810 v4 vs .31797 legacy), both above raw .26254, and the overlay leaves those ranks unchanged. H1 guarded retains .52724 full and .50158 K128. [Replay](/home/marvin/Documents/repositories/casmi/data/tmp/kaggle_anchor_v7v4_20261126/full_writer_replay.json)
