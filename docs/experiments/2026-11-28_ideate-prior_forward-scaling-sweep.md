---
date: 2026-11-28
line: ideate-prior
arm: forward-scaling-sweep
status: stopped
result: "A completed 29,232 cumulative updates and scored .44484 vs stock .45740 on locked W1, −.01256 [−.02495,+.00009], H1 −.02551, NP500 −.00697, SwapGuard pass. B/C cancelled before execution. Saturation gate unresolved."
topics: forward-model, training-recipe, architecture, speed, eval-protocol
---

## 2026-11-28 · Forward-v4 fixed-corpus duration and capacity sweep

Start from stock .457396 on the locked 1,181 W1 same-formula competitive bags. Preserve the signed V4 240,400 owners, 1,601,698 acquisitions, original family, identity and copy vetoes, CE dropout, native14 peak features, positive monoisotopic likelihood, NorMuon/AdamW, and physical replay. All three arms use priority 3 under gpuscope. H2 stays sealed. Frozen independent panels are W1, H1 K128, NP500 K128 and NP500 K64 right/permutation, with formula-paired stock deltas and original SwapGuard thresholds.

| Arm | Change | W1 forecast | 80% judgment interval | P(>+.01 with paired lower 95% >0) |
| --- | --- | ---: | ---: | ---: |
| A | Stock EMA after 12 passes, add 24 passes at the terminal cosine floor | .474 | [.448,.498] | .52 |
| B | 2× molecule and fragment width and depth, 12 passes | .467 | [.439,.498] | .41 |
| C | 2× molecule and fragment width, 36 passes | .485 | [.449,.519] | .64 |

A keeps the original decay schedule at its terminal .05 LR multiplier and continues the order and CE masking from pass indices 12–35. The stock release contains EMA weights and no raw optimizer or EMA state, so A starts from the signed EMA with fresh NorMuon, AdamW and EMA counters. The result estimates this continuation, including that reset. B doubles molecule width 256→512, fragment width 128→256, molecule depth 6→12, and fragment cascade depth 2→4. B and C double attention head counts to preserve head dimension. They leave the candidate-independent noise gate width and depth fixed because its role is to measure observation noise on identical input peaks. C keeps molecule and fragment depths at 6 and 2. Both start fresh with the stock optimizer and cosine recipe, with warmup and EMA specified in passes.

For A, inherited exposure is 9,744 updates, with 19,488 more, 38,440,752 additional draws and 57,661,128 cumulative. The stock median .06472 s implies 1,261 warm seconds and ~1,350–1,690 execution seconds including cache and replay variance. Stock 10.59 GiB allocated / 11.22 GiB reserved and 2.89 GB anon justify an initial 13 GiB device and 4.5G scope host. For B, the entire 30-minute cap permits 184.7 ms/update before startup, about 168 ms with 160 s startup. For C it permits 61.58 ms/update before startup and ~56 ms with 160 s startup, faster than the stock width at 65 ms. Profile the actual wide BF16 path on both signed shapes with zero learning rate. Add clipping/optimizer/rendered costs as measured at their real update counts. Use profiles only to qualify runtime, memory and the device floor. If an arm cannot finish within 30 minutes or physically fit, record the measured bound and withhold a partial fit. Forecast 23–29 GiB device for B and 17–24 GiB C, with 3–5 GiB anon, provisional profile caps 29/25 GiB device and 6G host. Resource declarations will be repriced before fits.

A/B pass the user's W1 gate when their paired improvement exceeds +.01 and the lower two-sided 95% interval exceeds zero. Conclude saturation under this sweep only if both complete and both fail. If a qualified arm wins, notify Kaggle-v8 immediately and give exact checkpoint and held evidence. Also report the four separate 75% fits, which jointly change owners and acquisitions. [Training audit](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) · [75% preregistration](2026-11-28_ideate-prior_forward-stock-75.md)

### 2026-11-28 · Admission and matched corpus-dose read

Full-corpus continuation is job 30023. Wide/deep and wide profiles are jobs 30024 and 30025. A's held score and reducer depend on a full fit receipt (30026 → 30034). The authorized fit budget is enforced by the 1,800 s gpuscope lease. Held scores qualify the five lane manifests and reproduce all archived stock controls; the CPU stock-against-itself replay and held preflight passed in 30019/30020. [Fit launcher](../../data/tmp/forward_scaling_sweep_20261128/fit.py) · [Evaluation](../../data/tmp/forward_scaling_sweep_20261128/evaluate.py)

The independent 75%-dose complement results are .43634/.43555/.45051/.44357. Full sees +.01590 [+.00317,+.02785] over their mean .44149. The tapered conditional W1 projections are .48751 at 2× and .50880 at 4×. No 2× or 4× acquisition supply has qualified. Equal passes leave the corpus contrast partly confounded by the additional updates per pass. [Completed 75% replay](2026-11-28_ideate-prior_forward-stock-75.md)

CPU admission 30061 validated the exact stock guard, stock SHA, inherited 12 passes, zero warm-up at the terminal schedule floor, and 19,488 additional updates before CUDA setup. Meta construction yields 49,649,756 parameters for B and 28,551,772 for C. The arch scaling keeps molecule-to-fragment and observation terms intact. The previously observed stock mean CUDA event span was 68.51 ms/update across 9,736 captured updates, implying 1,335.2 captured seconds for A's 19,488 new updates before startup. Fresh 36-pass stock alone would need about 2,003 captured seconds at that rate. Wide profiles keep precision and the actual optimizer path, with zero LR and no publication.

### 2026-11-28 · Duration startup correction

A's first attempt (30023) took the original pass-12 permutation literally. It could capture one of its graphs while the other was still compiling and warming, retaining allocator backing from both paths. It logged 20.37 GiB reserved against the 13 GiB device declaration and ~135–140 ms CUDA per warm update under shared load. I stopped it before it issued any weights or score. Dependent held jobs therefore skip. Restore the stock first-epoch priming rule at the start of the continuation: execute three real signed updates per shape before capturing either shape, with exactly the same roster and draw counts. The only within-pass change is moving those six priming updates to the front of the first added pass. CE dropout still uses the continued pass index. Zero-rate profiling of the corrected path uses a measured-conservative 22 GiB VRAM reservation and retains the 30-minute fit cap. The first attempt's timing is neither an isolated runtime lower bound nor an accuracy result.

Corrected profile 30093 passed all signed coverage and geometry checks. It used 11.16 GiB Torch reserve (10.59 allocated) and 2.76 GiB sampled anon, with 72.42 ms median device time and 85.62 ms mean warm wall across a shared interval. The last all-warm window measured 67.23 ms wall per update. Budgeting 85.62 ms for all 19,488 local updates and 29 s of measured startup gives about 1,698 s. Admit corrected A at priority 3 (30099 → 30100 → 30101) with 13 GiB VRAM, 4.5 GiB scope host and the 1,800 s cap. The 24 targeted CPU checks passed with one GPU check skipped. [Corrected profile](../../data/tmp/forward_scaling_sweep_20261128/a-profile-primed/result.json)

The lead placed width profiles 30024 and 30025 on hold to admit the active v8 composition replays. Automatic CPU readers 30163 and 30164 will compare measured warm runtime and actual reserve against the fit budget once the lead releases and the profiles finish. They enqueue a fit and both held-score jobs when its measured resource projection qualifies. The 3× continuation remains queued. [Wide-arm admission](../../data/tmp/forward_scaling_sweep_20261128/admit_wide.py)

### 2026-11-28 · Width memory without a GPU lease

The 28 GiB wide/deep profile declaration is provisional. The kept stock peak-noise stack is width 128, depth 2. CPU AOT on the pair decoder at width 256 saves about 3,948 bytes per pair, or 4.60 GiB at 1,250,048 padded pairs. Selective recomputation from projected fragment states through row log-sum-exp leaves about 192 bytes/pair, or .22 GiB. The gross 4.37 GiB does not account for CUDA storage reuse and recomputation live ranges. Its extra forward decoder work is approximately .19 TFLOP/update before memory traffic.

An exact two-microtile partition of all 812 archived updates conserves all 1,601,698 scans and each physical pair/edge. Separate chemical owners whenever possible. Nine macro updates need to divide one owner's independent acquisitions, adding .02776% total fragment work and .00774% atom work. Maximum microtile pairs are 53–54% of the original static shape caps, peaks 50–51%, and distinct fragments 52–54%. One backward sum under the original macro divisor followed by a single clip, NorMuon/AdamW and EMA update preserves the intended effective batch. The expected peak is fixed state plus roughly .55 of width-dependent activations. The Cold/full CUDA costs and bitwise numeric drift remain unknown if that path is implemented. The held whole-shape profile stays the direct baseline and needs no scheduled override.

The macro-preserving pack projection uses exact aligned first-fit rows. Across both halves, padded atom rows rise 6.55%, chunks 7.02%, pairs 8.10%, peaks 2.49% and edges 2.07%. The ideal variable-memory scaling projects 15.8–16.3 GiB before context/slack from a 28 GiB whole-tile upper scenario. A warm total of ≤168.31 ms for both halves is needed for B if setup costs 160 s. Whole-cascade checkpointing costs at least 2.25 TFLOP of extra linear work per large tile, before recomputing attention. The paired FiLM/decoder checkpoint has identical CPU loss and gradients and adds approximately .191 TFLOP at most. [Microtile inventory](../../data/tmp/forward_scaling_sweep_20261128/wide-microtiles.json) · [Microtile code](../../data/tmp/forward_scaling_sweep_20261128/wide_microtiles.py) · [Saved-tensor result](../../data/tmp/forward_scaling_sweep_20261128/wide-pair-liveness.json) · [Saved-tensor code](../../data/tmp/forward_scaling_sweep_20261128/wide_pair_liveness.py)

### 2026-11-29 · Shared GPU runtime

Corrected A job 30099 retained the profiled 11.16 GiB Torch reserve and 2.9 GiB anon. Its device span was 107–114 ms/update late in the fit alongside the active v8 lanes. At 10,716 of 19,488 added updates, only 62.2 ms/update remained in budget before any terminal work. Its fastest whole warmed window was 64.5 ms/update. I cancelled at 10,844 updates, after 13 complete added passes, with no endpoint issued. The exact same experiment and cap retry as 30277, waiting for priority v8 gate 30125 and active lanes 30248/30251/30254. Its held and paired children are 30278/30281. This failure is shared-device runtime and gives no evidence about W1 quality at 36 passes. [Interrupted trace](../../data/tmp/forward_scaling_sweep_20261128/a-fit-primed/steps.jsonl)

### 2026-11-29 · Width queue disposition

Both held width profile jobs 30024 and 30025 were cancelled before execution. Their admission readers skipped automatically. This preserves the CPU memory and exact microtile measurements, and leaves achieved CUDA runtime, peak and accuracy for B/C undetermined. A retry 30277 remains dependent on v8 gate 30125.

### 2026-11-29 · Completed duration result

Retry 30277 finished 19,488 additional updates and 38,440,752 draws in 1,478.72 seconds (24.65 minutes), reaching 36 passes and 29,232 updates including its signed stock parent. Warm wall averaged 74.06 ms/update and sampled process GPU busy was 90.19%. Peak Torch reserve was 11.16 GiB and host anon 2.76 GiB. Each continued pass covered all 1,601,698 scans. Held job 30278 and paired reducer 30281 succeeded. Their locked W1 scope used all 327,674 native instance scores and exactly 54,815,613 matching edges with zero overflow.

| Held scope | Stock MRR@25 | A MRR@25 | Paired A minus stock [95%] |
| --- | ---: | ---: | ---: |
| W1 same-formula, 1,181 | .45740 | .44484 | −.01256 [−.02495,+.00009] |
| H1 K128, 154 | .21624 | .19073 | −.02551 [−.05906,+.00576] |
| H1 competitive same-formula, 126 | .26429 | .23390 | −.03039 [−.07255,+.00762] |
| NP500 K128, 500 | .59651 | .58954 | −.00697 [−.02425,+.01036] |
| NP500 competitive same-formula, 475 | .61737 | .61004 | −.00734 [−.02541,+.01080] |

A passes NP500 SwapGuard at .09495 permutation MRR, both native and frozen-tail, and median Spearman .23791 versus stock .09589/.20140. It misses the user W1 gate. Relative to the .474 forecast, same-corpus continuation was .02916 lower than expected. The read covers terminal-cosine-floor continuation after an EMA/optimizer restart. It gives no fresh 36-pass cosine or width estimate. B and C did not run, so the joint saturation gate stays unresolved. Keep stock as the serving control. [Fit receipt](../../data/tmp/forward_scaling_sweep_20261128/a-fit-drained/result.json) · [Paired held receipt](../../data/tmp/forward_scaling_sweep_20261128/a-paired.json)

### 2026-11-29 · Serving decision

The lead closed the Forward-scaling and cross-instrument Forward lines after the completed duration result and the fixed-five ensemble's serving read. On signed W1 lanes 0 and 2, the ensemble changes the native Forward shelf by −.00040 [−.00401,+.00327] and writer-aware issuance versus v7-fix by −.00003 [−.00648,+.00659]. Its standalone same-formula gain of +.02485 [+.01194,+.03794] therefore did not transfer to the tested stack. Keep stock. Confirmed the width profiles and full-data seed fits were cancelled and that their dependent distillation jobs skipped. No cross-instrument fit was submitted by this line. This closure applies to the serving comparison and resource decision. The cancelled width and cross-instrument treatments remain unmeasured. [Stacked ensemble read](2026-11-28_ideate-system_forward-ensemble-full-v2.md) · [Standalone ensemble read](2026-11-28_ideate-system_forward-checkpoint-ensemble.md)
