---
date: 2026-11-28
line: ideate-prior
arm: forward-scaling-sweep
status: running
result: unknown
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
