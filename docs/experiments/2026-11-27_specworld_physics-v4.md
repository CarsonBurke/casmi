---
date: 2026-11-27
line: specworld
arm: physics-v4
status: completed
result: "Passes SwapGuard (perm .08447, median rho .14286) and misses all right-spectrum replacement targets. V4 expected MRR@25 vs Forward-v4.0: W1 .20307/.30971, NP500 table .52788/.59727, NP500 K128 .52304/.59651, H1 .11658/.21624. W1 rises +.03017 over v3 (95% CI [.02165,.03874]); four-epoch budget ends before NLL plateau."
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, scripts/specworld/train_physics.py, scripts/specworld/physics_data.py
scratch: data/tmp/specworld_physics_v4_20261127
---

## 2026-11-27: Native-sized affine item head and multi-epoch signed fit

The [v3 assay](2026-11-27_specworld_physics-v3.md) recovered 67.6% of the v2 NP500-table gap and passed .095 permutation MRR. The v3 checkpoint already used width 128 and the signed loader already used square-root intensity weighting. Its residual score varied by less than 1.1e−6 of exact evidence at the median within-bag scale. The [V4.0 record](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) gives the native acquisition-conditioned head and a 12-pass incumbent. Predict improvement over v3 on every right-spectrum panel. Replacement requires NP500 table and K128 ≥ .600, W1 ≥ .310, H1 K128 ≥ .220 and NP500-table perm ≤ .090. Report K128 chemistry and median within-query Spearman separately. H2 stays sealed.

Keep the shared graph trunk, cut/cascade encoder, signed 0–3-cut support, and calibrated density. Use width 128, full affine FiLM and the native GELU–Linear–LayerNorm–GELU item block with 42 logits (±3 H transfer, 0–2 water losses, proton and retained carriers). Run the candidate-blind native-size PeakNoise architecture, width 128 with two set-pooling layers. The decision score is exact likelihood. Softmax probability spent on peaks with no observed match lowers the exact score. Continue returning signed peak residuals, missing probability and observed-capped atom attribution. The assay does not train the spectrum trunk or a separate residual scorer.

Train from scratch on the same signed V4 corpus, holding out whole formulas from the fit for the stopping probe. Rotate acquisitions over up to four owner epochs; Train at least three whole owner epochs. Stop after that minimum if the fixed internal probe NLL fails to improve by .01 nats per owner over the selected epoch in one complete epoch. Select the best admitted NLL and record the exact and tie-neutral rank probe metrics at every epoch. The seed slate and matched wrong donors use the same signed data and loss. Selection uses the internal probe only. Replay the selected signed fit on all five fixed outer panels once.

Before the GPU profile, audit packing on 240,400 signed owners. Exact candidate-slate fragment offsets give the target padding buckets. Read about 7.7 MB of compact candidate offsets, sort one bounded window at a time and calculate two passes of batch maxima. Predict a 20–35% reduction in fragment slots at B8/K4, 6–15 CPU-s, and 0.8–1.2 GiB host memory. No persistent tape.

Profile 20 warm updates at B16/K4 with fragment-lane and peak bucketing. At ~14,000 live fragments, the retained v3 cascade adds ~28 GFLOP/update including backward and the item MLP adds ~2 GFLOP. The molecule trunk adds approximately 13–20 GFLOP. At 30–90 TFLOP/s the useful projection floor is ~.5–1.7 ms; padding, mass kernels and scatters dominate actual GPU time. Predict 45–100 ms wall per warm update, 4–7 GiB peak host anon and 4–10 GiB VRAM for the initial shape sample. Profile with an 8G host scope, 11 GiB VRAM and a 12-minute compile-inclusive cap. Inspect the largest admitted fit geometry separately before selecting fit and held lease sizes.

### 2026-11-27 qualification and fit admission

28168 verified all 240,400 audit acquisition assignments. At B8/K4, fragment-aware packing cuts real padded slots 1.520B to .920B (39.45%) and wrong padded slots .462B to .299B (35.29%). B16/K4 gives .920B real and .250B wrong padded slots with half as many updates. Its largest padded tile is 524,288 fragment slots, twice the B8 tail. The audit took 4.76 CPU-s and 1.18 GiB peak anon. 28174 authenticated the whole-formula split: 238,354 fit owners, 2,046 probe owners on 354 formulas, and all matched wrong acquisitions on their own split side. The probe owner digest is `85098fde24a6f773efc48e62d021b81e04bca4a32c5a33680ef6e895929f9480`. Ruff and 44 linked CPU tests passed (28178), including v3 strict checkpoint loading, ±3 H support, affine gradients, and exact-only residual/atom-map behavior.

28170 measured 20 cached B16/K4 updates, median 27.83 ms CUDA, 59.80 ms wall and .63 ms loader wait, with two Inductor fusion lanes. Live major projection work was 16.00 encoder GFLOP plus 60.58 physics GFLOP per update versus 42.68 and 173.15 padded. The observed 2,048-fragment profile tail used 2.26 GiB of reserved CUDA. Bounding the full 8,192-fragment tail and cached workspaces gives an 11–12 GiB fit declaration. The plan is 14,898 updates per epoch, up to 59,592 total, with a fixed 128-batch internal probe per epoch. Warm projection is ~3,564 s wall, 1,659 CUDA-event seconds and about 4.56 PFLOP of major live work at the observed medians. Declare 8G host and 12 GiB VRAM with an 82-minute gpuscope cap, including cold probe graphs, tails and contention.

Fallback outer replay uses the existing B16/K8 signed per-acquisition loader and at least 13,674 tiles for 1,750,180 pairs. The v3 replay took 772.1 s with a card-level 7.4 GiB peak. Allow comparable pair cost with the larger item head and no spectral residual work, including a 24-minute gpuscope cap and 7G host / 10 GiB VRAM declaration. Reserve no outer checkpoint selection.

Fit 28180 is running from scratch. Its dependent registered replay 28181 will read only the signed EMA selected by the formula-disjoint internal probe.

### 2026-11-27 replay reuse qualification plan

Each drawing within one of the 4,403 nonempty held bags shares its scan multiset with its rivals. A bounded wave can encode native candidate fragments once, then use the original S=1 acquisition geometry and signed physical pair ordinals. Across the five panels this reduces live fragment encoding from 1.972B to 457.44M passes. The 1,750,180 candidate–scan likelihoods are still required.

Qualify with the first available signed epoch EMA by interleaving unchanged and wave paths over 24 fixed evenly spaced whole bags each from W1, NP500 table and H1. This uses 7,247 drawings and 62,389 physical pairs. Candidate-cascade forward projection work is ~67.4 versus 7.18 TFLOP per arm/pass, and both arms evaluate all signed ion matches. Predicted warm wall is 20–65 s unchanged and 12–35 s wave. Declare 7G host scope and 9 GiB VRAM, with a 9-minute compile-inclusive cap. Admission to held replay requires every physical pair exactly once, absolute drawing-score delta divided by its scan count ≤ .001 and identical query rank metrics within roundoff, plus ≥20% lower median warm wall time. This check selects execution geometry only.

28191 measured median warm wall 39.35 s unchanged versus 17.58 s wave (55.3% reduction), with no changed expected RR queries on the sampled bags. Maximum normalized absolute drawing-score errors were .00211 W1, .00427 NP500 table and .00439 H1, all above the preregistered .001 ceiling. Keep the original replay 28181 for the verdict. The candidate reuse benchmark and prototype patch are archived under `profile-wave/`.

### 2026-11-27 fit outcome

28180 completed 59,592 updates and 953,416 signed owner visits in 4,215.44 s wall, with four compiled training/probe graphs, 4.61 GiB peak host anon and 8.38 GiB reserved CUDA. A signed offset audit (28294) counts 840,249 distinct acquisitions out of 1,588,131 eligible in the fit partition. The internal probe selected epoch 4. Its .02198-nat improvement over epoch 3 exceeds the .01 threshold, so the run stopped at its budget before establishing a plateau. The 30,553,452-byte selected EMA has SHA-256 `691b9d098cbe4726a2c4687cd94c1471f48bc7d4d50436349a2c7c4a07775349`.

| Epoch | Acquisition visits | Probe exact NLL per owner | Probe MRR |
|---|---:|---:|---:|
| 1 | 238,354 | −4.78055 | .95888 |
| 2 | 476,708 | −4.88326 | .95974 |
| 3 | 715,062 | −4.93680 | .96275 |
| 4 | 953,416 | −4.95878 | .96239 |

Probe ranking is over the signed small same-formula slates. The probe NLL selects the checkpoint. All outer thresholds use the five unchanged registered slates.

### 2026-11-27 held verdict

28181 replayed 464,268 drawing rows and 1,750,180 candidate–scan pairs in 769.76 s wall, using one compiled graph, 4.46 GiB peak host anon and 6.88 GiB reserved CUDA. The checkpoint's decision evidence is its exact likelihood on every row. [Five-panel report](../../data/tmp/specworld_physics_v4_20261127/eval/report.json)

| Panel | Queries | V3 HybridFragPhysics | V4 HybridFragPhysics | Forward-v4.0 | V4 minus Forward-v4.0, 95% formula-cluster CI |
|---|---:|---:|---:|---:|---:|
| W1 | 2,750 | .17290 | .20307 | .30971 | −.10664 [−.11794, −.09632] |
| NP500 table | 500 | .51261 | .52788 | .59727 | −.06939 [−.09594, −.04543] |
| NP500 table perm | 500 | .08605 | .08447 | .09589 | −.01142 [−.02389, +.00096] |
| NP500 K128 | 500 | .50714 | .52304 | .59651 | −.07346 [−.10043, −.04954] |
| H1 K128 | 154 | .11863 | .11658 | .21624 | −.09966 [−.14299, −.05690] |

Relative to v3, W1 gains .03017 (paired formula-cluster 95% CI [.02165, .03874]), NP500 table gains .01527 ([−.00533, .03538]), NP500 K128 gains .01590 ([−.00500, .03565]), and H1 changes −.00205 ([−.03440, .03041]). The overall NP500 gains and H1 change remain uncertain at this sample size. The permutation score passes .090. Median within-query rho is .14286 on 427 usable queries, down from .18257 in v3 and .20140 in Forward-v4.0. All right-spectrum thresholds fail.

| Chemistry slice | Queries | V4 HybridFragPhysics | Forward-v4.0 |
|---|---:|---:|---:|
| NP500 K128 [M+Na]+ | 174 | .40396 | .46842 |
| NP500 K128 [M+Cl]− | 5 | .56667 | .72222 |
| NP500 K128 ≥550 Da | 166 | .53875 | .61140 |
| NP500 K128 Br/Cl | 32 | .70764 | .75052 |
| NP500 K128 ramped CE | 67 | .81675 | .87996 |
| H1 K128 [M+Na]+ | 21 | .08426 | .12942 |
| H1 K128 [M+Cl]− | 10 | .01667 | .04048 |
| H1 K128 ≥550 Da | 49 | .03141 | .07999 |

Restricting the slates to the truth formula leaves W1 at .20577 versus Forward-v4.0 .31082 and H1 at .11685 versus .21624. The remaining gap includes same-formula isomer discrimination. This bundled experiment changes the ion head, acquisition conditioning, noise capacity, observation support, residual decision score, batching and dose. It cannot assign the gains to any one of them. The internal generative likelihood kept improving even though held H1 ranking showed no measured gain over v3. The final checkpoint fails the replacement gates. H2 stayed sealed.
