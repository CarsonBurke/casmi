---
date: 2026-11-27
line: specworld
arm: physics-v3
status: completed
result: "Closed 67.6% of the v2 NP500 table gap (+.17670 [+.14615,+.20738]). Hybrid expected MRR@25 vs V4.0: W1 .17290/.30971, NP500 table .51261/.59727, H1 .11863/.21624. Perm passes at .08605 with rho .18257. Misses all three registered right-spectrum targets."
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, src/casmi/specworld/fragment_cascade.py, src/casmi/specworld/ion_match.py, scripts/specworld/train_physics.py
scratch: data/tmp/specworld_physics_v3_20261127
---

## 2026-11-27: Cut chemistry and calibrated fragment cascade

The [shared-trunk v2 assay](2026-11-27_specworld_physics-v2.md) scored .336 NP500 table versus .597 for signed Forward-v4.0. Its residual weakly changed ranking and its exact-only read scored .337. The [Flagship V4 record](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) documents gains from cut/complement and inter-fragment competition, using 12 signed corpus passes. V2 already used a fixed in-window Gaussian. V3 tests learned instrument-dependent mass calibration, learned cut chemistry, fragment cascade messages and matching the incumbent's 0–3-cut graph support together. Predict the exact channel improves on each v2 right-spectrum panel. The assay measures how much of the gap this treatment closes under one owner-balanced epoch. The cut, calibration and support changes are bundled, and V4's higher acquisition exposure remains a confound.

Module 2 still consumes the shared MolTrunk and SpecAnalogTrunk states. Native packed cut-bond IDs resolve to oriented endpoint and bond-order/conjugation/ring features. Fragment embeddings combine inside attention, outside atom pool, cut count, elemental counts and the global molecule state. Two sparse bidirectional message blocks read strict containment parents/children, cleavage complements and fragments of equal formula. Use 0–3-cut support for the component fit and held replay to test against incumbent support. Existing unified collators continue to admit a 2-cut configuration for explicit comparison and constrained candidate generation.

Train native domain/polarity mass offsets, per-domain relative precision and an absolute precision term under the V4 Gaussian equation. The generalized sparse likelihood uses the same Gaussian arithmetic as native `match_likelihood` and retains H transfer, water losses, both carriers and fixed C/S/Cl/Br isotopes. All eligible isotope-ion edges contribute density. Probability, missing mass and signed atom attribution use a conserving nearest-centroid assignment. Candidate-blind peak noise and the intensity-centered unexplained TIC read remain in the model. Fit generative and same-formula contrastive scores plus the v2 matched-null penalty. No pretrained weights.

Use all 240,400 signed owners, one deterministic physical acquisition per owner and existing matched wrong controls. H2 is sealed. Compare the full joint score and same-checkpoint exact read to archived Forward-v4.0 on the five registered panels. The replacement thresholds are W1 ≥ .310, NP500 table ≥ .600, H1 K128 ≥ .215 and table-perm ≤ .095. Report rho and chemistry slices, including sodium on K128.

Profile 20 post-compile updates with B=8, K=4, physical width 128, three loading workers, no dense fragment-by-fragment attention. V2 measured 25.27 live encoder GFLOP, 72.28 padded and 2,049 live 0–2-cut fragments in that geometry. Estimate 4,000–7,000 live 0–3-cut fragments across the views. Two message blocks add about 2.0 MFLOP of projections per fragment including backward (8–14 live GFLOP, before the cut encoder and measurement head). The useful matmul floor is about .4–1.6 ms at 30–90 TFLOP/s. Padded isotope geometry, scatters and sparse mass edges dominate the measured wall. Predict 35–90 ms per warm update and 4–7 GiB peak host anon with compilation. Profile declaration 8G host scope and 6 GiB VRAM, with a 12-minute compile-inclusive gpuscope lease. Derive full fit and held replay declarations from the profile.

### 2026-11-27 profile qualification

The signed three-cut loader passed on a real B8/K4 tile (28075). The packed cut-depth, high-word containment, complements and unified editor merge tests passed. CPU/GPU comparisons to native `match_likelihood` on its common support verified the learned Gaussian density and adjoints (28073). The linked CPU suite passed 41 tests (28086).

The initial profile 28077 captured a second graph before update 10. It was stopped to qualify the revised path, which encodes the candidate-side cascade once and indexes it for compact wrong views. The replay now also verifies selected instrument domains against their signed packed rows. Repeat the 20-update profile with Dynamo recompile reasons enabled.

28093 completed the repeated profile. The 19 cached timed steps measured 38.06 ms median CUDA, 52.17 ms wall and .43 ms loader wait. One Inductor mixed-order fusion size threshold divides the 1,024 and larger fragment lanes into two compiled graphs. There were 7,006 live fragments at the median. Archived domains were verified on all five panels by 28100, and the shared-fit change passed 27 linked CPU tests (28097).

The fit stays B8/K4 for 30,050 updates and the full owner epoch. The initial profile projects 1,568 s warm wall, 1,144 s of CUDA-event time and roughly 1,200 TFLOP of major live encoder and cascade projections. The 44-minute gpuscope cap covers cold compilation and heavy fragment lanes. Declare 7G host and 6 GiB VRAM. Held replay uses B16/K8 (at least 13,674 tiles), projected 0.20–0.55 ms per candidate–scan pair plus cold compile. Declare 7G host and 6 GiB VRAM with a 27-minute gpuscope cap.

Full fit 28101 and its dependent final-EMA replay 28102 are submitted at priority 2. The completed profile peaked at 4.02 GiB host anon and 3.93 GiB reserved CUDA, with 181.90 s elapsed including both compile lanes.

28101 completed 30,050 updates and 240,400 primary acquisitions with two compiled graphs, 1,250.73 s wall, 1,413.99 CPU-s, 3.34 GiB peak host anon and 4.41 GiB reserved CUDA. One transient allocator mapping retry during contention recovered within the fit. The 28,677,755 byte final EMA has SHA-256 `7cf638692ce8337d4adb00c3a4eed99b59128567f0c6a24eb2b5e8188608725e`. Job 28102 replays this final EMA only.

### 2026-11-27 held verdict

28102 replayed all 464,268 drawing rows and 1,750,180 physical candidate–scan pairs in 772.1 s elapsed, with one compiled graph, 4.75 GiB peak host anon and 6.73 GiB reserved CUDA. The card-level peak was 7.4 GiB versus the 6 GiB declaration. [Five-panel report](../../data/tmp/specworld_physics_v3_20261127/eval/report.json)

| Panel | Queries | V2 hybrid | V3 hybrid | V3 exact | Forward-v4.0 | V3 minus V4, 95% formula-cluster CI |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 2,750 | .08194 | .17290 | .17244 | .30971 | −.13680 [−.14935, −.12495] |
| NP500 table | 500 | .33591 | .51261 | .51237 | .59727 | −.08466 [−.11289, −.05784] |
| NP500 table perm | 500 | .08138 | .08605 | .08597 | .09589 | −.00984 [−.02169, +.00109] |
| NP500 K128 | 500 | .32730 | .50714 | .50687 | .59651 | −.08936 [−.11827, −.06285] |
| H1 K128 | 154 | .05101 | .11863 | .12065 | .21624 | −.09761 [−.14683, −.05206] |

V3 improves over v2 by .09096 on W1 (paired formula-cluster 95% CI [.08093, .10155]), .17670 on NP500 table ([.14615, .20738]), .17984 on NP500 K128 ([.14836, .21074]) and .06763 on H1 ([.03022, .10691]). It closes 67.6% of the v2 NP500 table gap. Perm clears .095. Median within-query Spearman is .18257 (426 usable queries) versus v2 .22694 and V4 .20140. All three preregistered right-spectrum gates fail.

| Chemistry slice | Queries | V3 hybrid | Forward-v4.0 |
|---|---:|---:|---:|
| NP500 K128 [M+Na]+ | 174 | .40834 | .46842 |
| NP500 K128 [M+Cl]− | 5 | .60000 | .72222 |
| NP500 K128 ≥550 Da | 166 | .55371 | .61140 |
| NP500 K128 Br/Cl | 32 | .68867 | .75052 |
| NP500 K128 ramped CE | 67 | .77047 | .87996 |
| H1 K128 [M+Na]+ | 21 | .11107 | .12942 |
| H1 K128 [M+Cl]− | 10 | .08333 | .04048 |
| H1 K128 ≥550 Da | 49 | .02712 | .07999 |

At the truth formula, V3 scores .17531 W1 versus V4 .31082 and .12471 H1 versus V4 .21624. The exact channel explains the improvement. For bags with exact-score standard deviation above 1e−6, median residual-to-exact within-bag standard deviation remains below 1.1e−6 on all panels. The residual changes expected RR for 21 of 500 NP500-table queries and lowers H1 by .00202 versus exact-only. The final calibrator learned a 4.13 ppm relative width for timsTOF and a 0.54 mDa shared absolute width. The timsTOF offsets are +2.99 ppm in positive mode and +0.02 ppm in negative mode.

The changes raise the exact ranking but leave the checkpoint below replacement quality. This treatment combines cut geometry, cascade messages, capacity, cut support and mass calibration. It does not isolate those effects, and its signed owner epoch has fewer acquisitions than the V4 fit. The unified judge and editor can consume the peak residual and observed-capped atom map. Their joint data path needs matching support and canonical peak features before any direct warmstart. H2 stayed sealed.
