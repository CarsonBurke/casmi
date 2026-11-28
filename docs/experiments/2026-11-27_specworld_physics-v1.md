---
date: 2026-11-27
line: specworld
arm: physics-v1
status: completed
result: "Isolated adapter failed SwapGuard (.12866 perm vs .095; rho .34403). Physics expected MRR@25 vs archived V4.0: W1 .02937/.30971, NP500 table .30843/.59727 (95% delta CI [-.32765,-.25024]), NP500 K128 .29250/.59651, H1 .02005/.21624. Residual lifts NP500 table +.02864 and swap +.02627 over exact-only. Keep module contract and discontinue this checkpoint."
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, scripts/specworld/train_physics.py, scripts/specworld/physics_data.py
scratch: data/tmp/specworld_physics_20261127
---

## 2026-11-27: HybridFragPhysics component test

The [four-engine autopsy](2026-11-26_codex-frontier-autopsy_frozen-frontier.md) found excess unexplained TIC in shared same-formula misses. [The two-cut residue audit](2026-11-26_codex-multistep-tic_frontier-residue.md) measured a clean .20528 NP500 result and .08572 swap for its tighter two-cut assay, while 13.38 NP500 and 18.40 H1 TIC points remained outside the tested formula-plus-isotope box. This arm tests whether exact two-cut evidence plus a learned read of the leftover peaks beats signed archived Forward-v4.0 on the fixed slates. Predict improvement on NP500 K128 sodium or H1 ≥550 Da, with table-perm expected MRR@25 ≤ .095. Report rho, coverage and paired formula-cluster confidence intervals.

The generative channel normalizes exact 0–2-cut pathways, proton/deprotonation vs retained elemental adduct variants, and background. Resolved C/S/Cl/Br sticks through M+4 reuse the NeuralMS isotope basis. Unmatched generated probability and the omitted isotope tail stay in missing mass. Scan-local matching uses max(3 mDa, 30 ppm); observed weights minus assigned ion probability gives a signed residual. A neutral-loss MassRoPE attention over atom states scores the positive residual. Signed missing and explained fragment probabilities project back to participating atoms. Fit truth generative NLL, same-formula rank CE and .5 matched wrong-spectrum null variance. No downstream prior or pretrained weights.

The frozen latent API in `90d93fcb` omits elemental composition and scan-level adduct metadata. A supplemental `PhysicsChemistry` supplies counts, scan IDs, signed charge, elemental delta and precursor m/z without changing the module contracts. The isolated fit supplies these tensors and uses a two-layer bond-message adapter and a peak adapter at d=128, with no learned analog or retrieval inputs. It does not qualify the unified trunks or editor. For replay, score each retained physical acquisition and add its candidate likelihood to the registered bag. All five outer lanes are fixed and H2 stays sealed.

CPU admission 27986 verified the V4 role set (240,400 measured owners, 1,601,698 scans, 259,757 eligible wrong scans) and three panels. Audit 27987 verifies the two remaining held panels after binding the replacement metadata file to the signed stage. Planned B=8, K=4, ~16 live molecules, ~30 atoms and ~200 fragments each; early audit padded to F=256 and P=512. The analytic useful floor is ~.9 GFLOP of adapter and head matmuls and ~512k ion searches across the two score views (80 fixed isotope/carrier positions per fragment). At 30–90 TFLOP/s the matmul floor is .01–.03 ms. Matching, padding and gathering determine the realized cost. Expect 15–50 ms warm wall, 5G host cap and 4 GiB VRAM, with a 6 min profile limit for compilation variance. Profile 20 warm steps first. Plan 6,000 updates (48,000 owner visits) pending observed wall and memory.

### 2026-11-27 profile and fit admission

27990 used one compiled graph over all 25 steps with changing padded widths. The 20 measured updates took 1.08 ms median CUDA and 31.48 ms wall (0.29 ms loader wait). Median live counts were 336 atoms, 2,129 fragments and 1,545 peaks (two views share molecular states). Cold startup and profile took 54.8 s, 65.5 CPU-s, 2.60 GiB peak anon and .309 GiB reserved CUDA. Review subsequently made closest-within-window selection exact for asymmetric ppm windows and masked empty atom attention with a zero-value dummy. Both fixed-width chemistry paths test one capture. The fit stays at 6,000 updates, estimated 190 s warm at the profile wall median, plus compilation and contention. Declare 5G host / 4 GiB VRAM and 10 min.

Evaluation uses B=16/K=8 lanes, score-invariant candidate chunking, and local shape sorting without truncation. The 1,750,180 signed candidate–scan pairs imply at least 13,674 tiles. Budget 3–8 min replay plus cold/worst-width slack with a 15 min cap, 5G host and 4 GiB VRAM. Baseline metric parity across all five lanes was verified by CPU job 27991.

27993 finished 6,000 updates in 191.3 s wall with one compiled graph, 154.8 CPU-s, 2.52 GiB peak host anon and .604 GiB reserved CUDA allocator memory. Its final 833,137-byte EMA has SHA-256 `a626c1a3970d125564e1a0a81e5050d0ac1372aa74a9a490b841d0b07bd81bc2`. The five-panel replay is 27994. The exact-only score is a readout of the joint checkpoint, not a separately fitted ablation.

### 2026-11-27 held result

27994 scored 464,268 drawing rows and 1,750,180 physical candidate–scan occurrences in 179.1 s wall, 122.2 CPU-s, 2.38 GiB peak anon and 1.23 GiB reserved CUDA memory. One adapter guard for the placeholder WL tensor's width compiled a second graph during the changing-width W1 replay. The fit and fixed-shape tests each used one graph. Ten focused contract and physics tests passed through CPU job 27997. [Five-panel report](../../data/tmp/specworld_physics_20261127/eval/report.json)

| Panel | Queries | Hybrid | Exact channel | Forward-v4.0 | Hybrid minus V4, 95% formula-cluster CI |
|---|---:|---:|---:|---:|---:|
| W1 | 2,750 | .02937 | .02923 | .30971 | −.28034 [−.29526, −.26572] |
| NP500 table | 500 | .30843 | .27979 | .59727 | −.28884 [−.32765, −.25024] |
| NP500 table perm | 500 | .12866 | .10238 | .09589 | +.03276 [+.01468, +.05207] |
| NP500 K128 | 500 | .29250 | .26406 | .59651 | −.30400 [−.34368, −.26456] |
| H1 K128 | 154 | .02005 | .01862 | .21624 | −.19619 [−.25032, −.14777] |

Numbers are expected-tie MRR@25 with one rival per metric key. The hybrid fails .095 perm and has rho .34403 across 428 usable queries. The exact-channel readout from the same checkpoint also fails (.10238 perm, .25952 rho). Archived V4 is .09589 perm and .20140 rho. NP500 K128 sodium (174) is .28936 hybrid, .26611 exact, .46842 V4. H1 sodium (21) is .00000/.00000/.12942, and H1 ≥550 Da (49) is .00734/.00724/.07999. The complete chemistry and CE cohorts are in the report.

Same-formula-only filtering leaves W1 hybrid .03537 versus V4 .31082, and H1 .03433 versus .21624. On 247 NP500 cases with truth reachable in both lanes, adding the residual moves right-spectrum MRR .41690 to .45020 and perm .20696 to .26000. The residual raises incorrect-spectrum ranking more than right-spectrum ranking on this common cohort. The exact component already fails independently of the residual. This isolates a failure of the fitted score, with no evidence that slate composition alone explains it. The comparisons leave the relative effects of peak/atom representation, fit dose, and likelihood calibration unresolved.

Discontinue this isolated checkpoint as a replacement forward scorer. Keep the chemistry interface and localized error-map implementation for the joint model to test with shared trunks. H2 stayed sealed.
