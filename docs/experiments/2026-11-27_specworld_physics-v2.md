---
date: 2026-11-27
line: specworld
arm: physics-v2
status: completed
result: "Cleared NP500 table-perm (.08138) and missed median rho (.22694 vs .15) plus all four chemistry gates. Hybrid expected MRR@25 vs archived V4.0: W1 .08194/.30971, NP500 table .33591/.59727, K128 sodium .30705/.46842, H1 .05101/.21624. Residual score has negligible within-bag variation."
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, src/casmi/specworld/ion_match.py, scripts/specworld/train_physics.py, scripts/specworld/physics_data.py
scratch: data/tmp/specworld_physics_v2_20261127
---

## 2026-11-27: HybridFragPhysics with shared trunks

The [v1 assay](2026-11-27_specworld_physics-v1.md) lost to archived Forward-v4.0 in every right-spectrum panel. Its residual raised NP500 table-perm by .02627 over the exact channel. The four interventions are trained jointly. Predict a larger right-spectrum lift from the exact channel than from the residual, with the residual contributing less on table-perm than it did in v1. The replacement gates are expected MRR@25 > .315 W1, > .605 NP500 table, > .500 on NP500 K128 sodium and > .220 H1, with table-perm ≤ .095 and median within-query Spearman ≤ .15. Compare with archived Forward-v4.0 and the exact-only readout on all five signed panels, with formula-cluster confidence intervals and chemistry/CE slices. These simultaneous gates are ambitious because the exact support is still capped at two graph cuts.

Use real shared four-layer d=256 MolTrunk and SpecAnalogTrunk from scratch. The component assay supplies no reference-library analog tokens or rank priors. Use the frozen signed V4 role set with one deterministic acquisition per measured owner for all 240,400 owners, from 1,601,698 eligible scans. This is one owner-balanced epoch versus 48,000 sampled owner visits in v1. Same-formula candidates and genuine acquisition-matched wrong spectra follow the signed controls. H2 stays sealed.

The exact channel generates −2 through +2 hydrogen transfers and zero through two water losses for proton/deprotonation and retained-adduct carriers. Ion validity checks composition and precursor m/z. The C/S/Cl/Br envelope is fixed and the unmaterialized isotope tail remains missing mass. Normalize fragment emissions conditional on signed charge, elemental adduct delta, precursor m/z and CE statistics. Peak tokens enter only the discrimination channel and the candidate-blind observation noise model. Canonical V4 peak features feed a per-peak noise gate, with Gaussian in-window density and the uniform-background log range log(precursor m/z + 2). The bounded residual scores positive unexplained TIC using intensity-centered affinity within each physical scan. An entirely unexplained scan produces zero residual score. The atom map projects missing minus matched predicted mass through fragment membership. Train truth log-density, same-formula ranking and a 1.5-weight matched wrong-spectrum variance penalty with a separate term on residual evidence.

Profile 20 warm updates at B=8, K=4 with compact wrong views and power-of-two padded geometry. For ~350–500 live atoms and ~1,500 peaks over the two views, four d=256 encoder blocks cost approximately 35–43 GFLOP per update including backward, before attention and downstream heads. The matmul floor at 30–90 TFLOP/s is .4–1.4 ms. With ~2,100 live fragments, the 30-item lattice admits up to ~63,000 monoisotopic probes plus up to 40 fixed isotope sticks per item. The reverse centroid index avoids materializing the dense isotope product. Estimate 35–120 ms warm wall per update, 3–6 GiB host anon including two trainers' compiled graphs and signed inputs, and 2–5 GiB peak allocator reserve. Declare a 7G host and 6 GiB VRAM profile with a 12 minute compile-inclusive limit. Choose fit and held replay declarations after measuring the profile and compilation.

### 2026-11-27 shared-trunk profile

28026 ran one Dynamo graph over the 25 updates, with all 20 timed updates reusing it. Median CUDA was 23.05 ms, warm wall 51.73 ms and loader wait 25.37 ms. Live encoder work was 25.27 GFLOP versus 72.28 padded, with 350.5 atoms, 2,049 two-cut fragments, 816.5 measured peaks and 138.5 matched-null peaks. The profile took 92.85 s including compilation, 139.59 CPU-s, 3.10 GiB peak host anon and .87 GiB reserved CUDA allocator memory.

The branch now includes the latest main trunk at `640ebdf1`, whose spectrum heads encode both m/z and relative neutral loss. Repeat the same 20-step cost profile on that source with three concurrent ordered loaders to cover the measured I/O stall. The editor's atom map preserves observed-intensity-capped fragment credit via a second sparse projection. The score-only fit and replay omit that projection.

28036 reused one Dynamo graph for all 20 timed steps. The updated loader measured .27 ms median wait, 42.95 ms warm wall and 38.74 ms CUDA under shared-GPU load. Fixed-shape masked observations, compact wrong-row loss equivalence, exact H and water shifts, emission isolation and atom localization passed on CPU. 28035 established forward and gradient parity for sparse CUDA matching and observation credit, including 30 item variants.

The unchanged B=8, K=4 fit visits all 240,400 owners in 30,050 updates. The warm-wall estimate is 1,291 s at the fit-path profile median, with compilation and long-tail geometry in the 34-minute lease. The warm CUDA-event budget is 1,164 s and the major useful encoder work is about 760 TFLOP at the sample median. Declare 5G host anon and 4 GiB VRAM in gpuscope. Five-panel scoring uses B=16, K=8, with at least 13,674 batches for the 1,750,180 signed candidate–scan pairs. Project 0.17–0.35 ms per pair including graph/peak encoding and input staging, plus compile and irregular-width overhead. Declare 6G host anon and 5 GiB VRAM with a 24-minute evaluation lease.

Fit 28038 consumes the full owner epoch. Held replay 28039 depends on its success and scores the final EMA without selecting a checkpoint on an outer panel.

28038 completed 30,050 updates and 240,400 primary acquisitions with one Dynamo graph, 758.46 s wall, 998.77 CPU-s, 2.82 GiB peak host anon and 1.17 GiB reserved CUDA allocation. The 26,458,370-byte EMA has SHA-256 `6a5cdb8d5b778b53be07e12b9979099ef84ff648a9bc068b4fe6f1b93a3a6b1a`. The final contract, physics and matcher suite passed 16 CPU tests (28040) and two eager/compiled CUDA parity tests (28035).

### 2026-11-27 held verdict

28039 replayed 464,268 candidate rows and 1,750,180 candidate–scan occurrences in 143.0 s elapsed with one Dynamo graph, 2.83 GiB peak host anon and .89 GiB reserved CUDA allocator memory. [Five-panel report](../../data/tmp/specworld_physics_v2_20261127/eval/report.json)

| Panel | Queries | Hybrid | Exact channel | Forward-v4.0 | Hybrid minus V4, 95% formula-cluster CI |
|---|---:|---:|---:|---:|---:|
| W1 | 2,750 | .08194 | .08211 | .30971 | −.22777 [−.24156, −.21417] |
| NP500 table | 500 | .33591 | .33700 | .59727 | −.26136 [−.29415, −.22709] |
| NP500 table perm | 500 | .08138 | .08124 | .09589 | −.01451 [−.02791, −.00207] |
| NP500 K128 | 500 | .32730 | .32840 | .59651 | −.26920 [−.30300, −.23431] |
| H1 K128 | 154 | .05101 | .05104 | .21624 | −.16523 [−.21579, −.11895] |

The hybrid clears the .095 permutation-MRR ceiling and misses the .15 rho ceiling at .22694 on 425 usable queries. The jointly trained exact-only readout has rho .22158. Archived Forward-v4.0 has rho .20140. All four right-spectrum gates fail. The hybrid ranks better than v1 on every right-spectrum panel and lowers perm by .04728, but the full epoch and bundled fixes leave a large gap to V4. The experiment does not isolate their separate effects.

| Chemistry slice | Queries | Hybrid | Forward-v4.0 |
|---|---:|---:|---:|
| NP500 K128 [M+Na]+ | 174 | .30705 | .46842 |
| NP500 K128 [M+Cl]− | 5 | .23333 | .72222 |
| NP500 K128 ≥550 Da | 166 | .45350 | .61140 |
| NP500 K128 Br/Cl | 32 | .38659 | .75052 |
| NP500 K128 ramped CE | 67 | .46006 | .87996 |
| H1 K128 [M+Na]+ | 21 | .01521 | .12942 |
| H1 K128 ≥550 Da | 49 | .01438 | .07999 |

Holding the slates to the truth formula leaves W1 hybrid .08563 versus V4 .31082 and H1 .05182 versus .21624. The weak right-spectrum ranking persists among isomers. Among bags with exact-score standard deviation above 1e−6, the median ratio of within-bag residual to exact score standard deviation ranges from 7.2e−7 (W1) to 1.8e−5 (H1). The residual changes expected reciprocal rank in 43 W1 and 12 NP500-table queries. V2 curbs the v1 residual shortcut with little surviving corrective signal. The exact channel accounts for nearly all of the fitted ranking and remains the dominant measured deficit. The assay does not distinguish missing exact support from poor probability allocation within that support.

Keep the shared module and atom-map tests for integration. The fitted checkpoint fails the replacement gates. H2 stayed sealed.
