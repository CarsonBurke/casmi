---
date: 2026-11-27
line: neural-ms
arm: direct-v1
status: completed
result: "NeuralMS-Direct v1 failed SwapGuard: NP500/table_perm .11041 (limit .100), median rho .20170 (limit .25). Expected MRR@25: W1 .01304 vs V4.0 .30971; NP500/table .13525 vs .59727 (delta 95% formula CI [-.4983,-.4247]); H1/K128 .02035 vs .21624. Raw SMILES .283 ms/molecule batched."
topics: forward-model, formula-adduct, instrument-shift, shortcut-leakage, architecture, speed
code: src/casmi/neuralms, scripts/neuralms, tests/test_neuralms.py
scratch: data/tmp/neural_ms_20261127
---

## 2026-11-27: direct-v1

The [CasReadout-v1 record](2026-11-27_codex-fwd-cascade_casreadout-v1.md) reports .21624 H1 overall and .07999 H1 heavy for its frozen Forward-v4.0 comparison. Better standalone NP500 readouts could still hurt the E2E blend. Its unregularized readouts also failed the wrong-spectrum gate despite using V4-embargoed training inputs. DiffFrag's branch record tests a related anti-prior loss with a fixed fragment set. This arm tests whether graph-only mass support can recover heavy and adduct-specific evidence under the same controls.

### Registered design

Six 256-wide graph layers use the shared atom features and precomputed bond/SPD pair codes. The 96 slots depend on the candidate, polarity and adduct family. Subformula counts round with a straight-through estimator, then expand over seven hydrogen shifts, protonation or deprotonation, and the retained carrier. Exact isotope sticks include C, S, Cl and Br through nominal M+4. Remaining probability stays in the unmatched outcome. Closest-centroid matching uses max(3 mDa, 30 ppm). Bidirectional Gaussian supervision sends gradients to continuous slot masses even when there are zero exact matches. Exact absent ions consume probability in the normalized emission. All known CE values contribute equal weights to the ramp probability mixture. Missing CE marginalizes the full scan likelihood at 15, 30, 45 and 65 eV. Independent scan likelihoods add across the bag.

Fit uses the signed 240,400-owner, 1,601,698-scan V4 physical roster, distinct same-formula rivals, and its signed acquisition-matched wrong-spectrum archive. Each epoch samples one physical acquisition per owner. Loss is listwise CE + 0.5 truth NLL + 0.5 wrong-slate variance penalty + 0.5 smooth mass alignment. The wrong-slate control excludes the donor truth. Hold out whole CE vectors on 35% of fit acquisitions for the missing-CE path. Use the final EMA checkpoint, with no outer-panel model selection.

### Predictions and resource bounds before profile

At 32 owners, at most 128 distinct graph encodes, an average 30 atoms and 256 channels, the transformer forward and both adjoints require about 111 GFLOP per update, plus about 30 GFLOP for the slot projections and roughly seven million isotope-stick searches for the two score views. A 100 TFLOP/s effective BF16 throughput gives a 1.4 ms dense-math floor. The separate scatter/search bandwidth floor assumes at least 0.15 GB of kernel reads and writes at about 1.5 TB/s. Measure unpadded and padded graph FLOPs, 20 CUDA-event and wall intervals after six warm updates, compilation graphs and GPU allocator peaks. The pre-profile warm estimate is 35–160 ms per update. Host batch data is a few MiB. The main resident CPU terms are the verified role indexes, libraries and compile workers. Plan 2–4 GiB peak anon during compile and 3–6 GiB peak GPU reserved, with a 6G host and 7 GiB GPU cap. Preflight V4 validation should need under 0.01 CPU-h. The profile gets a separate compilation allowance and decides the fit step budget.

Primary direction: a useful first fit improves heavy H1 and sodium relative to the matched Forward-v4.0 read. Chloride, halogen and ramps may have small sample sizes and are diagnostic. Sharp support at unseen exact masses is the leading failure mode. Pass requires NP500 table perm expected MRR@25 <= .100 and median within-query Spearman <= .25. All five registered outer panels use the expected-tie MRR@25 convention and report coverage. Report both directions of the fixed within-bag 0.5 z-score blend and the signed E2E-hit and E2E-miss contributions. H2 is sealed. Report graph-only and novel-SMILES timing separately.

### 2026-11-27 admission and GPU profile

CPU job 27860 rejected valid measured-only groups absent from the mined-rival composition table. The exact signed owner role now supplies these groups' formulas. Job 27864 verified 240,400 owners, 1,601,698 acquisitions, 1,096,757 rival-role occurrences and 259,757 eligible wrong-scan rows in 7 s at 1.03 GB peak anon. Job 27866 verified signed candidate and E2E identities on all five outer panels. Job 27869 reproduced the Forward-v4.0 baseline and both native-table tail replays. Job 27865 stopped before graph execution due to allocator setup ordering, corrected before 27868.

Profile [27868](../../data/tmp/neural_ms_20261127/profile/profile.json) completed 20 measured updates after six warm updates. Medians were 7.17 ms CUDA, 25.11 ms wall, 1.35 ms loader wait, 43.45 GFLOP of actual encoder matmuls and 47.96 GFLOP with padding. The model evaluated 94 median candidate–scan occurrences and encoded 63.5 median unique graphs. The 40-stick basis entails up to 5.05M searched masses at that median occurrence count. GPU reserved peak was .533 GiB in PyTorch and 1.2 GiB including context. Aggregate host anon reached 2.76 GiB. Total scope CPU was 131.3 s and elapsed time was 83.1 s including two compiled graphs. The only recompile guard was the efficient attention backward's atom width modulo 16. The aligned follow-up 27871 keeps padding on multiples of 16 and requires one graph.

The fit budget is six balanced passes (45,078 updates, 32 owners per full batch and up to three rivals). Each owner's scans cycle from a uniformly chosen starting ordinal so that repeated owner visits expose distinct breakdown observations where available. At the profile's warm median this is 1,132 s wall and 323 s CUDA-event time. The job has a 31 min limit including cached startup, held-card contention and width variation. Host and GPU declarations are 4 GiB and 2 GiB. Evaluation prices 1,750,180 native candidate–scan occurrences and at most 464,268 graph rows. At 128 scan pairs per batch the lower count is 13,674 score tiles, with additional tails from size buckets and repeated graph-adduct conditions. Plan 100–350 s of scorer wall time plus evaluation compilation, with a 12 min limit and 4 GiB host / 3 GiB GPU declarations.

[Aligned profile 27871](../../data/tmp/neural_ms_20261127/profile-aligned/profile.json) used one graph. Medians were 4.11 ms CUDA, 12.75 ms wall, 0.020 ms loader wait, 43.45 GFLOP actual and 62.89 GFLOP padded encoder math. The additional padding removes the modulus guard. The time difference includes a changed concurrent workload and cache state. Startup and 26 updates together took 14.3 s, using 16.6 CPU-s, 2.38 GiB peak host anon and .516 GiB reserved CUDA allocator memory. The fit is job 27872 and the five-panel evaluation is job 27873, conditioned on fit success. Implementation is commit `83812df2`. Thirteen focused pytest cases and Ruff passed.

### 2026-11-27 fit

Job 27872 completed all 45,078 updates in 616.0 s wall (1,125.3 CPU-s), using a single compiled graph. Peak host anon was 2.40 GiB and PyTorch reserved VRAM was .791 GiB. The 4 GiB job cap did trigger file-cache reclaim (3.80 GiB aggregate memory peak). The six passes made 1,442,400 primary owner visits over 1,043,234 distinct physical acquisitions. Logged median relative truth NLL moved from −.142 through step 1,000 to −.426 after step 36,000. Median smooth alignment loss moved from .820 to .339. These are fit objectives and do not qualify held ranking.

Final EMA [receipt](../../data/tmp/neural_ms_20261127/fit/fit.json) binds all trained roles and the 20,232,772-byte checkpoint SHA-256 `d4b6b8e7354233920a39a36a42564c6b2c0cc9ef9fbb6aad6ca8529a560c5ab4`. Evaluation uses the final weights without outer selection.

### 2026-11-27 evaluation

Job 27873 stopped during CUDA initialization. Commits `48e61dda` and `e6a0c705` moved allocator configuration and BF16 autocast ahead of and after device initialization, respectively. Job 27898 completed with the same final EMA in 87.5 s wall, 102.6 scorer CPU-s, 2.14 GiB scorer peak anon and .389 GiB PyTorch reserved VRAM. All five signed panels covered 464,268 candidate rows and 1,750,180 candidate–scan likelihoods. The graph encoder, ion head and scorer compiled seven graphs in aggregate, including specializations for singleton tiles, storage offsets and the latency benchmark. The fit used one compiled graph.

| Panel | Queries / truth reached | NeuralMS MRR@25 | Forward-v4.0 MRR@25 | Paired delta, 95% formula-cluster CI |
|---|---:|---:|---:|---:|
| W1 | 2,750 / 2,107 | .01304 | .30971 | −.29667 [−.31176, −.28153] |
| NP500 table | 500 / 475 | .13525 | .59727 | −.46202 [−.49834, −.42472] |
| NP500 table perm | 500 / 250 | .11041 | .09589 | +.01452 [−.00215, +.03248] |
| NP500 K128 | 500 / 480 | .11970 | .59651 | −.47681 [−.51339, −.43964] |
| H1 K128 | 154 / 126 | .02035 | .21624 | −.19589 [−.25218, −.14311] |

MRR@25 uses expected reciprocal rank across ties and one rival per metric key. NeuralMS fails the .100 perm MRR gate and meets the .25 rho gate (.20170 on 428 usable paired queries, with 9,629 common finite drawing rows). The registered Kin2 tail leaves its perm MRR at .11041. Forward-v4.0 meets both gates (.09589 perm, .20140 rho).

| Slice, NeuralMS vs Forward-v4.0 | W1 | NP500 table | NP500 K128 | H1 K128 |
|---|---:|---:|---:|---:|
| Sodium | .00876 / .21736 (367) | .14904 / .46844 (174) | .13807 / .46842 (174) | .02994 / .12942 (21) |
| Chloride | .00953 / .25647 (23) | .09000 / .70000 (5) | .09000 / .72222 (5) | .00833 / .04048 (10) |
| ≥550 Da | .00921 / .12143 (345) | .26407 / .61237 (166) | .25691 / .61140 (166) | .02467 / .07999 (49) |
| Br or Cl in truth formula | .01202 / .33189 (299) | .21550 / .75052 (32) | .20050 / .75052 (32) | .02500 / .50000 (4) |
| At least one ramped scan | .01039 / .40318 (1,023) | .07823 / .87996 (67) | .05740 / .87996 (67) | 0 queries |

W1's 33 heavy natural-product bags scored .00552 versus .03858. Slice scores use all acquisitions in each eligible bag. H1 has no recorded CE. The report carries the perm slices and all slice intervals.

| Panel | E2E v10.2 to E2E + NeuralMS | E2E_HIT delta / bags hurt | E2E_MISS delta / improved / hurt |
|---|---:|---:|---:|
| W1 | .47390 → .44159 | −.06325 / 111 | −.01187 / 142 / 368 |
| NP500 table | .63841 → .62626 | −.03190 / 15 | +.00858 / 44 / 65 |
| NP500 table perm | .09939 → .09866 | −.08551 / 3 | +.00335 / 67 / 61 |
| NP500 K128 | .65258 → .63528 | −.03669 / 18 | +.00510 / 44 / 65 |
| H1 K128 | .23765 → .20334 | −.13919 / 5 | −.01775 / 21 / 43 |

Fusion uses `z(E2E) + 0.5 × z(NeuralMS)`, with per-bag standardization and E2E_HIT defined by E2E expected RR of one. The [evaluation receipt](../../data/tmp/neural_ms_20261127/evaluation/report.json) includes the reverse fusion, Forward-v4.0 fusion and reachable-miss analysis. The warm 128-drawing raw-SMILES benchmark took .283 ms/molecule, including .203 ms of RDKit parsing and pair features and .080 ms of GPU scoring and input transfer. It used no cut enumeration.

### 2026-11-27 decision

Kill this v1 recipe. A sign reversal leaves W1 at .01458 and lowers NP500 table to .11384. Restricting W1 and H1 to candidates of the truth formula yields .02144 and .03358, respectively. The cross-formula slate cannot account for the large baseline gap. On the 247 NP500 table queries with reachable truth in both lanes, NeuralMS scored .21779 on the measured acquisitions and .22350 on swaps. Forward-v4.0 scored .60422 and .19007 on those queries. The measured failure is a lack of truth-specific ranking signal on the held scans, alongside a failed swap limit.

The hard centroid matcher uses integer indices and a Boolean window, so the truth NLL and contrastive losses have no direct mass gradient into membership. The auxiliary supervises proximity at 1.5 and 15 Da. It can improve the fit objective while choosing rounded subformulas that miss the instrument windows. This is a mechanism consistent with the failed holdout. The run did not isolate exact-formula support, the CE curve, or the isotope treatment, so it cannot assign their contributions. H2 stayed sealed.
