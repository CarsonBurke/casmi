---
date: 2026-11-27
line: neural-ms
arm: direct-v1
status: running
result: unknown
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
