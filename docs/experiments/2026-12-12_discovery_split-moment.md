---
date: 2026-12-12
line: discovery
arm: split-moment
status: running
result: unknown
topics: inverse, training-recipe, instrument-shift
code: scripts/discovery/split_moment.py
scratch: data/tmp/discovery_split_moment_20261212/
---

## 2026-12-12 · Does the geometry of a spectrum carry across acquisitions?

Records searches cross-view, complementary, style transfer and frame potential found [38186](2026-12-11_discovery_view-spectra.md), [38204](2026-12-11_discovery_round-grade.md), [41121](2026-12-12_discovery_retrieval-frame.md) and [the acquisition audit](../ideas/unseen-acquisition-chemistry.md). The old catalogue half-view arm gained .0029. Agreement between the molecular and spectral similarity matrices helped sparse queries for Duplex without an established overall gain. The acquisition audit identified 2,278 instrument pairs in a different supervision regime, only 10 natural products. Test [replicate geometry](../ideas/split-moment-inverse.md) without importing any other source.

Use only 40887 protocol and 38186 signed complementary physical views of those 70,902 FIT owners. For all trials, select half of the owners in expectation at each step for a uniformly random single half-bundle, use the complete observation otherwise, including identical singletons. Keep Duplex training losses with fresh dropout. Control uses 41121 agree penalty on that selected view. Paired arm uses the average squared discrepancy between the learned molecular Gram matrix and each complementary scan Gram matrix. Cross uses the inner product of those discrepancies on different halves. To bound negative alignment, mix .5 cross with .5 paired, exactly squared discrepancy of the average Gram. For compute reuse the full bundle twice whenever selected, and compute the alternate half only for the selected incomplete half of each batch. Retain independent dropout across halves. The symmetrized off-formula penalty ignores the diagonal and padding. The authorization split is not a randomized instrument change. Residuals can be correlated, so the cross term does not guarantee an unbiased estimate.

Use untouched 40887 Duplex inference for every arm. Predict .606/.609/.614 respectively, versus .60215 Duplex on 18,038 supplied queries. Predict +.018/.022/.025 on the 1,721 sparse owners. Fixed 39981 joint +.002/.003/.005 versus .79070. Freeze all 88,171,434 positions on the same inventory before outcomes. Keep 446 misses zero, split 5,003 rotation contacts and clear, report RR@25 primary, first, recall@128, sparse ≤320 tokens and weak effective count ≤32 secondary per 41121. Use 4,096 family draws and simultaneous intervals within metric for six contrasts. No protected reads.

Profile from 41055/62/81. Fixture and plan via cpujob 2 CPUs 3 GiB 28s each .002 CPU-h .9 GiB RSS vs ~.45 imports. Profile two passes × three treatments 2 CPUs 5 GiB host 27 GiB VRAM 44s, .008 CPU-h 24 GPU-s vs 10s replay and 1.9 GiB anon, 3.3 GiB RSS. Full projected 132s replay plus 15s overhead, .045 CPU-h, 4.6 GiB RSS vs ~4.2 GiB anon including 2.43 GB weights, revisit from profile. Issue profile/full gpuscope 2 CPUs 6 GiB host 11 GiB device 32/142s, .005/.029 CPU-h 13/90 GPU-s vs 6/43s sweep and 1.8 GiB anon. Grade 2 CPUs 5 GiB 46s .006 CPU-h 2.3 GiB RSS vs 10s/1.0 anon.

### 2026-12-12 · Width correction

41145 passed both CPU fixtures. 41149 stopped before training because the 640-token feature maximum exceeded the actual training width. Use the observed 626-token width from the signed training release for both complementary view gathers, as 38186. 41162 new --pin 2530f30071cdc67d6649449ef5f0bb68a0417c939537675fe1ee31448946796a --sources cce1251f7933d9668e6e05bde8e3e7637833f6af3c1a04ef148bda03318e50c9. Profile budget unchanged.

### 2026-12-12 · 41163

21.21s profile 21.56 CPU-s 2.82 GiB RSS 2.14 anon, 16.54/22.87 GiB device. Warm epochs 1.542/2.056/2.055s, project 135.7s replay plus 16s setup, .044 CPU-h, 4.6 GiB worker RSS. Use 7 GiB host 25 GiB device 2 CPUs 191s, allowing for staging variation and file cache pressure.
