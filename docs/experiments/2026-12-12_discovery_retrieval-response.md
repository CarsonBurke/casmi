---
date: 2026-12-12
line: discovery
arm: retrieval-response
status: completed
result: "41083 supplied TRAIN 18,038 RR@25 Duplex .60215 vs global .58572, physical .56750, conditional .56514. All simultaneous intervals negative."
topics: inverse, architecture, training-recipe, instrument-shift
code: scripts/discovery/retrieval_response.py
scratch: data/tmp/discovery_retrieval_response_20261212/
---

## 2026-12-12: Learn the response to weak evidence from molecular comparisons

Records find learned amplitude, learnable power, learned exponent and power transform recovered [40887](2026-12-12_discovery_retrieval-amplitude.md), separate amplitude pathways +.02801 [.02291,.03312] over width alone. The [orbit](2026-12-12_discovery_path-orbit.md) exponent concerns physical event counts. Found no analogous learned intensity map in this inverse. [38468](2026-12-12_discovery_mass-grade.md) precise fragment-grid replacement lost .00837. [40984/83](2026-12-12_discovery_duplex-regate.md) support retaining the separate pathways on production product order. Test [response curves](../ideas/retrieval-response.md) initialized to the two Duplex powers, keep its 202,415,104 core parameters and 1,680 update schedule. No amplitude fitting from other roles or answer joins.

For both response pathways apply a multiplicative correction exp(4*tanh(y)) to each power, retaining its row norm. Piecewise linear log2-amplitude interpolation of y at nine knots −16,−14,…,0, constant extrapolation. Allow nonmonotonic amplitude response. Global learns just two nine-knot corrections. Physical learns separate functions for each of the eight fixed observation channels. Conditional further allows linear modulation of y by clipped log2(n_eff / 64) / 3 where n_eff = sum(w)^2 / sum(w^2) over positive observed amplitudes, including common training dropout. Preserve zeros and recover Duplex at zero knots. Predict .605, .609 and .613 standalone vs .60215, .791/.792/.794 fixed joint vs .79070. Verify learned weights and inspect functional response before interpretation. Amplitude is pooled frozen token weight after per-scan and owner normalization, not detector intensity. This is an intervention on likelihood geometry.

Repeat the [occupancy protocol](2026-12-12_discovery_retrieval-occupancy.md) against 40887 on exactly 70,902 FIT and 18,038 held TRAIN owners with supplied formula, signed issue before answer join, Structure and Duplex verified on all four cuts, catalogue RR@25 primary, expected recall@128 and frozen physical offset secondary. Keep 446 misses and all 5,003 training-negative contacts, report complement. Six pairwise simultaneous family-bootstrap intervals per endpoint. No new roles, no production claims.

Costs from 41001/07. Fixtures and plan each cpujob 2 CPUs 3 GiB 28s ~.002 CPU-h and 1 GiB RSS vs 2s imports and .45 GiB. Two passes of all three models gpuscope 2 CPUs 5 GiB host 26 GiB VRAM 53s, ~21–34 GPU-s .011 CPU-h 3.1 GiB RSS, floor 6s load plus 10s replay, one additional 275 GFLOP contraction per step for differentiable input, 16–18 GiB device allocations. Full projected 142–176 GPU-s .05 CPU-h 4.5 GiB worker RSS vs 110.7s base replay plus coverage gradient and 2.43 GB signed publication. Revise after profile. Issue and grade costs to follow.

### 2026-12-12: 41036 plan, 41040 fixtures and 41041 profile

Plan c199f1f653e08b1c97603e435613996288f298389766418e7b3bef0e597629cf, sources 019d257329db2aff37982d70bffebc0cd7ebf5ba31c9fbdea9887d656fe9c485. Two [fixtures](../../tests/test_discovery_retrieval_response.py) passed, preserving Duplex signal and mass gradient at initialization, depth-conditioned update orientation, interpolation and zeros. 41041 elapsed 18.65s, upload 4.33s, 19.12 CPU-s, 2.79 GiB RSS and 2.04 GiB sampled anonymous, 15.88 GiB device allocated, 21.75 reserved. 1.666/1.682/1.647s steady per 70 updates, project 119.9s replay plus 4s upload, imports and 2.43 GB output. Full 134–154 GPU-s .041 CPU-h 4.4 GiB RSS, ~4.2 anonymous from 41007. Submit 7 GiB host 24 GiB VRAM 2 CPUs 189s allowing contention. Inspect signed knot values with cpujob 2 CPUs 3 GiB 22s ~.002 CPU-h and .7 GiB RSS vs 2s import, 2.43 GB authentication via mmap .45 GiB imports.

### 2026-12-12: Scope of issue, joint grade and curve analysis

[Curve summary](../../scripts/discovery/retrieval_response_shapes.py) on signed state reports effective local slopes of the amplitude response in log space at n_eff 8, 64 and 512 for conditional, plus the ratio of learned gains between input weights 1/1024 and 1/4. This removes a common multiplicative factor, no inference about per-channel information content or predictions after the learned mass matrix.

Use same signed [issue](../../scripts/discovery/retrieval_response_issue.py) and [grade](../../scripts/discovery/retrieval_occupancy_grade.py) paths as 41018/26/39, projection changed only in query construction. Profile 2 CPUs 4 GiB host 10 GiB device 31s ~.003 CPU-h 10–16 GPU-s and 3.5 GiB mapped RSS/1.4 anonymous vs 6s auth and load, 1.7s projection. Full reference ~45s sweep, 7s setup and 2s write, ~55–100 GPU-s .025 CPU-h same RSS. Revise from profile. Grade cpujob 2 CPUs 3 GiB 31s .003 CPU-h 1.7 GiB RSS, 1 GiB anonymous vs ~9 CPU-s and 1.60 GiB RSS for exact equivalent.

### 2026-12-12: 41049 fitting, 41058 profile and 41059 responses

[Fit](../../data/tmp/discovery_retrieval_response_20261212/fit/fit.json) 9c92c2817b5cb18caa64472ef96a9812fc68e2a31210a3efaae64071eaf56d6f. 40.62/39.53/39.69s replay, 129.20s worker, 134.49 CPU-s and 4.15 GiB RSS/4.05 anonymous. Sampled NLL .01184/.01056/.01060. [Curves](../../data/tmp/discovery_retrieval_response_20261212/curves.json) 2744088d64acd7bb3fbba7404572048434cc22ca072aa4545ac6ca806cef4998 2.29 CPU-s, .78 GiB mapped RSS. Global gain ratios at weight 1/1024 vs 1/4 of .305 and 7.12, physical fine m/z .187 and 21.97, losses .120 and 12.86. At n_eff 8 → 512 conditional m/z .370 → .116 and 14.36 → 24.55. The dynamic range of the two channels thus separates still further. The nominal half-power pathway even assigns a larger coefficient to the lower fine m/z weight in the physical variant (21.97/16). Common gains cancel, learned weights can absorb channel scales, dropout shifts actual training exposure. No performance implication by itself. 41058 6.69 CPU-s, 3.38 GiB mapped RSS, 7.41 GiB device reserved, three blocks .586/.583/.556s. Full 2 CPUs 4 GiB host 9 GiB VRAM 116s ceiling from 41026 .025 CPU-h, 55–95 GPU-s.

Additional diagnostic following the weak public Scalar result. After the preregistered read, repeat the same frozen projections comparing Structure, Duplex and new responses on sparse support defined a priori by ≤320 retained tokens, and separately low effective support n_eff ≤32. Report subset without rotation contact as well as full. Treat as measurements of support on TRAIN only, not natural product membership. Expect Duplex advantage over Structure to shrink below +.015 in low support. Use a separate process with frozen menu substitutions and score offsets. 2 CPUs 4 GiB host 36s .004 CPU-h 2.1 GiB mapped RSS 1.2 anonymous, floor ~9 CPU-s standard read plus sparse role authentication and 1.6 GiB RSS.

### 2026-12-12: 41065 issue, 41083 aggregate and 41084 support

[Issue](../../data/tmp/discovery_retrieval_response_20261212/issue/scores.json) 5cd178afdd8741f283f3af17bd65e28885a678b6ebb51a0b3fcef5aa82cc256d, 55.08 CPU-s, 3.39 GiB mapped RSS and 1.27 anonymous. [Grade](../../data/tmp/discovery_retrieval_response_20261212/grade.json) 9f0dd91d6a68b35fdca41767413fae82f61d1b750ca5ecfc03eddd85fa99cbbd, 9.28 CPU-s 1.66 GiB RSS/.97 anonymous. [Support](../../data/tmp/discovery_retrieval_response_20261212/support.json) 256404c89e1eba6a4f6a22d1e039a4f46becec8ebb8654a72f7542dd9ebd8dd2, 9.50 CPU-s 1.78 RSS/1.18 anonymous. Supplied formula TRAIN 18,038 including 446 misses.

| Arm | Native | Paired native change vs Duplex, simultaneous 95% | Fixed joint | Sparse 1,721 | Sparse no negative contact 1,265 | Effective ≤32, 449 |
|---|---:|---:|---:|---:|---:|---:|
| Duplex | .602147 | — | .790701 | .35733 | .34684 | .30904 |
| Global | .585720 | −.01643 [−.02149,−.01136] | .788914 | .33745 | .32750 | .29839 |
| Physical | .567502 | −.03464 [−.03993,−.02936] | .786002 | .32403 | .31559 | .27910 |
| Conditional | .565136 | −.03701 [−.04239,−.03163] | .784533 | .32344 | .31621 | .26381 |

Structure sparse controls .34858/.33648/.28274. Learned response under the existing objective lost transfer even on sparse measurements. Elevated near-threshold response may matter, but these comparisons do not isolate that effect.
