---
date: 2026-12-12
line: discovery
arm: retrieval-occupancy
status: completed
result: 41039 supplied TRAIN RR@25 on 18,038 owners. Duplex .60215 vs event .56559, conditional absence .56177, centered amplitude .59792 (−.00422 [−.00918,.00073] simultaneous).
topics: inverse, architecture, training-recipe, instrument-shift
code: scripts/discovery/retrieval_occupancy.py
scratch: data/tmp/discovery_retrieval_occupancy_20261212/
---

## 2026-12-12 · Is the recovered signal presence, absence or amplitude?

Records find ion frequency, conditional presence and explicit absence found earlier forward likelihood and [outside-scale](2026-12-11_v35_scale-mismatch.md) investigations, no analogous intervention in the full Structure inverse. [40887](2026-12-12_discovery_retrieval-amplitude.md) at matched width +.02801 for separate half-power pathway. [38364](2026-12-12_discovery_adaptive-grade.md) documented a negative additional recurrence-channel implementation. Test [acquisition-conditioned absence](../ideas/retrieval-occupancy.md) on exactly the 40887 signed 70,902 FIT owners. No supplemental roles or raw test evaluation.

First half native in all treatments. In the second half replace compressed square-root amplitude with binary occupancy (event), subtract the mean binary occupancy for the observable acquisition regime (absence), or keep the square-root amplitude and subtract its conditional mean (center). For binary use the fraction of FIT owners with each exact retained 65,536-vocabulary coordinate. For amplitude average normalized compressed amplitudes. Estimate these means inside the trainer only, with 128 global pseudo-owners per cell. The regime is the leading adduct token by vocabulary order and active coordinate depth in bands of 160. This is an observable proxy, not measured instrument identity. Precursor, adduct, CE and neutral losses remain in scope. Counts concern pooled tokens after ranking and truncation, not unbinned peaks. Shared input dropout across paths. Uncentered absence costs zero for an unseen token, fitted absence costs minus its expected evidence. Test whether that specificity adds value beyond the ease of learning a mean in the affine representation. No additional model parameters outside fitted mean buffers, 202,415,104 trainable. Keep 1,680 updates and exposure order. Predict event .591, absence .598 and center .606 vs Duplex .60215. Fixed physical joint .788, .790, .792 vs .79070.

Use 40887 controls, original formula-supplied catalogue 18,038 ranked queries, 446 misses, 5,003 rotation contacts and complement, all ordered energies signed before answer join. Primary RR@25, secondary first, expected 128 recall and direct native offset in unchanged 39981 geodesic_joint menus. All six treatment comparisons among Duplex and three new models with simultaneous family 95% intervals per endpoint. Structure reproduced as an additional baseline. Review representation before any production fit.

From 40849/55 CPU tests and plan via cpujob 2 CPUs 3 GiB 28s each .002 CPU-h and 1.2 GiB RSS vs imports .45 GiB/~2s. Full-role means by exact indexed reductions over 38,456,637 retained cells. Two-pass real profile without weights, 2 CPUs 5 GiB host 26 GiB device 48s, estimate .011 CPU-h 22–33 GPU-s, 3.3 GiB RSS vs 6s upload, 9s replay, .1 GiB means and 2.7 GiB RSS. Full forecast 127–155 GPU-s .047 CPU-h, 5 GiB worker RSS vs 108s replay + upload and 2.4 GB unique publication. Revise after profile. Issuance and grade separately scoped before queue.

### 2026-12-12 · 40996 final pin, 40998 tests, 41001 profile

Replaced Numba zip with indexed iteration after 40993 lint before profile. Plan 735875b23569c81de50a169dbcb3afb683feb049f90dff56372f3374a531a3c6, sources 6fa30b543d168774688e06ada4c179a0dbd2ae029f4946ef0f3acf6efe00f487. Three [fixture tests](../../tests/test_discovery_retrieval_occupancy.py) passed including conditional means, unseen regimes and negative evidence. 41001 profiled two passes in 19.90s including upload 6.68s, 19.90 CPU-s and 2.83 GiB RSS, 2.09 GiB anonymous. 15.63/21.04 GiB device allocated/reserved. 1.521/1.556/1.535s steady for 70 updates, giving 110.7s replay. Project 130–150 GPU-s including 7s upload and 2.46 GB publication, .041 CPU-h 5 GiB RSS and ~4.4 GiB anonymous. 2 CPUs, 7 GiB host, 24 GiB VRAM 183s cap allowing concurrency. 51,407 of 70,902 FIT in a single adduct/depth regime, so centering primarily tests a near-global mean.

### 2026-12-12 · Signed issue and outcome contract

Use [three-map release](../../scripts/discovery/retrieval_occupancy_issue.py) sharing one bit unpack per tile. 38460 and 40874 imply ~42s isolated or ~80s with concurrent training, plus 2.46 GB weight authentication, acquisition and 1.06 GB output. Profile three windows of 32 tiles and actual receiver, no tape. 2 CPUs 5 GiB host 10 GiB device 39s, .004 CPU-h and 10–20 GPU-s, 3.6 GiB mapped RSS, 1.5 GiB anonymous, floor 6s setup + 1.6s projection. Full .025 CPU-h 56–103 GPU-s, same RSS vs 42s projection plus setup and publication. Revise from profile. [Joint comparison](../../scripts/discovery/retrieval_occupancy_grade.py) authenticates 40874 and new tapes once each, fixes offset substitutions before label join, reproduces all four 40887 cuts for Structure and Duplex, then reports simultaneous max-|t| bands. cpujob 2 CPUs 3 GiB 31s .003 CPU-h 1.9 GiB RSS and 1.1 GiB anonymous vs ~8 CPU-s and 1.5 GiB RSS from 40887.

Review note: binary residuals scale by original row depth after subtracting each cell mean. Clean amplitude means are fitted before stochastic dropout while compressed training views include dropout and nonlinear rescaling. Neither is guaranteed to have conditional mean zero in training. Both interventions test encoding choices, not identifiability of missing peaks.

### 2026-12-12 · 41007 training and 41018 profile

[Fit](../../data/tmp/discovery_retrieval_occupancy_20261212/fit/fit.json) 225917e78211f5a631b73fd258acfbfaf90de2e43b847811a2f88deb07b101ca. 37.53/37.42/36.95s replay, 120.93s worker, 126.34 CPU-s controller scope and 4.09 GiB RSS/4.11 GiB anonymous. Full sample NLL .01132/.01027/.01448, training only. 41018 three windows .570/.578/.551s, 7.87 CPU-s 3.37 GiB RSS/1.26 anonymous, 7.44 GiB device reserved. Project 44.9s sweep plus 7s setup and 2s publication, 55–94 GPU-s plus contention ceiling per 40874, 2 CPUs 4 GiB host 9 GiB VRAM 117s.

### 2026-12-12: 41026 signed catalogue and 41039 outcomes

[Issued](../../data/tmp/discovery_retrieval_occupancy_20261212/issue/scores.json) 0fc09f91277de9e934f6a4bbfe6d62d757dd95e19e3f4334e7ef64ec52a12186. 76.49s sweep over 20,785,817 candidate representatives, 4.49s reads, 80.84 CPU-s, 3.41 GiB RSS and 1.30 GiB anonymous. [Grade](../../data/tmp/discovery_retrieval_occupancy_20261212/grade.json) 8745dcdf138185ca20a0ccdbc7e937e78e2fb5ba1167d1804d00bf91254acb99, 9.12 CPU-s, 1.60 GiB RSS and .92 GiB anonymous. Exact previous scores for both reference arms on all four slices. 95% paired family bands simultaneous over six contrasts per endpoint.

| Treatment | Native RR@25 | First | Expected recall@128 | Frozen joint RR@25 | Native difference from Duplex | Joint difference |
|---|---:|---:|---:|---:|---:|---:|
| Duplex | .602147 | .483729 | .935691 | .790701 | — | — |
| Event | .565595 | .445559 | .927209 | .784438 | −.03655 [−.04226,−.03085] | −.00626 [−.00961,−.00291] |
| Absence | .561767 | .444035 | .923772 | .785492 | −.04038 [−.04607,−.03469] | −.00521 [−.00869,−.00173] |
| Center | .597922 | .478933 | .935858 | .790985 | −.00422 [−.00918,.00073] | +.00028 [−.00278,.00334] |

Binary subtraction vs event −.00383 [−.00911,.00146]. On the 5,003 rotation contacts native changes from Duplex −.03766, −.03736 and −.00312. On 13,035 complement −.03613 [−.04260,−.02965], −.04154 [−.04843,−.03465], −.00465 [−.01030,.00100]. No promotion. Positive retained magnitudes add signal beyond binary presence in this design even though binary training loss is lower. This does not isolate missing molecular evidence under a calibrated peak detection model. The means have no candidate conditioning, a common cell dominates and truncation excludes weaker ions.
