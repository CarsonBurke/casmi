---
date: 2026-12-11
line: v33
arm: reference-reuse
status: completed
topics: speed, library-matching, retrieval-recall, kaggle-serving
result: "Paired CPU ABBA on 96 masked fold-1 owners, warm joint reference and template retrieval 3.11× faster with all 1,536 ordered rows exact. Eight fallback-order checks preserved 4,300 candidate rows and 384 guided proposals. No model scoring."
---

## 2026-12-11: reference-reuse (v33)

### 2026-12-11 · Prediction and boundaries

[Stage-key reuse](2026-12-11_v33_stage-key-reuse.md) reduced masked database assembly to .225 wall s/query on 16 training owners. The [earlier 40-query serving report](../../data/tmp/v33_joint_stage_20261211/gate2_fast/comp_test_e2e/report.json) attributes 4.213 s to initial library reference retrieval, 5.762 s to templates and 5.022 s to Pass-2 generation. The [template probe](2026-12-11_v33_t245-af3-template-probe.md) uses a pure-similarity selector distinct from the quota-based retrieval references. Preserve both. Both branches prepare the same scans, traverse the same inverted indexes and score strongly overlapping references. A shared search could eliminate repeated work while retaining different tied prefilter cutoffs, scores and ordering. Predict over 1.45× speedup on their combined retrieval excluding sketch loading and copy checks, exact agreement in all outputs.

Use only [training slates](2026-12-11_v33_training-slates.md) 36135, all 96 training owners in fixed order with all raw reference scans and all 30,519 global exclusions, one Numba thread. No model scoring, fitting, validation, leaderboard inference, GPU, persistent artifacts or new stores. First time components on 08163b4a8, warming once outside timing. Predict entropy matching plus inverted-index traversals take the majority. Cost floor ~8 CPU-s for one pair of searches per owner and loading. Estimate 15–43 CPU-s (.012 CPU-h), 3 GiB RSS, ~1 GiB anon for runtime and library arrays, 5G cap with 2 CPUs and 89s via cpujob.

Then compare A (08163b4a8) and B in ABBA order per 32 consecutive owners. Require identical ordered fields including route and float scores before making a throughput claim. Verify exact ordered downstream candidates including guided proposals on fixed positions 6,18,…,90, using the global catalogue masks and CPU default reference candidate ordering without learned logits. Include tie, polarity, visibility, duplicate-scan, copy filter and no-hit fixtures. Cost floor ~30 CPU-s for paired searches and masked candidate construction. Expect 55–132 CPU-s (.037 CPU-h), 4.5 GiB RSS, ~1.5 GiB minimum runtime and arrays, 7G and 2 CPUs for 214s. Synthetic tests via cpujob, 3G and 2 CPUs for 77s, ~8–32 CPU-s including JIT with ~1 GiB runtime and a ~4 CPU-s import floor. Record startup separately. No 992-owner or test set reads.

### 2026-12-11 · Component profile

36284 used 13.78 CPU-s, 2.78 GiB RSS, .81 GB anon on 96 masked training owners (215 scans, including three owners with five scans on the uncapped library path). Warm-ups 2.907 and .009 s. Warm query-only combined 5.965 s, substantially below the earlier deployment per-owner observation including cold start, different scan counts, load and sketch reads. Entropy took 59%, selection another 21%. Pool the two routes per scan, avoiding the unused full entropy calculation for analogs and retaining separate top-k calls. Keep the planned comparison and limits.

| Wall seconds | All | Full/fragment | Loss | Index | Selection | Ordered hash prefix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Quota | 3.593 | 1.535 | .253 | .298 | 1.197 | ce172aff161cdba0 |
| Pure | 2.372 | 1.486 | .252 | .230 | .080 | 5fa2a5fb6ac8119c |

### 2026-12-11 · Shared entropy result and next comparison

36315 passed 101 synthetic tests, .65 GB peak anon. 36320 used 51.96 CPU-s, 3.25 GiB RSS, 1.17 GB anon and 6.27 GB including file pages. A and B warmups 5.09 and 2.25 s. Across two passes each the original 16.528 s wall and 15.673 CPU-s fell to 13.810 wall and 13.717 CPU-s (1.20× wall, 1.14× CPU). Below prediction. Exact ordered SHA256 digests matched 36284 for all 768 quota rows (391 analog) and 768 pure rows (713 analog) on every comparison. The eight fixed owner checks retained 4,300 ordered candidate rows and 384 guided proposals exactly, hash prefix d329044f4226997a including all candidate fields and seen keys. These CPU checks use the guided retrieval fallback ordering by s_ret and key, no Pass-1 logits. They cannot establish neural throughput or ranking quality.

A full-length argpartition still touches 1.33M elements per scan, including zero rows. Test a positive-only partition with exact dense fallback if a tied boundary can change membership or a tied final analog score can make insertion order observable. A tie after combining scores from different scans can expose the original prefilter order even if no individual scan had ties. Keep the same A, fixed masked queries, ABBA timing, checks and resource caps as above. Predict at least 1.65× versus A. Also profile the resulting B under the same warming and 96-query protocol as 36284, estimate 8–19 CPU-s and ~3 GiB RSS against ~6 CPU-s and 1 GiB runtime floor, 5G and 2 CPUs for 49s.

### 2026-12-11 · Sparse selection with exact tie recovery

36345 passed 103 CPU tests, .65 GB anon. 36347 ran [profile_references.py](../../scripts/v33/profile_references.py) via cpujob with the main root argument. Both arms used one Reflib instance, the two original selectors from git 08163b4a8 in A, common low-level kernels and stores in both. Startup on the first query (5.497 s A and 2.404 s B) is excluded. Those measurements share cold compilation and do not estimate individual startup cost. Each entry below gives seconds for 32 owners.

| Starting owner | A | B | B | A | Matched ordered SHA256 prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 3.816 | .969 | .958 | 2.974 | 9bdfcc927cae5510 |
| 32 | 3.436 | .991 | 1.087 | 3.016 | 3d3e99c6e372298f |
| 64 | 2.466 | .907 | .743 | 1.879 | 05438e56195dce5d |

Pooled 17.586 → 5.655 wall s (3.11×), 16.833 → 5.631 CPU-s (2.99×). Ordered hashes for both 768-row selectors and the separate eight-owner guided comparison matched prior observations. All 30,519 global reference exclusions remained absent. Total 45.63 CPU-s, 3.70 GiB RSS, 1.16 GB anon and 6.65 GB including file pages. At this mix and host load the conditional 6,810-owner saving is ~423 wall s or ~397 CPU-s. Across the three paired chunks the wall speed ratio varied from 2.63× to 3.52×. The CPU-only guided comparison reads masked DB, curated and library inputs and generates real products. It uses the fallback seed order without learned scoring and disables ADM. It tests propagation of the retrieval change without establishing accuracy or end-to-end model time.

36353 ran the combined component profile (7.92 CPU-s, 2.66 GiB RSS, .80 GB anon). With warm imports and kernels the search took 2.842 wall s, including .967 for C1, .743 for analog scoring, .245 for index lookup and .419 for partitions. The 472 index calls include 42 over the two per scan minimum for dense order recovery. Quota insertion ties can become visible only after a later scan improves one score. Store tiny per-scan weight and bin arrays and reconstruct the corresponding dense order on demand. Pure templates keep the original positive-only partition and final spec-id tie rule. No persistent cache. The served stage-one reference timer now includes shared retrieval work previously charged to templates.

Final fixture checks under the same synthetic budget will cover boolean and invalid masks and a combinatorial check against stable dense ordering. Retain the integer-mask branch and both exact tie fallbacks. No new timing or model claim.

### 2026-12-11 · Final fixture checks

36369 passed all 105 tests across test_v33_reference_reuse, test_reflib_v2, test_v33_masked_catalogue, test_v33_masked_runner and test_v33_serve_slates. Peak .65 GB anon. Coverage includes 400 stable quota comparisons across 100 tied multi-scan fixtures, incompatible tied prefilter choices, copy and polarity filtering, opposite centroiding directions and unobservable output ties. Final post-timing edits retain boolean and negative-row quota masks and reject invalid rows even on fragment-free inputs. They also reuse the score array directly for identical prefilters, removing a small concatenation.
