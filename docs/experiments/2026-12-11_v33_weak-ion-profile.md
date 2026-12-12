---
date: 2026-12-11
line: v33
arm: weak-ion-profile
status: completed
topics: architecture, forward-model, speed
result: Eight K128 training questions, 0/486 weak winners at equal fill for both alternative selectors. At cap 64 both gained 24 weak bins in one underfilled question. Another question lost 66 measured peaks to its quota. Warm discovery cost 1.83 vs 14.43 vs 38.34 ms per question.
---

## 2026-12-11 · Weak predicted ions and the fixed occupancy budget

[Weak-ion discovery](2026-12-11_v33_weak-ion-discovery.md) recovered diffuse synthetic bins but no weak winners on a skew control. [Weak-ion locality](2026-11-28_ideate-reach_weak-ion-locality.md) examined a different observed tail. Measure both axes on the [live K128 roster](2026-12-11_v33_live-scoring.md). A measured peak excluded by the observed quota is still vetoed as an absence. Lowering an absence floor alone cannot recover that observation. Distinguish these cases explicitly. Inventory raw and packed measurements, selected observations, and forecast bins after mass/window and measurement veto, normalized log p > −6 lane filter, .02 aggregate floor and global top 64. Separately count bins that would clear .02 using all lanes. Predict a nonzero population of weak measured peaks outside the observed quota, >10% of all-positive winners below .02 in at least one bag and complete disappearance of such gains in at least one saturated legacy bag. Estimate the cost of admitting that evidence.

Use fold-1 training shard 0, positions 0, 2, 4, 5, 8, 9, 11, 13, first eight rows under the existing cost bounds in scripts.v33.profile_live. Keep all 128 candidates, formulas and up to four scans. One shared BF16 Forward calculation per bag with final trained [35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) EMA (last.pt SHA-256 4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c). This checkpoint failed its gates. Training inputs only, no scoring of identities, quality, generalization or leaderboard inference. The choice of the head affects which bins win. Compare legacy discovery, all-positive intensities and learned occupancy range at the same 64-column cap plus the same count as legacy where its cap is underfilled. Reuse the positive pool across the last two. Time aggregation and selection separately, synchronize GPU operations and report scratch and payload costs. Do not sum component speedups. Verify matches at the live scoring tolerance for both retained absences and every packed observation. Count unmatched, suppressed, weak-to-strong changes, raw veto conflicts and repeated sets of contributing lane IDs. Also report supported weak observed peaks with no selected slot using the absent-edge tolerance. Repetition of a support set alone does not prove redundancy of acquisition context.

CPU fixtures only using synthetic tensors plus a small stored-test molecule set, one torch import and a few miniature calls. Predict 4–14 CPU-s vs 2 CPU-s floor, 1.2 GiB RSS vs .6 GiB runtime. Use cpujob 3G, 2 CPUs, 49s limit. Hardware diagnostic via mlq from a pinned tree, 2 CPUs 5G host, 8 GiB GPU and priority 2 with 93s cap. 8 Forward calls, no ranking network or gradient. At most 196,608 padded pairs per bag with 64-channel mass joins. Forward floor ~.32 GPU-s excluding CUDA setup, compact aggregation and three selection passes. Project 12–42 GPU lease seconds, .012 CPU-h, 2–3 GiB resident and ≤4 GiB VRAM based on 36149 and 36425. Minimum one mapped shard, weights and runtime ~1.2 GiB and ~1 GiB VRAM. All-positive sorting and occupancy selection likely add >10 ms per bag. Keep aggregate stdout alone. No reserved reads, fitting or persistent predictions.

### 2026-12-11 · Real training coverage and cost

36491 passed 25 [profile](../../tests/test_v33_profile_weak_ions.py) and selector tests, 5.02 CPU-s, 580 MiB resident. 36519 ran [the profile](../../scripts/v33/profile_weak_ions.py) at 3b478c08b on the registered eight training bags, 16 scans. All 35,941 positive scan bins were in range. Packed measurements vetoed 864 bins and raw-only measurements vetoed another 1,607. Of the remaining 33,470, 31,038 had max intensity below .02 even with all lanes. 47 would clear .02 only with the excluded lanes. 2,385 passed legacy thresholds. 27,263 of the 33,470 had no legacy lane at all.

| Selection | Slots | Shared with legacy | Weak at selection | Recovered by lane sums ≥.02 | Still weak after rematch | Repeated support |
|---|---:|---:|---:|---:|---:|---:|
| Legacy | 486 | 486 | 0 | 0 | 0 | 2 |
| All positive by intensity | 512 | 484 | 24 | 2 | 20 | 2 |
| Learned occupancy range | 512 | 368 | 24 | 2 | 20 | 1 |
| All positive by intensity, legacy fill | 486 | 483 | 0 | 1 | 0 | 2 |
| Learned occupancy range, legacy fill | 486 | 366 | 0 | 2 | 0 | 1 |

Only question 9 had room at the current cap (38/64). Both selectors filled 24 slots there with weak bins and two with recovered strong ones. Four weak bins crossed .02 at the wider scoring tolerance. The other seven questions had no weak winners. No selected absence had missing or flat rematch support or the suppression flag. Learned selection displaced 120/486 columns at matched count without bringing in any weak ones. These observations give no evidence for an accuracy change.

The 2,322 raw peaks yielded 341 packed measurements. The observed quota exposed 275, including 217 strong, 43 weak and 15 unsupported at the absent matcher tolerance. All 66 beyond quota (55 strong and 11 weak) came from question 13, which had three scans. Those measurements cannot enter through absence selection. Strong here means at least one of the 128 candidates predicts ≥.02, regardless of identity.

36519 took 17.11s, 11.11 CPU-s, 2.84 GiB process peak RSS, 2.21 GiB anonymous, 1.99 GiB peak CUDA allocation. gpulog sampled 2.5 GiB and 32–67 W over two short intervals including CPU startup. First physical pass 3372 ms. Excluding the first question, the seven remaining shared physical passes averaged 43.19 ms. Mean synchronized binning plus selection was 1.83 ms legacy, 14.43 ms all-positive intensity and 38.34 ms learned occupancy. The corresponding medians were 1.62, 11.59 and 32.62 ms. The two new arms share their binning cost in this profile. Cumulative retained array payload rose from 1,265,408 to 17,260,648 bytes. Single ordered pass, no throughput claim. Retain legacy defaults. Investigate observed coverage independently. The roster was bounded by memory and comes from training. No extrapolation to the panel or board.
