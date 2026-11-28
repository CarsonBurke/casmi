---
date: 2026-11-28
line: specworld
arm: w1-c3-seed-distance
status: completed
result: "On the 220 historical W1 C3 misses, the nearest available admitted C3 and V4 analog union is within 6 changes for 60, beyond 6 for 142, unresolved for 18. Standalone V5 top16 already contains 107 truths; nearest V5 is within 6 for 55/113 remaining misses."
topics: generation, eval-protocol, architecture
scratch: data/tmp/specworld_w1_c3_seed_distance_20261128
---

## 2026-11-28: scope a seeded generator against historical W1 misses

Use the exact `cls=C3` and `loss=missing_ranked_key` intersection from the [ceiling audit](2026-11-28_lead_ceiling-audit.md). This gives 220 of 233 historical misses. The 13 other misses are C2 and the verified-truth omission cases are a separate status. The historical W1 labels are diagnostic only. Keep them out of generator training and threshold selection. NP500, z_np and H2 stay sealed.

Report the serving rank-one candidate and the oracle-nearest candidate from the available ranked source prefix separately for both C3 output and measured analogs. Report all 220 owners, keeping unqueried, uncovered, unsupported and unresolved owners visible. Validate physical query and normalized truth keys before the join. Measure as-drawn heavy-atom graph differences with element-preserving couplings, with one unit per inserted or deleted heavy atom, changed undirected bond label, changed hydrogen count and changed formal charge. Preserve separate components. Provide both feasible upper and certified lower bounds. Use up to six changes as the near decision threshold. Use the one-sided certificate counts to decide whether a majority is supported. Oracle minima are reach measurements, and retrospective nearest-seed selection contributes no serving ranking evidence.

The [fixed-point read](2026-11-28_specworld_gen-v4-fixed-point.md) used 12% synthetic training probability at each of doses three and four. The corruption routine first permits a two-edge switch at four. It deletes two true bonds and inserts two false bonds, preserving individual valences and keeping all four wrong labels visible. At doses through three the routine masks only positive bonds, so the model is given the missing edge positions. Among the 391 owners still masked at dose four, exact counts were 376 at dose three and 368 at dose four. Among the 377 owners switched at dose four, counts were 366 and 12. The switch stratum accounts for 354 of the 362 lost exact keys. The one-pass head corrected all four visible wrong labels, left other observed bonds and charges intact and emitted the exact key on nine of those 377 owners. At dose eight it did this for zero of 375 owners with eight wrong observed bonds. One dose-eight owner got the exact key without full integral-label recovery. The head has support for coupled four-label edits and rarely realizes them. [Locked prediction table](../../data/tmp/specworld_gen_v4_fixed_point_20261128/locked-read/locked-owners.parquet)

The primary analog source is the exact signed V4 graft archive's four physical donors for each of the 220 owners. The engine source is the exact archived S2-native K16 input ranked by the archived out-of-family Omni-only scorer before its placement action. Report both the acquisition-admitted and bypassed requests. The admitted subset estimates reach among available engine offers, with the remaining queries counted as unavailable. The standalone Writer V5 blind top-16 generation-score prefix covers all 220 owners and supplies a wider routing sensitivity. Preserve its existing truth-key coverage and report distance among owners whose whole prefix lacks an exact key. Its raw generation score and archive exposure are different from the audited replay. This read does not create new engine inference or imply the observed historical tapes qualify as training ancestry.

One admitted CPU job reads 5,386 source slots (880 V4 analogs, 986 eligible archived C3 candidates and 3,520 standalone Writer V5 candidates). The arithmetic floor is one physical drawing lookup per distinct spelling and one bound/witness per distinct pair. Read about 115 MiB of signed files for binding and reuse the shared drawn graph store. Run one deterministic coupling in each direction when bounds differ, and try five deterministic refinement rounds per direction only at the six-change boundary. Never classify a straddling interval as far. Predict 10–85 CPU-s, a 5 CPU-s floor, 1.4–3.2 GiB peak anon including cache lookup and no GPU. Admit three CPUs, 4.5 GiB host and a 125 s limit. Save signed pair and per-owner counts under the registered scratch path.

### 2026-11-28 · threshold certificate pass

Initial job 28696 read all 5,386 rows and measured 4,957 distinct physical pairs in 23.43 scoped CPU-s with .745 GiB peak anonymous memory. Its result left several intervals across the six-change threshold, including 20 standalone Writer V5 owners whose prefix has no exact key. During preparation, the Writer V5 producer's tie-break was confirmed to be stable archive order. Publish the final read using that producer order and the same archived sources. Run exact branch-and-bound with a ceiling of 30,000 nodes per distinct pair. Restrict this second solve to threshold straddlers that could change the rank-one or oracle-nearest classification. A witness certifies near even at the node ceiling. A finished search can certify far. Unfinished searches without a witness remain unresolved. The initial tape implies at most 191 extra candidate roles, before physical deduplication. The nominal node floor is one scan over the frontier and the search ceiling is about 5.73 million nodes. Including the warm repeat, predict 9–80 CPU-s, 0.8–1.8 GiB anonymous peak, 4 GiB host, two CPUs and a 100 s limit. No GPU or fit enters the distance read. [Initial report](../../data/tmp/specworld_w1_c3_seed_distance_20261128/base/report.json)

### 2026-11-28 · histogram and source decision

Job 28706 produced the [certified report](../../data/tmp/specworld_w1_c3_seed_distance_20261128/certified/report.json), SHA-256 `8b951abe9438220c2169ee30e8522e1248cc09391cacbc6ec93dae1e6965818f`. It linked 5,061 drawings through the shared drawn graph store, measured 4,957 distinct physical pairs and searched 183 distinct threshold pairs. Scoped CPU cost was 13.66 s. The admitted job took 22 s wall, with .710 GiB peak anonymous memory and 3.806 GiB inclusive scope peak. All candidate graphs had support.

The distance histogram bins feasible upper bounds under the as-drawn aromatic graph gauge. A value in a bin certifies reach by that distance. A row above six can still be unresolved if its certified lower bound is at most six.

| Archived source | Rank rule | 0 | 1–2 | 3–4 | 5–6 | 7–8 | 9–12 | 13–20 | 21+ | No offer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Acquisition-admitted C3 K16 | First before placement | 0 | 0 | 14 | 4 | 8 | 5 | 6 | 12 | 171 |
| Acquisition-admitted C3 K16 | Oracle nearest | 0 | 0 | 22 | 6 | 5 | 4 | 5 | 7 | 171 |
| V4 measured analog K4 | First | 0 | 0 | 9 | 14 | 18 | 20 | 49 | 110 | 0 |
| V4 measured analog K4 | Oracle nearest | 0 | 0 | 12 | 22 | 20 | 30 | 51 | 85 | 0 |
| Standalone Writer V5 K16 | First | 48 | 0 | 39 | 15 | 17 | 25 | 14 | 62 | 0 |
| Standalone Writer V5 K16 | Oracle nearest | 104 | 0 | 48 | 10 | 9 | 14 | 13 | 22 | 0 |

The admitted C3 archive covers 49/220 queries. For the oracle nearest of those 49, 28 are certified within six, 16 are certified beyond six and five are unresolved. Its median interval is [3, 6]. Rank one has 18 near, 20 far and 11 unresolved. The other 171 comprise 153 unrequested cases and 18 acquisition-bypassed cases. The bypassed slates contain eight existing exact keys and contribute zero offers in the admitted read. The admitted K16 input precedes the final placement action, so these counts give available archive reach before skips or truncation.

The V4 analog oracle has 34 near, 171 far and 15 unresolved, with median interval [12, 17]. The admitted-engine-plus-V4-analog union has 60/220 near, 142/220 far and 18/220 unresolved. This uses a `qid` join of the two nearest-source rows. Either near witness certifies the union near. Certifying it far requires every available source to be far. The resulting six-change reach is bounded between 60 and 78 of 220 across these archive inputs. Coverage and selection still matter for the repairable minority.

The wider standalone Writer V5 archive already contains 107/220 exact metric keys at K16, including 93 from the 153 unrequested queries. It contains three exact-key owners whose best as-drawn graph distance is positive. Among the 113 with no exact key anywhere in the prefix, only 16 have a rank-one candidate certified within six. Oracle nearest in the same prefix gives 55 near, 41 far and 17 unresolved, with median interval [4, 8]. Combining all three sources on these 113 gives 60 near, 38 far and 15 unresolved. This wider oracle depends on candidate acquisition and retrospective selection. Its historical exposure and differing source rank prevent a V4 deployment or training claim.

The admitted sources leave a certified far majority on the historical W1 frontier. The broader standalone archive exposes a distinct routing and candidate-selection opportunity. These results support de novo reach for the broad uncovered cohort and leave repair as a smaller conditional lane. No combined bridge fit was started. The historical 220 owners remain diagnostic, and no currently qualified deployed C3 fit tape supplies analogous clean seeds. H2 stayed sealed.
