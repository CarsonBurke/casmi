---
date: 2026-12-11
line: v33
arm: augment-acquisitions
status: completed
topics: training-recipe, shortcut-leakage, kaggle-serving
result: "3,951 extra measured recordings on 6,689 eligible fold-1 owners. Multi-scan 64.49% → 80.39%, multi-precursor 9.33% → 27.00%. 121/6,810 conservatively excluded from fitting. No model score."
---

## 2026-12-11: augment-acquisitions (v33)

### 2026-12-11 · Prediction before counting

[Training slates](2026-12-11_v33_training-slates.md) held 6,810 training owners, with 4,370 multi-scan and 636 showing precursor span >0.05 Da after the serving cap. The original builder sampled a requested size and an optional second adduct, with no backfill from other adducts. [Optimum §1.1](../optimum_v2_advisor.md) finds that a stepped scan can repeat information already present in the single-energy scans. [Forward v5](2026-11-29_forward-v5_physics-v3.md) reports a separate stepped-CE regime. [Duplicate audit](../../data/tmp/dup_scan_audit_20261209/summary.md) finds that distinct identifiers also can repeat exposures.

For [measured co-acquisitions](../ideas/measured-coacquisitions.md), enumerate the available recordings for exactly those owners in library_open_v2, including the clean epoch used to fit the frozen Forward seed. Check the bound external extension for matching independent OOF measurements. Preserve owner and acquisition provenance, the original control and the global catalogue mask. No held query scans, ranks or answers, no score. Compare raw supply with clean high-resolution, contradictory-free, in-epoch measurements, corroborate skeleton OOF membership and verify source scan IDs against the control. Predict over 5,000 owners with multiple clean records but fewer than the 5,874 needed for 86.25%. Predict at least 1,200 owners with multiple precursor masses, possibly fewer than the 1,839 needed for 27%. Scope these numbers to available measured recordings. Multiple records do not yet establish independent evidence.

Use scripts.v33.augment_acquisitions census under cpujob. Estimate 12–32 CPU-s (~.009 CPU-h) and 2.5–4 GiB RSS, one owner/metadata pass and canonical skeleton lookup as in 36035 (~6 CPU-s minimum). The mmap pages account for most of the difference from ~.8 GiB working floor. 6G cap, 2 CPUs, 90s, 0 GPU. Synthetic provenance, copy, stepping and matched-control tests separately under cpujob, 3G and 2 CPUs, 64s. Estimate 8–20 CPU-s, ~1 GiB RSS, ~4 CPU-s imports floor. Any real extension will be separately registered before issue.

### 2026-12-11 · Availability and alias audit prediction

36152 [census](../../data/tmp/v33_augment_acquisitions_20261211/census.json) finds 71,585 total library records for all 6,810 owners. At most 5,770 owners have multiple scans (84.7%). The clean epoch holds 62,850 source records, including all 15,322 controls. 5,580 have multiple scans. Restricting to single unit-charge carriers within 20 ppm gives 5,560 multi-scan and 2,774 multi-precursor. The seven measured test adducts give 5,486 and 2,642. Of the 1,692 with any eligible timsTOF record, 1,656 have multiple scans and 625 multiple precursor masses. The external extension has 29 alias matches including 28 by exact metric key. Even if each provided one new multi-scan owner, overall support would remain below the target. 5.02 CPU-s, 2.75 GiB RSS, .60 GB anon.

Three training aliases intersect actual Forward fit aliases after the primary fold check. Count exposure among all and retained training owners, including the external pool. Check the pinned Spec2FP initializer and owner source metadata. Predict at most three retained owners at risk and zero primary key collisions. No evaluation owners, model responses or rankings. Expect 8–20 CPU-s from 36001, 2.9 GiB RSS, ~7 CPU-s minimum for reconstructing the fitted positives and streamed retained training IDs, ~.8 GiB working floor plus mmap. Cap 6G, 2 CPUs, 60s, no GPU.

### 2026-12-11 · Exposure and construction predictions

36155 [train-only overlap check](../../data/tmp/v33_augment_acquisitions_20261211/oof.json), 6.78 CPU-s, 2.73 GiB RSS, .60 GB peak anon. Three alias hits span two primary keys, one retained and one outside the previous ranker training roster. No base primary-to-primary collisions. A retained training key appeared under a fitted library owner's alias. The other key appears in the external positives. Thus the previous 5,355 are primary-fold-disjoint but one is exposed under a second spelling. Both locked arms share this training exposure. This read says nothing about held performance.

Reconstruct primary and alternate-name membership for both positive pools. For safety quarantine the union of (i) Forward alias collisions, (ii) owner aliases assigned to any other skeleton fold, (iii) real and distillation aliases of Spec2FP positives in another fold. Check the retriever's resumed fit metadata and exact fold counts. GeMS pseudo-labels cannot supply measured training data. Account for cross-fold alternative GeMS keys using the full pool as an upper bound. Keep the entire source ledger, with quarantine applied identically to both arms before training. Project 2–200 affected owners. Predict the seven observed test adducts can supply at least 27% multi-precursor after copy removal within a common instrument domain, with at least 4,900 multi-scan owners. Distinguish energy metadata repeats, stepped mixtures with all their single-energy components present, and spectral copies. No rank or score.

Use a fixed acquisition plan over actual high-resolution records with a clean provenance path to library_open_v2 and exact-key external scans only when their raw and canonical spellings are eligible. Keep every control observation. Maximize coverage of previously single-scan owners, prefer same library and require same instrument domain as an existing record. Choose alternate observed adducts with precursor spans above .05 Da for enough owners to match 27% on training-eligible bags if feasible. Move a real alternate acquisition into the first four inputs when required. Prefer matching the test's size distribution after four-scan packing. No spectrum reconstruction, aliases as sole ownership evidence or truth-adjusted masses. Compute reference exclusions incrementally by the production adduct-aware copy rule over every new recording. Apply their union to both arms.

For the owner guard, forecast 8–21 CPU-s vs ~6 CPU-s floor for the registered owner projection and Spec2FP identity tables, 3 GiB RSS including mapped skeleton arrays, ~1 GiB working floor. 6G, 2 CPUs, 72s. For the independent-rescan plan, ~30–105 CPU-s with one streaming peak read over existing owner rows and copy comparisons against the actual query, analytic floor 10 CPU-s. Expected 3–5 GiB RSS including mapped peaks, ~1 GiB resident working floor, 7G cap and 2 CPUs, 218s. Each 0 GPU. Use data/tmp/v33_augment_acquisitions_20261211. A final global copy-mask pass will be costed using the number of selected recordings.

### 2026-12-11 · Guard and raw materialization prediction

36163 revealed that the retriever restarts its step counter at each continuation. The final step-10,000 file resumes step 20,000 of a previous fit. 36167 checked each link's step budget, matching OOF metadata, both retriever pool counts and the explicit Forward membership. [Guard](../../data/tmp/v33_augment_acquisitions_20261211/quarantine.json) SHA-256 61a05afa…6582. 57 owners intersect names in positive training pools, with overlap between sources. Forward 2, Spec2FP real 1, distillation 56. This establishes eligibility for sampling. The more conservative exclusion adds possible GeMS matches (3 before filtering) and every owner for whom another declared spelling hashes outside fold 1 (120), giving 121 of 6,810 in total. Fit only 6,689. The GeMS check uses the raw top proposal and stored alternate identities as a superset before the GeMS training filters. This does not audit decoys, pretrained proposal models or latent aliases absent from the metadata. 11.09 CPU-s, 2.73 GiB RSS, .57 GB anon.

36181 [metadata projection](../../data/tmp/v33_augment_acquisitions_20261211/allocation.json) 11.37 CPU-s, 1.59 GiB RSS, .56 GB anon. In 6,689 training-eligible owners predict 5,377 multi-scan, 1,807 multi-precursor (+1 over requested) after adding 3,951 recordings including 4 external. Inspect the extra multi-precursor. Original 4,314 and 624 respectively. The initial design preserves 375 stepped recordings with every energy represented among the single-energy records of the same adduct and instrument domain. Production copy filtering removed 973 candidate recordings against the owner's existing acquisitions. Recheck all ID bindings and compatibility after production sanitization, all raw controls and the physical acquisition ordinals.

Run the independent materialization check and production packing under cpujob. Reconstruct selected observations directly from their measured source arrays, require source agreement and retain only allocation, aggregate readbacks and final raw inputs. Estimate 10–32 CPU-s for ~19k scans, ~5 CPU-s load/selection floor, 2.5 GiB RSS with mmap vs ~.8 GiB working floor. 6G cap, two CPUs, 78s, no GPU. For the 3,951 additions, the incremental reference union should cover >30,519 spectra. Predict 170–226 remaining C1 owners with a canonical reference. 36059 was 359.70 CPU-s including catalogue indexing. Estimate 22–104 CPU-s (~.03 CPU-h) for these additional copy searches vs ~10 CPU-s minimum, ~4 GiB RSS inc. mmap vs ~1 GiB anon floor. 7G, two CPUs, 207s, zero GPU.

### 2026-12-11 · Source conflict, revised acquisition QC

36189 reconstructed all original raw measurements exactly and reproduced the packed size counts in 9.87 CPU-s, 1.84 GiB RSS and .79 GB anon. The extra multi-precursor appeared on an Orbitrap bag with four [M−H]− records at 351.218, 351.218, 351.2177, 356.2491 Da. The two precursor groups are incompatible with a single nominal chemical formula. The initial QC checked each measured mass against the library's stored exact mass. The original builder used formula mass. This difference can admit a different isotopic composition. Withdraw the [initial assignment](../../data/tmp/v33_augment_acquisitions_20261211/allocation.json) and [first readback](../../data/tmp/v33_augment_acquisitions_20261211/measured.json). Keep the aggregate logs only.

In addition to the initial checks, recompute the training pool's 20 ppm formula consistency check for every candidate and require same-adduct additions to agree within .05 Da with existing scans. Require no single-adduct multi-precursor bags, including after production packing. Predict 1,806 distinct multi-precursor owners among 6,689 eligible, <50 changes to multi-scan count. Repeat allocation and materialization with original CPU and RSS budgets. Copy-mask budget unchanged.

### 2026-12-11 · Corrected materialization and paired loader prediction

36193 [selection](../../data/tmp/v33_augment_acquisitions_20261211/allocation_v2.json), 9.61 CPU-s, 1.58 GiB RSS and .61 GB anon. 36194 [materialization](../../data/tmp/v33_augment_acquisitions_20261211/measured_v2.json), 9.45 CPU-s, 1.85 GiB RSS, .80 GB anon. 3,951 additions, 3,879 matching both library and domain, all matching an existing instrument domain. Every original acquisition reproduced its archived precursor, normalized m/z and intensities, collision energy, instrument and adduct. No single-adduct bag spans multiple precursor groups. Across 6,689 eligible owners, 18,705 packed scans and 1,806 multi-precursor owners. 5,377 multi-scan, 264 with mixed domains, 375 with stepped recordings fully covered by single-energy observations and 261 known condition repeats. Mixed domains, covered stepped count and known repeats all unchanged. A known condition is an exact nonempty collision-energy tuple at the same domain and adduct. The acquisition regime remains different from a single-instrument test.

Verify both arms against their frozen file hashes, fresh production CLI policy and exact roster. Predict the same catalogue masks and one identical reference mask, with all own rows invisible and 121 ineligible owners retained for accounting. One pass over both arms and catalogue identity tables, floor 5 CPU-s and ~.8 GiB working memory. Estimate 10–27 CPU-s, 1.6–2.4 GiB RSS, 5G, two CPUs, 70s, no GPU.

### 2026-12-11 · Bound paired raw inputs

36198 persisted the [pair receipt](../../data/tmp/v33_augment_acquisitions_20261211/pair/pair.json), SHA-256 `0d3ada3ef3c2f03c3e5daea73ddf42c7b7318c78c8f71d047e4986da6fae3332`. 88.59 CPU-s, 2.98 GiB RSS, .95 GB anon. Both arms exclude all 30,938 reference records including 419 additional exclusions due to the new measurements. 221/245 C1 owners retain a canonical reference, down from 226 in the historical preparation. Retain the identical union for both arms. A comparison to the historical preparation alone confounds measurement and reference changes. 36211 verified each mask through production loaders, exact global catalogue rows, zero visible acquisition rows and the shared reference digest. 5.62 CPU-s, 1.12 GiB RSS and .65 GB anon. Both input rosters contain all 6,810 owners. Control has 15,322 raw records, augmented 19,273. Every original observation stays in the raw table. No promotion, ranking, realized misses, trained gain or better transfer is established.

| Serving-packed, restricted to 6,689 eligible owners before candidate generation | Control | Augmented |
|---|---:|---:|
| Total recordings | 14,754 | 18,705 |
| Single / two / three / four recordings | 2,375 / 1,750 / 1,377 / 1,187 | 1,312 / 1,230 / 1,655 / 2,492 |
| Multi-scan | 4,314 (64.49%) | 5,377 (80.39%) |
| Multiple measured precursor groups | 624 (9.33%) | 1,806 (27.00%) |
| Both polarities | 388 | 967 |
| Stepped / fully covered by single energies | 4,504 / 375 | 5,025 / 375 |

Under this policy 2,576 owners could support multiple precursors (38.51%). The size allocation reached all 5,377 owners with usable multiple records under the tested construction. Test-like coverage remains deficient in single versus two scans. The absolute upper bound even allowing every same-owner open-library record and counting all 29 matching external rows as separate singleton rescues is 5,799/6,810 (85.15%). This is an upper bound on this store universe with one bag per owner. The policy requires consistent chemistry and an existing domain. It favours matching library names, excludes copies and new known condition repeats, and avoids filling in the last constituent of an already present stepped mixture. Lack of a detected copy cannot establish independence.

36224 tested synthetic paired acquisition and training cases. 36231 passed all 30 CPU tests in tests/test_v33_augment_acquisitions.py and tests/test_v33_training_slates.py, .50 GB anon. Cases include shifted adduct duplicates, repeated and fully covered stepped-energy conditions, altered quarantine, source consistency, global copy masks, known versus possible OOF exposure, all three post-export routes, a mixed shard and complete deletion of a shard with no admissible owners. Every owner remains in reach.parquet. The loader only gets eligible nonempty shards with a freshly bound training manifest. Misses keep target −1. Any nonempty-support differences between arms must stay in accounting.

### 2026-12-11 · Commands for the prepared data

From main run `python -m scripts.v33.augment_acquisitions verify` via cpujob. After separate compute registration, under mlq use `python -m scripts.v33.augment_acquisitions export --arm augmented` and the same command with `--arm control`. Run `python -m scripts.v33.augment_acquisitions pack --arm augmented` and `--arm control` via cpujob on complete exports. Both keep the strict serving receipt and the training-only cache. Root for the trainer is `data/tmp/v33_augment_acquisitions_20261211/pair/<arm>`. Follow [the original trainer contract](2026-12-11_v33_training-slates.md) and set `--k-total` to at least the larger packed maximum across both. For an export already issued with the original unexpanded training_slates plan, use `python -m scripts.v33.augment_acquisitions pack --arm vanilla` to bind the same quarantine prior to the first pack. This uses the original root and its historical masks. Do not use this vanilla route as the matched control.

To reconstruct the CPU-only preparation in an empty scratch root with the registered sources, run the following modules in order through cpujob. These are immutable writes. The first two historical failed-QC summaries remain cited separately. No code regenerates superseded invalid raw inputs.

1. `scripts.v33.augment_acquisitions census`
2. `scripts.v33.augment_acquisitions_oof audit` and `scripts.v33.augment_acquisitions_oof guard`
3. `scripts.v33.augment_acquisitions_plan`
4. `scripts.v33.augment_acquisitions_materialize`
5. `scripts.v33.augment_acquisitions_pair`
6. `scripts.v33.augment_acquisitions verify`

The raw, role and provenance artifacts occupy 16 MiB and reuse the original seed and frozen observations. Existing profile, Arm A, original preparation and serving code are unchanged. No model ran during construction.
