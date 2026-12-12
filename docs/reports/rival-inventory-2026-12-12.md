# Independent spectral reader training rivals

## Inventory scope

[41535](../experiments/2026-12-12_discovery_atom-contest.md) trains on the ordered 15-way prefix of [39785](../../scripts/discovery/atom_menu_inputs.py), with no truth insertion. Its conditional internal RR .65464→.84987 did not carry to v13. [41577](../experiments/2026-12-12_discovery_atom-unprior.md) checks prior removal. Searches for v13 OOF, OOF donor, 240,400, V7 nomination, specreader-hard-negatives and near-first surfaced two legacy nomination families. The inventory below is restricted to existing FIT eligibility for owner-level joins. No held panel features, fitting, new scores, or protected data.

Read-only census plan. Verify manifests and project keys, source, ranks and drawing IDs onto the signed FIT owner allowlist, excluding its validation families from any proposed training subset. Compare exact drawing incidence across two rank prefixes on common owners. Forecast substantial overlap in owners but less than half the top 15 drawings in common. One streamed read per roster (~320 MB) plus a 36 MB menu ID column, 2 CPUs 4 GiB cap, 70 s lease, .007 CPU-h, 1.3 GiB RSS/.95 anonymous including Polars buffers. Minimum resident data are the FIT owner join, one compressed projection at a time, 36 MB menu IDs, and aggregated counts. Record existing producer exclusions separately from row-level overlap.

## Follow-up scope

Check exact usable counts for the smaller scored Physics and Forward profile and whether score columns on the retained K40 prefix are populated on both sides. Same projection as above and no fitting or scoring. One 76 MB read plus the 5 MiB profile. Expect .001 CPU-h .5 GiB RSS/.4 anonymous vs job 41594 .98 CPU-s and .38/.30 GiB, 2 CPU, 2 GiB cap and 25s including cold reads.

## Additional Stage-1 archive inventory plan

A filename search from Spec2FP's phase2 cache to [pretrain_slates](../experiments/2026-12-11_v32_e-grid-same-formula.md) found a two-root 80k archive. Read only the signed FIT training owner projection. Require metric match on query rows. Check final coverage, prescribed ordering and exact scan join feasibility without rescoring or loading a checkpoint. One pass over 1,072 Parquet pairs, projection and manifest hash. 2 CPUs, 4 GiB cap, 96s. Estimate .012 CPU-h 1.3 GiB RSS/.9 anonymous. Minimum one compressed read (~6 GB for integrity, projected fields for the join), each subset references 300 owners before split by fold.

41611 found a different physical scan axis and truth-aware alias handling in the pretraining build. Verify every FIT-linked acquisition via efficient direct reads of raw peaks and CE on the metadata intersection only. Report a conservative subset with all linked scans and no truth-specific alias edits, plus natural prefix presence in the full and catalogue-only slates. Estimate .008 CPU-h, .7 GiB RSS/.5 anonymous, 2 CPUs 3 GiB 57s vs 41611 .36/.30 GiB and 8.53 CPU-s. Minimum one projection of the score and routing fields and sparse reads of ~49k linked scans. No unmatched peak access.

## Recommendation

I found no stored ensemble of v13 S1/S2, Omni and Forward out-of-fold scores on tens of thousands of independent current FIT owners. The [OOF ranker exports](../data.md) and [v13 slot replay](../experiments/2026-12-11_discovery_v13-weights.md) address development shortlists. The [historical exposure audit](../experiments/2026-12-11_discovery_historical-exposure.md) binds every one of the 845 historical owners to fitting. Keep W1, H1, NP500 and other exposed panels out of this training population. [41581](../experiments/2026-12-12_discovery_atom-reciprocal.md) illustrates why high internal accuracy on matched measured blocks alone is insufficient.

Two archives expose genuinely different rivals at useful scale. Their original producer folds differ from today's isolation protocol. Their intersections below are suitable for inspecting training support. I would exclude both as direct input to any claim of [strict FIT-only](../validation.md) performance. Filtering the outputs recovers row custody but cannot remove labels or acquisitions seen by the producers. This applies to proposal selection too, even if the model never sees the legacy score.

For a strict new reader use the 39785 raw-menu prices as an initial proposal and [39580](../experiments/2026-12-12_discovery_fit-structure-issue.md) for full same-formula prices. To add a genuinely different origin, regenerate difficult proposals from the same training family-complement models without knowing the held answer. Price positives, catalogue rivals and generated structures by exactly the same rule. Select a prefix before consulting labels, hold the original winning positions fixed in the control, and keep an outside option for missed positives. Do not introduce a special flag, price, rank or drawing convention for an inserted positive. Existing donor prices and 39580 share a teacher. [38539](../experiments/2026-12-12_discovery_rel-issue.md) is unsuitable as an independent sampler because its earlier negative exclusion used the complete positive roster, as detailed by [39469](../experiments/2026-12-12_discovery_fit-prior-exposure.md).

## Authority and counts

Use [atom_menu_inputs.fit](../../scripts/discovery/atom_menu_inputs.py), [partition](../../scripts/discovery/atom_menu_inputs.py) and [FIT scan pairs](../../scripts/discovery/fit_projection.py). Check 39785 menu receipt `076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba`, FIT target receipt `e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8`, projection `3585d4de29107647d2dc345df1d0ca48aa7aad1f4dd8f5642c98bfc71b8f5a89`. 39580 scores.json `70837842fd43f1f971c5d19e349b3cb7db059ebbbb57f26c17ae5bc94830a9ef` and 39594 fit/receipt.json `b8d6b5888eaa09d39fe70f647ace0cbce0e27aedb3df1edd71cab624e93a9a8e` are under `data/tmp/discovery_fit_structure_issue_20261212/`. These latter tapes have 360,990,403 positions conditioned on the supplied formula, including 69,112 owners with indexed witnesses. They do not constitute a full v13 prior.

For the census I verified the sorted owner and target-file hashes, metric keys on that exact axis, menu SID digest, V4 [family route](../../data/tmp/ranker_union_20261128/family-routes/manifest.json) and membership proofs. The 70,902 FIT owners split into 66,563 training and 4,339 validation by the 41535 complete-family multiplicative hash. 54,319 and 3,531 respectively have the answer in the donor's first 15. Zero V4 components shared across those two owner subsets. No owner outside the 66,563 counted as a training candidate. Use metric keys for answer matching and isomer drawing IDs for literal overlap, which can undercount equivalent molecules. These counts describe existing prefixes. Selection on target presence makes comparisons conditional and the queries and scan choices can differ. They are not matched model-effect estimates.

## Closest mixed-origin scored archive

[Stage-1 manifest](../../data/tmp/pretrain_slates_80k_20261211/manifest_80k.json) `41c256649f93ad314ba758214c457c6e76912436496b52b623659178d28b0435`, owners_selected_80k.parquet `482cf0c4aeeaa90f56856470a4f67dea11ffa93f38e8a9853e183ec589e2f496`. It lists 27,460 original plus 52,540 additional owners. Verify the physical files as well as the plan. SHA-256 below covers concatenated binary SHA-256 digests of each sorted `slates/*.parquet` followed immediately by its `queries/<same filename>`, once per root.

| Under data/tmp | Shard pairs | Digest |
|---|---:|---|
| pretrain_slates_20261211 | 368 | `4b8339aa81371bc06a9ff84277c718f9b00ce6445110248dcf08c8b7a689ca96` |
| pretrain_slates_80k_20261211 | 704 | `5ac6ff4f488305094c8875629419ae71fa761c5d975759d722b6fb3a8ca654f5` |

41611 and 41614. Filter owner_id to allowed qids and require the query truth_key to equal its FIT metric key. 18,734 matches, 9,047,739 candidates distinct by query and stored metric_key. 281,010 top-15 positions with finite s_ret, including 230,690 generated, 50,315 DB and five curated-missing. The [incremental builder](../../data/tmp/pretrain_slates_80k_20261211/scripts/assemble_slates_80k_chunk.py) delegates to the separate pretrain-slates worktree. That worktree at `3fec362e4b4a4a96a9a035a36fb1ddbba679d1ab` supplies `scripts/pretrain/build_pretrain_slates.py` and `score_pretrain_pack_v8.py`. Follow `_select_stage1_topk` exactly. Deduplicate by (query_id, metric_key) with first occurrence kept, then descending s_ret with missing values last and ascending metric_key ties. The same Spec2FP window score covers both signs, including recalculated generated fingerprints. It is not the calibrated v13 score. The base root also contains `pack_parts_v8oof_top128_p256/` from [v32](../experiments/2026-12-11_v32_e-grid-same-formula.md). This is a smaller score source with a different peak transform, see [v34](../experiments/2026-12-11_v34_acquisition-geometry.md). Its serialized bags were not ingested.

The acquisition IDs are local to each spectrum store. On the signed 398,609 nonvalidation FIT scan pairs, join corpus and library_open_v2 on mol_id, spec_id, lib, domain, n_peaks, precursor_mz and adduct. All 398,609 mapped uniquely. Compare raw m/z, intensity and CE bytes for the intersecting pretrain query scans. 48,438 exactly equal. The other 285 of 48,723 query scans lacked a FIT match. Exclude their 265 owners. Also exclude any alias_relabelled or alias_dropped_dup. This leaves 18,338 owners, 4,162 original and 14,176 incremental. 125 relabels and eight duplicate drops before filtering, with some effects on the same owners.

| Regime and menu | Owners | Truth at 15 | Truth at 128 | Common at 15 with 41535 | First on common, old Spec2FP / donor |
|---|---:|---:|---:|---:|---:|
| C1 all | 591 | 219 | 481 | 186 | 35 / 110 |
| C2 all | 13,413 | 6,142 | 11,845 | 5,391 | 1,158 / 2,955 |
| C2 DB route only | 13,413 | 10,204 | 12,242 | 8,747 | 4,040 / 4,442 |
| C3 all | 4,334 | 1,246 | 1,903 | 1,101 | 256 / 614 |

Generated competition is the clearest source of additional difficulty. On C2 alone, the full top 15 contains 4,062 fewer answers than the DB route prefix. The gap in firsts is much larger in the mixed comparison, with different common subsets. This can also indicate a generated-candidate scoring defect. Query bags can be subsets of 41535 scans. A model conditioned on the entire scan bag cannot assume the old prior used all views.

Crucial limits. The owner's fold excluded its skeleton from its own Spec2FP producer, but producers were trained on broader library pools. [Owner selection](../../data/tmp/pretrain_slates_80k_20261211/owners_audit_80k.json) uses a previous panel policy. `scripts/eval/eval_serving_matched_k256.py` masks neighbors using truth similarity and C3 deletes the truth before catalogue truncation. `src/casmi/pretrain_slates/bags.py` reconciles truth aliases after assembly. Keep all labels, aliases, regime flags, owner IDs, weights, topology of the masks, origin-specific missing features and truth-derived analogue/reference evidence out of the spectral reader. Hiding fields alone cannot undo the resulting selection. Verify canonical metric keys from the actual submitted drawings before using any of these sets as hard negatives. Counts above use the stored keys.

## Catalogue competition and legacy V7 prices

[Fold 0 K40](../../data/tmp/ranker_union_20261128/matched-formula-stack/k40-fold0-nomination/manifest.json) `3d8cc264bc765080612a3d94f661f816756fe49e38ccef0ac4187eb281fc40a9` binds all 64 nominations.parquet shards by output hash. 41594 and 41601 verified those payloads. The issuer at git `11869a892:scripts/specworld/nominate_union_v7_fold.py` matches source digest `f17c945fc55bd84989b9b4087c0df17377630189f7fb127f139774c1343c74a2`. The [original procedure](../experiments/2026-11-28_ranker-union_matched-formula-stack.md) takes three formula lanes, ranks by formula_posterior / (lane_rank × (lane_rank + 1)), issues source_rank 1–32 plus eight tail samples through 512, and records qid, isomer_row, metric_key, substructure_ll and substructure_score. Use raw substructure_ll for chemistry alone. The served score adds is_db, is_np_db and log1p_curated_count through fold-local coefficients from a separate legacy calibration cohort. The wrong-spectrum fields are controls.

* 16,267 FIT training owners with 648,891 rows. 243,775 positions through rank 15, all finite on both substructure scores and formula posterior, 16,236 complete prefixes. 10,782 positive prefixes, of which 139,796 total positions have the retained truth's formula. 12,051 positives retained through the sampled K40. Other fold directories lack a complete K40 release.
* On these 16,267 owners, V7 first 4,332 and donor first 6,773. V7 retained 10,782 vs donor 13,315. On the 9,752 owners with positive top-15 prefixes in both, V7 first 4,023 vs donor 5,275. 27,905 of 136,423 V7 alternative isomer rows also occur in the donor's first 15.
* [K64 scored probe](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/features/manifest.json) `c8c60f8eabb7e4b12498a4ca16f7f0455b46317194e255690bf3b2b640638ff9` retains 253 matching training owners, 205 retained positives, 16,053 exact ordered identities with finite right Forward-v4.0, Physics-v5 and V7 scores. [Frozen Forward on near-first rivals](../experiments/2026-11-28_specworld_specreader-frag-quarter.md) used stock Forward and truth-near selection. Neither provides independent high-scale S2 scores.
* The [four teacher fits](../experiments/2026-11-28_ranker-union_producer-crossfit.md) excluded their own V4 fold, trained on other V4 folds and used a separate calibration pool. They do not provide the current donor-only producer boundary.

## Ranked catalogue, writer and graph alternatives

[Shared root](../../data/tmp/ranker_union_20261128/specreader-hard-negatives/packed/manifest.json) `5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63` binds four owners.parquet and negatives.parquet pairs. [29373](../experiments/2026-11-28_ranker-union_specreader-hard-negatives.md) checked all 240,400 owners and 11,190,696 rows. Restrict to qid and exact truth_key before reading negatives, require fold equality and project candidate source flags, rank, isomer_row and metric_key. On 54,319 training owners with truth in 41535's first 15, 41594 counted 2,524,593 distinct alternatives. Source bits overlap.

| Source | Owners | Source rows |
|---|---:|---:|
| Catalogue | 54,300 | 2,149,362 |
| Writer V5 | 51,561 | 229,868 |
| Edits | 54,309 | 162,806 |

Of 811,097 V7 nontruth catalogue offers through rank 15, 152,797 coincide literally with the donor's top 15, 396,548 with its top 128. 21,090 of 54,300 first alternatives occur in the donor top 15. These are alternatives only, conditioned on a training formula. The negative-only designation makes an artificial positive distinguished if features or pricing depend on the catalogue negative rank. The edits also depend directly on the target.

Four frozen `specreader-hard-negatives/v7-encoded/fold{0..3}/parts/*/query-weights.npy` banks exist with 8,192-wide float32 slopes, training formula supplied, no wrong views. Manifest SHA-256 in order:

```
dbf6889165b0aa07472645e0b38ce8d2c3157c03e8f04ce8cbbf54e5dfe50c5a
8fee9f98a9cf9a3bcee07ed10dd12dd8e52476904dd5b503bd167cb411f91948
3d9b88633c61a7b1e14ca84d9a57aacbf0fdcd58182a64912595969ddea719fa
fd55c48854e71ec60b1b7ffbe88d7a013716239b10d6673ffea89bdf145dd458
```

These manifest digests identify the banks. Weight payloads would need verification before use. The original issuer's paired_scores implements packed Morgan and extra fingerprints, scaled by the inverse square root of the combined active-bit count before applying source coefficients. Both signs need identical projection. Catalogue-free products require parity on both fingerprints and the same query law. An earlier [Stage-3 list](../experiments/2026-11-24_iso-unified_lists-s3-ancestry.md) has an [independent embargo warning](../experiments/2026-12-04_isoformer_e2e-v3-libopen2-zeroce.md) and was excluded.

## Clean generated alternatives

Use local graph moves on actual donor-nominated rows. [39832](../experiments/2026-12-12_discovery_rel-fit-h.md) found single omitted indexed contacts for 20,014 of 69,112 from the first 16 measured parents and 290 of 1,790 natural contacts. Those labels can audit blind nomination, never choose parents. [40327](../experiments/2026-12-12_discovery_rel-placement.md) shows the need for both parent and site coverage. Do not read its target-selected donor list as a feature. [41464](../experiments/2026-12-12_discovery_atom-neighbors.md) inherited a pooled query mass filter, avoided by operating only on the actual FIT menu and its cached physical graphs.

Use two complementary answer-blind availability views to hide positives and rivals alike, plus the original menu. Generate from the union of retained leading parents. For a fixed-depth approach partition adjacent ranked pairs by a deterministic identity hash and take one in each view. Use the same transform on all queries, including natural misses. Emit the top eight parents per view from 16 existing rows, giving every omitted indexed candidate an opportunity to return through independent alternative parents. Retain full menus for evaluation of the generated distraction cost. Evaluate reach first, then the result of purchasing a limited number of generated slots. Quotas and normalization across views can otherwise buy improvements simply by deleting hard rivals.

The FIT-only issuer can reuse the graph operators in [placement](../../scripts/discovery/rel_completion_placement.py), [bits](../../scripts/discovery/rel_completion_placement_bits.py) and [prices](../../scripts/discovery/rel_completion_placement_price.py) with a new, blind parent axis and separate eligibility audit. Avoid reuse of truth-selected schedules or pooled archives. 40146 projected 3.55M drawings in 177.64 CPU-s and 40196 priced 3.90M assignments in 5.83 price seconds. Cache by certified drawing and distinguish atom-order effects on triangle torsion bits from actual graph collisions. Charge canonical rendering and K1/K2 only on surviving unique offers after blind pricing. Require final exact competition keys, including every retained alias. Measure uncertainty by family, merging views before any resampling.

## Resource receipts

41593 projection stopped on a mixed Polars and ndarray filter. 41594 corrected it, 0.98 CPU-s, .38 GiB RSS/.30 anonymous. 41601 .52 CPU-s .29/.23 GiB. 41611 8.53 CPU-s .36/.30 GiB. 41614 10.12 CPU-s .39/.33 GiB. No generated stores or fitted scores. The read-only invocations are in mlq job arguments. No protected panels were opened.
