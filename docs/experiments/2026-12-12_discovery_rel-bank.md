---
date: 2026-12-12
line: discovery
arm: rel-bank
status: completed
result: "38493 and 38505. 31,835,794 representatives across 360,990,403 FIT positions, 69,112 witnesses and 1,790 misses. 38562 found zero duplicate competition keys across 11,098,728 selected FIT and receiver positions."
topics: inverse, retrieval-recall, training-recipe, metric-key, eval-protocol
code: scripts/discovery/rel_bank.py, scripts/discovery/rel_bank_issue.py
scratch: data/tmp/discovery_rel_bank_20261212/
---

## 2026-12-12 · Full indexed competition for FIT

The [isomer support](2026-12-11_board_isomer-support.md) and [rotation](2026-12-11_discovery_rotation-support.md) provide sampled negatives at FIT compositions. The [objective audit](2026-12-12_discovery_objective-audit.md) found the much larger potential gain on unlabelled rivals. Issue all physical representatives, including any genuine witness in its native location. No target insertion, subtraction or conditioning on rank. Preserve all 70,902 FIT owners, even when a menu is empty. Derive the input from fixed FIT axes and the signed physical catalogue only. Issue FIT target slots separately, require the earlier signed exclusion set and verify exactly 69,112 confirmed hits. No protected or receiver outcome access.

Prediction from 38043: 31,835,794 physical candidates on 18,957 FIT compositions, approximately 340M positions, over half the candidates covered by content-identical release 38167. Before determining storage requirements, count from just the two small layouts. Predict .2 CPU-s vs .04 CPU-s import and scan, .08 GiB peak RSS vs .035 GiB minimum. Zero GPU on this line.

## 2026-12-12 · Layout, controls and cost before projection

The layout count found 31,835,794 native representatives in 18,957 nonempty compositions and 360,990,403 owner positions. Top 128 can return 8,848,807 valid positions. The [38167 replay](2026-12-11_discovery_catalogue-replay.md) feature payload covers 5,722 of these groups and 18,957,197 representatives. Reuse those complete intervals through a virtual array. Expand just the remaining 12,878,597 rows (14,836,143,744 bytes, subject to arithmetic check) from the original packed Morgan and wide sparse fingerprint stores. Reusing the rotation sample would require opening a positive exclusion map and encoding identity-dependent storage addresses. Restrict the composition input to signed FIT formulas. Verify the physical prefix, native group count, per-formula identities and shared interval width. No fingerprint generation or drawing parsing.

Profile three 32,768-row real intervals of the additional projection with independent dense parity, using the pinned 38167 builder. Expected 4–14 CPU-s at 1 CPU 4G 50s, .85 GiB RSS vs ~2 CPU-s and .55 GiB imports, row buffers and checked source bytes. If exact, issue once at 1 CPU 6G 178s. Forecast 57–92 CPU-s (.026 CPU-h), .96 GiB RSS and .62 GiB anonymous vs ~47 CPU-s for source verification and double hashing the written payload at 2.1 GB/s, .55 GiB minimum incl imports. Prior 38167 measured 71.69 CPU-s for 20,785,817 reps. Witness 1 CPU 6G 48s, expected 6–12 CPU-s vs ~4 CPU-s on narrow skeleton and key proof, 4.4 GiB RSS, .75 GiB anonymous against the ~.4 GiB skeleton-verification footprint of 38038. Separate sealed input consumer, parity and fixture checks 1 CPU 3G 36s each, predicted 2–6 CPU-s and .8 GiB RSS vs .4 CPU-s/.3 GiB minimum imports. No GPU.

## 2026-12-12 · Before release

38492 confirmed exact parity on three disjoint 32,768-row intervals of the actual non-overlap. The pinned projector used 2.41 CPU-s, .982 GiB RSS and .524 GiB anonymous (above .85 GiB mapped prediction as backing pages were retained across three intervals). The normal build releases mappings every 65,536 rows. Unchanged issuance budget. No score or witness read.

## 2026-12-12 · Issued bank, separate witnesses and first consumer

38493 materialized exactly 12,878,597 additional rows, 14,836,143,744 bytes with streamed and readback SHA-256 `64dbe7f1403cf7fb7962c5a990c48c53dbd599ab33db3e1813ef2a8a2a708277`. The [input receipt](../../data/tmp/discovery_rel_bank_20261212/receipt.json) is `8c9c9b2bf0671d3cd00f4d33faadebdb494f4c7c538fabdd3f6c4558bec8b3d5`. All 360,990,403 positions include every representative at the owner's exact supplied formula. No labelled position was selected, excluded or changed in issuing this bank. 66.35 CPU-s, .991 GiB RSS and .506 GiB anonymous, 5.70 GiB page-inclusive.

38505 separately verified 69,719 skeleton matches for the 70,902 FIT owners, 69,112 exact metric witnesses and 1,790 genuine misses after all keys resolved. The sorted witness set equals the original 38043 exclusion proof after translating physical group order back to lexicographic order. [Witness receipt](../../data/tmp/discovery_rel_bank_20261212/target/receipt.json) SHA-256 `b9450e0de55831691140d308ee09ed456786ccac4f4a0d4b4c7beddee3e65ab9`. 6.35 CPU-s, 4.814 GiB RSS and .501 GiB anonymous. 38520 checked native Morgan bytes, reversed gathers and all target slots at load, 1.74 CPU-s, .933 GiB RSS and .385 GiB anonymous. The RSS excess over forecasts was on mapped pages, including the active raw Morgan cross-check. Both kept scope memory below their cap. Combined product 14,838,632,287 bytes under `data/tmp/discovery_rel_bank_20261212`. All causal options remain in their original addresses. No score inferred from these coverage statistics.

38520 elapsed 8s while reopening a distinct raw and packed view. Measure the actual inference transport separately through the production [PackedReader](../../scripts/discovery/refit_model_catalogue.py), different windows than GPU profile. Three intervals of 32 tiles, about .906 GB logical reads. Forecast 1.8–5 CPU-s, .96 GiB RSS, .45 GiB anonymous vs minimum ~1.2 CPU-s and .7 GiB RSS for opening issuer dependencies and moving vectors. CPU admission 1 CPU / 4G / 32s. If needed, another same-budget comparison versus direct descriptor reads, plus fixture tests. No GPU.

## 2026-12-12 · Transport comparison and decision

38527 measured .700s for .906 GB through the production fallback, 1.24 CPU-s total, .941 GiB RSS. 38531 alternated raw descriptor and mapped reads in adjacent disjoint 16-tile intervals, alternating order over six locations. Raw descriptor .2012s versus .8511s mapped for .906 GB each, 4.23×. Each interval's final tile was checked against the logical view. 1.50 CPU-s total, .915 GiB RSS. Cache residency and overlap with GPU can change the actual impact, so repeat the comparison with the final descriptor authentication, same fixture budget per comparison, and verify every byte on paired reread. Keep the published logical bank consumer frozen and add a stream adapter for the issuer. Revised comparison budget 1 CPU/4G/42s, 2–6 CPU-s and 1.1 GiB RSS vs .8 GiB minimum shared imports and DMA-sized test buffers. No GPU use.

## 2026-12-12 · Final transport check and source-key exception review

38534 repeated the paired measurement with the [production descriptor adapter](../../scripts/discovery/rel_bank_io.py), including retirement of completed ranges and descriptor identity checks. Each treatment read 905,969,664 bytes in six independent intervals in alternating order. The new adapter measured .2163s against .6203s, 2.87×. Cross-reading every interval confirmed byte equality for all 1,811,939,328 bytes. 2.42 CPU-s, 1.042 GiB RSS and .543 GiB anonymous. In [38537](2026-12-12_discovery_rel-issue.md), concurrent model-side routing changes prevent isolating the transfer's impact on GPU elapsed time. 38541 passed all fifteen [fixtures](../../tests/test_discovery_rel_bank.py) in 2.47 pytest seconds (.46 GiB sampled anonymous), including descriptor replacement, omitted or duplicated rows, all contiguous subranges and witness remapping.

A search for key_rows found [four known certificate exceptions](2026-11-12_legacy_one-skeleton-definition-across-evaluation-store-identity.md) in the physical group prefixes, which predate certification. The [registry](../data.md) gives the eight addresses. Check their membership in each signed FIT and receiver prefix using the two small layouts only. Expect zero affected groups or a maximum of two in each role. No scores, labels or large reads. Estimate .15 CPU-s, .055 GiB RSS vs .04 CPU-s/.03 GiB minimum imports, zero GPU.

## 2026-12-12 · Prefix exceptions under selected menus

The signed inputs include two exception pairs (physical IDs 37652557/37652610 and 37652676/37653091) for two FIT owners and two (32661968/32662086 and 32662088/32662240) for three receivers. Axis read .46 CPU-s, .035 GiB RSS, including imports with native pools. Before drawing a conclusion for training, read the two signed sid columns, no scores, compare each pair in each actual top 128. Expect zero paired hits given the unconditioned counts. Predict .20 CPU-s, .095 GiB RSS vs .07 CPU-s and ~.07 GiB minimum for imports plus 45.5 MB signed columns, zero GPU.

## 2026-12-12 · Selected physical collision scope

The signed FIT menu 4f791b4d contains none of the eight flagged representatives. Receiver menu 5d586a96 contains 32662086 and 32662088 at ranks 118 and 95 for one owner. They belong to *different* pairs. Zero affected pairs in either selected menu. The direct check took .136 CPU-s at .084 GiB RSS.

A direct verification avoids relying on the earlier four-pair list. For each retained menu, compare every occurrence with another of the same certificate skeleton. The [registered skeleton condition](../data.md) is necessary for a shared competition key. Resolve candidate collisions from the existing key table or the persistent cache, reject unknowns and duplicate witnesses. Predict multiple same-skeleton placements per role but zero surviving same-key pairs and no unresolved keys under this test of 8,848,807 + 2,249,921 positions. Read only selected sids, no outcomes. No RDKit. CPU admission 1 CPU / 4G / 41s for census, 1 CPU / 3G / 25s for small fixtures. Forecast 3–9 and 1–4 CPU-s, 1.8 and .8 GiB RSS vs 2s / 1.3 GiB minimum for imports plus complete witness skeleton mapping, .8s / .5 GiB imports in fixtures. Bounded batches of 2,048 menus. Zero GPU.

## 2026-12-12 · Distinct answers on the actual menu

38561 passed all 17 fixtures including exhaustive layouts of five positions over three skeletons, padding, order changes, duplicate keys and unknown keys. 1.87 pytest seconds with .43 GiB sampled anonymous. 38562 [checked](../../scripts/discovery/rel_bank_keys.py) every selected position separately on both signed [menus](2026-12-12_discovery_rel-issue.md). A collision here means a different menu entry has the same heavy-atom certificate. Every such entry had a cached exact key.

| Role | Positions | Positions sharing skeleton | Owners concerned | Distinct physical rows concerned | Repeated keys within a menu |
|---|---:|---:|---:|---:|---:|
| FIT | 8,848,807 | 18,278 | 6,290 | 16,030 | 0 |
| Receiver | 2,249,921 | 4,889 | 1,635 | 4,612 | 0 |

These 23,167 potential conflicts would be at risk under deduplication using only skeletons. The measured zero is for these signed top-128 menus and depends on the registered skeleton invariant. Coalesce aliases before scoring a wider menu. The complete physical prefixes still have the documented exceptions. Input hashes in sight were `cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685` for key_rows and `d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab` for key. 1.95 CPU-s including imports, 1.492 GiB RSS and .425 GiB sampled anonymous. [38539](2026-12-12_discovery_rel-issue.md) subsequently integrated the direct reader for 36.68 GB in 7.135s of host reads across 4,029 tiles. The sweep completed in 38.308s.

Use `rel_bank.open_bank()` for the signed composition universe, `rel_bank_io.Stream(bank, layout)` for the pinned two-buffer device transfer and `rel_bank.sids(bank, absolute_slots)` for the physical graph-store addresses. The separate `rel_bank.answers(bank)` belongs after score and menu issuance. The [witness producer](../../scripts/discovery/rel_bank_witness.py) accepts one sealed composition receipt. The [physical verification](../../scripts/discovery/rel_bank_verify.py) checks both reads and witness coordinates. To reproduce on fresh storage, run `scripts.discovery.rel_bank_issue profile`, then `issue` and the witness producer through cpujob with the admission parameters above. Physical replacements require fresh pins. Keep 38167's backing file available.
