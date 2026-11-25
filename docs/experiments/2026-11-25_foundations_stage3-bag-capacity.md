---
date: 2026-11-25
line: foundations
arm: stage3-bag-capacity
status: completed
result: "V4 supplies 208,386 independent keys with a guarded wrong formula at 10 ppm, 200,353 with at least five negatives and 186,414 at K64. Native K16 prototype seals 128 bags and binds 326 of 2,048 pairs to V4 archive counts."
topics: training-recipe, shortcut-leakage, formula-adduct, omni
code: scripts/foundations/stage3_capacity.py
scratch: data/tmp/foundations_20261125/stage3-bag-capacity
---

## 2026-11-25 · Independent bag supply and physical rivals

The [ancestry-qualified S3 slate](2026-11-24_iso-unified_lists-s3-ancestry.md) has 20,658 bags. The [V4 corpus](2026-11-25_omni-np_v4-two-stage.md) has 240,400 active owners and 1,591,561 source-pure acquisitions. Separate the number of independently keyed physical bags from the number that can be trained with false formulae at the production precursor tolerance.

Use the V4 signed positive and negative corpora and corrected exact keys. Remove every registered copy component filed under multiple keys. Count each remaining key at most once, over scans whose recorded ion can explain its true formula at ±10 ppm of measured precursor m/z. Use the best already retained pivot when measuring supply and keep its physical identity. This choice provides a capacity bound under the named pivot policy. Measure public and Enveda-180 pivots independently.

Use signed native positives and independent certified V4 rivals as the packed bank. Query the same observed-ion intervals against the full formula catalogue index for a separate unmasked ceiling. Remove the truth formula from both counts. The unmasked ceiling is aggregate only and never supplies negatives. Publish a bounded physical prototype with up to 64 bags per source and up to two wrong formulae and two exact keys per formula. This measures input supply and graph row availability. Native edge counts, ABSENT/width parity, donor repacking and training are separate.

Predict 210–240k usable unique keys, fewer than 150k with at least one wrong formula in the current packed bank, and at least 200k with at least one in the full catalogue. Measure the one/two-formula and four/twelve-key constraints instead of expanding all 240k × K pair terms. Forecast 25–115 s wall, 32–155 CPU-s and 1.8–3.8 GiB peak RSS, with zero VRAM and GPU busy. The floor is about 12 wall s, 14 CPU-s and 1.1 GiB for the existing physical tapes, component links and formula prefix sums. Use 4.75 GiB, two CPUs and a 150 s limit.

### 2026-11-25 · Fixed-width native prototype

CPU 26109 finds 240,400 unique keys, with 239,645 keys retaining a valid pivot after removing 2,384 ambiguous copy components. The packed bank has 1,094,804 query-independent formula–key rows over 44,020 formulae. At least one wrong formula fits for 208,386 keys, two fit for 178,161. The full unmasked index gives a separate one-or-more ceiling of 238,243. The run issued 425 guarded wrong terms over 128 sample bags. It took 12 wall s, 9.60 scoped CPU-s and 1.75 GiB RSS with no GPU.

Recheck exact key-to-formula uniqueness, selected copy-root uniqueness, and capacity at fixed widths with one reserve negative pathway. Use the native `make_slates` ABSENT swap for 128 one-scan K16 bags, with both sampled source classes and two wrong formulae per bag. Pad the sample with real same-formula candidates from the bank. Analyst counts are unexposed to candidate model inputs. Keep the same signed corpus and windows, preserve the initial output, and publish the second receipt under `native/`. Forecast 9–28 wall s, 9–36 CPU-s and 1.7–3 GiB peak RSS, no VRAM or GPU. The analytic minimum is the input projection and native prefix table, about 7 CPU-s and 1.2 GiB RSS. Use two CPUs, 4 GiB and a 55 s cap.

CPU 26111 reproduces every supply count and checks the independent pivot and candidate-key invariants. The 128 one-scan K16 slates have 82 present and 46 ABSENT bags, 2,048 total rows and 434 wrong-formula rows. Both wrong formulas occur in every bag. It took 9 wall s, 7.68 scoped CPU-s and 1.63 GiB sampled peak RSS. The early-width curve crosses 200k at five negatives. Test exact count reuse on the 2,048 prototype terms from the matching V4 joint plan, accounting for the fitting row and physical acquisition namespace. Report the signed missing pair requests for a counter. Expect 80–600 reusable terms under the existing sampled V4 plan. Forecast 10–32 wall s, 10–38 CPU-s and 1.7–3.0 GiB peak RSS, zero VRAM or GPU work. The combined floor is 8 CPU-s and 1.3 GiB RSS for the signed tapes and archived count subset. Use two CPUs, 4 GiB and 55 s through cpujob.

### 2026-11-25 · Measured scale and count reuse

| Minimum negatives at the selected pivot | Public | Enveda-180 | Total |
| --- | ---: | ---: | ---: |
| At least one wrong formula, any width | 52,329 | 156,057 | 208,386 |
| 5 | 46,020 | 154,333 | 200,353 |
| 8 | 43,504 | 152,642 | 196,146 |
| 16 | 41,040 | 149,800 | 190,840 |
| 32 | 39,804 | 147,839 | 187,643 |
| 64 | 39,251 | 147,163 | 186,414 |
| 128 | 30,591 | 131,541 | 162,132 |

The width rows use all eligible wrong-formula keys in the recorded pivot window, alongside all eligible same-formula keys. The K16 input prototype has its own two-formula, two-keys-per-formula caps. The 2,384 ambiguous copy components were measured in the source-pure view. The 200,353 bag population is 77.0% Enveda-180. At V4's nominal 67% synthetic ceiling, the public K5 supply caps a balanced population at about 139.5k. A 200k fixed K64 population needs additional guarded rival supply. The 238,243 unmasked catalogue ceiling establishes room to search and carries no fit permission.

CPU 26114 preserved the exact width and formula counts and verified the graph and scan namespace of the signed Omni joint archives. Of the sample's 2,048 candidate–scan keys, 326 have an archived V4 edge count, including 180 known and 146 newly counted on the V4 plan. The remaining 1,722 are signed counter requests. This sampled overlap is not an estimate for the full 200k population. The V4 matcher uses a 32-hit budget. A training tape still needs compatible residual counts under the chosen matcher budget, a connected-component selection split with held negative-key exclusion, and any donor sidecars required by its reader.

CPU 26114 ran for 12 s at 9.41 scoped CPU-s and 1.93 GiB sampled RSS, with zero GPU work. Two focused tests passed. [Initial census](../../data/tmp/foundations_20261125/stage3-bag-capacity/manifest.json) · [Native bags](../../data/tmp/foundations_20261125/stage3-bag-capacity/native/manifest.json) · [Final geometry and roster receipt](../../data/tmp/foundations_20261125/stage3-bag-capacity/native-geometry/manifest.json)
