---
date: 2026-11-24
line: analog-ctx
arm: mapped-fragments
status: completed
topics: analogs, np-chemistry, forward-model, metric-key, eval-protocol
result: "At Tanimoto ≥.6 on 101 covered np500 pairs, atom mapping changed tie-adjusted pair accuracy by −.025 [−.074, +.020]. At ≥.8 among incumbent blockers, truth/rival/ties were 3/7/13 on np500 and 4/1/13 on H1."
code: scripts/analog_ctx/localization.py
scratch: data/tmp/analog_ctx_20261124/localization
---

## 2026-11-24 · Analog localization on fixed same-formula rivals

[P9](2026-11-12_legacy_november-6-p9-site-aware-analog-transfer-v1-no-increment.md) measured ties on 76% of its strongest-rival pairs. It inferred edit sites from radius-one neighborhoods in the donor and pooled queries across scans. `casmi.records find P9` and `find 'fragment-local'` also identified older selected-pair and fragment-reference work. This comparison asks whether the same mapped atoms and the observed formula shift distinguish candidates on real held scans.

**Prediction.** At least 15% of same-formula pairs share a donor whose mapping covers at least half the atoms on both candidates. Among covered pairs at Tanimoto ≥.60, adding atom correspondence resolves at least 10% of formula-only ties and favors truth in 55–70% of resolved margins. The corresponding share under Tanimoto ≥.80 is less certain because the effective sample is smaller and graph symmetry can make the correspondence ambiguous. Among top incumbent blockers, substantial high-cosine coverage will translate to fewer usable mapped donors than the coverage census suggests.

**Method.** Freeze up to five unique metric-key same-formula rivals per truth by kin2 (np500), omni_total (served H1), and archived writer PMI (clean_z and z_np). Use the strongest rival above each Tanimoto threshold among those five, and repeat for rival incumbent score at least as high as truth. This comparison is conditioned on a listed and scored truth and at least one scored same-formula rival. Use up to eight compatible physical donors from the guarded coverage build, excluding an exact rival-key donor from both sides. Pair the ions within each winning acquisition pair and require mutually exclusive direct or exact-shift matches. Read both sides' K3 cached fragment masks. Match inferred fragment masses within 10 mDa allowing the same ±2 H correction on each side. Require equal elemental composition for a direct match and the exact whole-molecule elemental difference for a shifted match. The comparison adds equality of the projected common nonempty atom subset under the existing deterministic WL-seeded bonded correspondence. Report pair denominators, shared support, wins, ties and losses, including the incumbent-blocked and high-Tanimoto slices. This is a fixed-roster physical probe. It measures a greedy correspondence and a limited bond-cleavage model.

**Compute forecast.** Four CPU workers, 4 GiB cap, zero GPU-s. Forecast .12 CPU-h and 1.6 GiB anonymous peak. Minimum about .025 CPU-h of bounded searches on the stored fragment arrays and .32 GiB anonymous live payload for pair work, graphs and worker records. Up to about 50,000 candidate–donor comparisons after the spectral filter, each touching the graph and only fragment formulas in matched mass windows. The stochastic cost comes from cache misses and variable graph-map depth. Set an eight-minute attempt limit.

The [November 6 follow-up](2026-11-12_legacy_november-6-architectural-program-protocol-frozen-before-new.md) reduced ties to 26.74% on the older 1,911-pair W1 roster using an analog likelihood. This read changes the atom correspondence test and the acquisition and identity holdouts.

### 2026-11-24 · Result

| Panel | Top rival available | Common mapped donor | Mapped truth / rival / tie | Incumbent-blocked Tanimoto ≥.8 | Common donor | Mapped truth / rival / tie |
|---|---:|---:|---:|---:|---:|---:|
| np500 | 495 | 156 | 41 / 33 / 82 | 51 | 23 | 3 / 7 / 13 |
| clean_z | 686 | 95 | 57 / 18 / 20 | 4 | 3 | 0 / 2 / 1 |
| z_np | 171 | 21 | 9 / 9 / 3 | 4 | 3 | 0 / 2 / 1 |
| H1 | 145 | 56 | 14 / 16 / 26 | 30 | 18 | 4 / 1 / 13 |

On np500 at Tanimoto ≥.60, adding the map resolved 13 of 69 formula-only ties, with 7 favoring truth. The same change also overturned some correct formula margins. Giving ties half credit, the paired change on the 101 supported pairs was −.025 [−.074, +.020] by a 90% query bootstrap. H1 at ≥.80 recovered four of 16 ties and all four favored truth, but only five of 18 covered incumbent blockers separated in either direction. These counts do not support a reliable standalone peak-shift ranking gain. The high cosine census includes many donors that fail the structural correspondence threshold. The shared-donor result combines direct and shifted evidence and allows the two match types to come from different physical pairs.

Job 24918 used 156.87 CPU-s (.0436 CPU-h), 2.700 GiB peak anonymous and 3.802 GiB inclusive. The run produced one pair ledger per evaluation population and a [summary receipt](../../data/tmp/analog_ctx_20261124/localization/localization.json). No model weights were fitted in this arm.
