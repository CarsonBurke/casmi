---
date: 2026-12-12
line: discovery
arm: cleavage-alias
status: completed
result: "38882–83. Exact bridge aliases block .08447 RR at transfer and .06383 at joint on supplied formulas. Historical .24126 and .11606. Zero reversals among 14,662 and 2,539 full rival witnesses."
topics: inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/cleavage_alias.py, tests/test_discovery_cleavage_alias.py
---

## 2026-12-12 · What information is left after pricing a directed bridge?

Records search for rel-collision, identical support and replicate found [38579](2026-12-12_discovery_rel-collision.md), one exact alias in the four-radius graph vocabulary, [the drawing check](2026-12-11_v34_slate-drawings.md), 12,403 shared-mask historical rivals with distinct drawings on another support definition, and [matched replicate measurements](2026-11-20_legacy_matched-real-spectrum-replicates-and-candidate-list-ceilings.md), where coverage limited generalization. [38774](2026-12-12_discovery_cleavage-grade.md) found 1.65M slots with binary peak support shared by a rival. The physical reader can still distinguish candidates by what cut and which endpoint carried each measured ion, as well as unobserved cuts.

On both signed menus after [issuing scores](2026-12-12_discovery_cleavage-reader.md) examine all returned answers with at least one rival covering exactly the same measured peak indices. Treat the reader as invariant to the order of cuts, side swaps with corresponding hit assignment reversal, and within-cut order of matching channels. Construct exact witnesses by matching roots and inventories under the reader's 32 side features before BF16 approximation, then every measured hit with the same tuple ID, transformed direction, carrier, H shift and signed residuals. Identity at these fields implies the mark features coincide, up to floating point reduction noise. First require equality only on cuts with hits. Then require equality on all cuts including unobserved opportunities. The difference measures how often an absence term can resolve the observed incidence. Equality is sufficient for ambiguity. Additional mergers may arise from repeated indistinguishable peaks, BF16 rounding, or a trained embedding. No exposure to the reserve, no alternate score fit.

Predict ≥500 equivalent full-bridge rival pairs on the supplied composition receiver and ≥10 historical. Fewer than half the measured-peak coverage aliases should have equivalent incidence at observed cuts. The identical full representation imposes a fixed order at each original offset. If only those rivals remain, I predict lost RR ≥.002 but ≤.03 on supplied formulas and <.05 historical. Cross-check differences in issued corrections on every such pair. No selected identities or model comparisons until both corresponding score tapes are locked. Preserve every owner in oracle costs. Accuracy of the frozen model and the label-assisted bound are separate.

CPU only via cpujob. Fixtures 2 CPUs 3 GiB 35s, 5–10 CPU-s (.0028 CPU-h), 1.2 GiB RSS vs ~3s and .5 GiB for imports and native specialization. Profile representative measured physical pairs without labels or outcomes using signed receiver observations, two CPUs 4 GiB 37s, ~6–14 CPU-s and 2.1 GiB RSS vs 3s and .75 GiB for digesting bridge and site data and event incidence. Per-role read 2 CPUs 4 GiB 47s, ~8–18 CPU-s (.005 CPU-h), 2.5 GiB RSS vs 4s and 1.1 GiB for signatures, direct subset comparisons and immutable score hashes. Keep printed counters and SHA references here only.

### 2026-12-12 · 38855 production profile and 38876 fixtures

The first active slot on each receiver menu has 112,193 equal-coverage pairs. Requiring identical observed-cut incidence leaves 53,735 and requiring equality on every cut leaves 17,296 (9132d99b). This read accessed no score or label. Direct equivalence took 1.01s including Numba compilation. 5.98 CPU-s overall, 2.57 GiB RSS, .74 GiB anonymous. File-backed input explains the additional RSS over forecast. 38876 passed 13 fixtures in 4.96 pytest seconds (.52 GiB anonymous), including a comparison to the reader's actual side projection. Count strict blockers and give exact ties to the answer. This exact-arithmetic diagnostic abstracts away the numerical tie band and hypothetical rounding noise. The grade pins are ca6ec72c and c671b4c8. Transferred marks compare by explicit measured ID to avoid merging distinct observations. No alias identities saved.

### 2026-12-12 · 38882 and 38883

The 70,096 receiver answer comparisons sharing measured peak coverage span 10,649 owners. 27,311 comparisons match on every observed cut. 14,662 match on all cuts including unobserved, across 5,878 owners, with 14,538 pairs active. Historical 10,437 shared, 5,473 equal on observed cuts and 2,539 full on 542 owners, including 1,014 masked C3 pairs and 2,444 active. No full witness has the same drawing index as its rival. Full counts far exceed my predictions. The observed equality fraction is .390 and .524. This failure reflects how much information about the rest of a structure its cut inventories omit. [Whole graph comparison](2026-12-12_discovery_rel-collision.md) showed just one full alias on the receiver.

| Hypothetical adjustment only distinguishes | Receiver transfer | Receiver joint | Historical transfer | Historical joint |
|---|---:|---:|---:|---:|
| Binary measured coverage | .77697 | .81148 | .39811 | .67268 |
| Every observed cut | .82668 | .85258 | .55643 | .76059 |
| Every cut, including absence | .84966 | .87031 | .69761 | .82281 |
| Reached identities | .93414 | .93414 | .93887 | .93887 |

These are strict-order RR@25 upper bounds for a diagnostic with fixed offsets and perfect resolution of every other comparison. On the supplied composition panel 4,660 strict transfer blockers remain on 2,647 owners and 3,191 joint blockers on 2,048. Historical 912 on 337 and 641 on 208. No offset ties or reversals for full witnesses at the issued scores. Fixed-position controls from the preceding grade included 205,187 and 2,928 positions. Receiver paired correction differs by over .0001 on eight pairs with max .005391. Simultaneous presence of BF16 feedback and FP32 summation could amplify rounding in such a case. No reversal occurred. Receiver single, historical single and both historical paired maximum differences ≤.00000382. Exact-arithmetic witness conditions held on every tested pair.

Classification SHA prefixes 92b6b535 and 1ba277e6. Total cost 9.20/11.24 CPU-s and 2.59/2.37 GiB RSS (.79/1.01 GiB sampled anonymous). 1.29 and .64s direct comparison. [Local context](2026-12-12_discovery_cleavage-context.md) tests what additional information would disambiguate those pairs.
