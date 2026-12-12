---
date: 2026-12-12
line: discovery
arm: prospective-capacity
status: running
result: unknown
topics: eval-protocol, dev-panels, instrument-shift, prior-shift, shortcut-leakage
code: scripts/discovery/prospective_capacity.py
scratch: data/tmp/discovery_prospective_capacity_20261212/
---

## 2026-12-12 · Remaining independent control support

Records search for NP-like Enveda, prospective eligibility, source shift, historical exposure, and reference formula overlap found the [training capacity analysis](2026-12-11_board_panel-capacity.md) with 572 NP-like timsTOF families among previously selected TRAIN candidates. [The historical intervention](2026-11-21_kaggle_the-np-head-read-and-the-hidden-population-s-joint.md) and [acquisition transfer audit](2026-12-11_board_acquisition-shift.md) show why the downloadable examples cannot identify chemistry and panel raw score cannot identify a board gain.

Census only. Make no assignment, new sample or score read. Use the signed eligibility projection of [38712](2026-12-12_discovery_prospective-raw.md) after the family split, remove all 1,438 issued families and report the additional loss on excluding known v13 supervision families and every historical training-exclusion family. Do not use any reserve roster. Count families versus independent family-and-formula capacity by maximum bipartite matching. Measure formula novelty against measured FIT, all TRAIN, and the union with historical exclusions and 1,438. These are positive-label formula sets. Unmeasured database competitors and alternate routes are not controlled by this intervention. For candidate C1 support count exact owner occurrences in another library and repeated scans separately. Both are upper bounds before direct copy checks. Count both raw and current vocabulary-supported multiplicities and preserve observations outside either gate. Compare RDKit NP-score >0, ≥1 and source group separately. NP-likeness is an imperfect chemical proxy. Predict after 1,438 and historical exclusions ≥20,000 E180 families, 100–500 NP-score >0 and <60 ≥1, with fewer than 100 >0 E180 families holding a formula outside the measured and exposed formula set. Alternate-library E180 keys below 5% of eligible. No claim of hidden source mixture from this census.

One metadata projection, compressed hash, sorted row reductions and sparse bipartite matchings, 2 CPU 4 GiB 31s. Floor 1.7 CPU-s/.25 GiB from 38604, 38674 and source hashes. Expect 3–9 CPU-s (.0025 CPU-h), .85 GiB anonymous and 1.25 GiB RSS. Fixtures 2 CPU 3 GiB 25s, .001 CPU-h/.45 GiB vs imports .3 CPU-s/.15 GiB. No GPU. Register further catalogue or copy-support work after this count. The claim remains [the upstream denominator](../ideas/raw-acquisition-frame.md).

### 2026-12-12 · Population upper bounds and inventory plan

38762 passed the independent matching fixtures. 38763 [capacity](../../data/tmp/discovery_prospective_capacity_20261212/capacity.json) SHA-256 faac7bc0520cba98f7786bb9bf96c7a41573932aa0f059f8a986141d2ed8164c bound 36,549 owner-source groups with 223,681 raw scans to a compact [private projection](../../data/tmp/discovery_prospective_capacity_20261212/eligible.npz). 2.29 CPU-s and .48 GiB RSS/.29 GiB anonymous. 29,261 families before the 1,438, 27,823 afterward, 27,620 after v13 families, 27,145 after the historical training-exclusion families too. Different sources can contain the same family. All columns below are upper bounds before the additional direct subset-copy screen. Formula novelty against the exposed union excludes any family of the 1,438 and historical contacts, plus every measured TRAIN formula.

| Remaining source | Families | Independent family × formula | Novel vs FIT | Novel vs TRAIN | Novel vs exposed union | Extra supported source families |
|---|---:|---:|---:|---:|---:|---:|
| All | 27,145 | 11,176 | see receipt | see receipt | 3,459 | 2,973 |
| RDKit NP >0 | 1,181 | 1,151 | 886 | 861 | 609 | 374 |
| RDKit NP ≥1 | 465 | 456 | see receipt | see receipt | 250 | 197 |
| NP >0 Enveda-180 | 231 | 226 | 74 | 62 | 29 | 2 |
| NP >0 GNPS | 911 | 891 | 775 | 761 | 551 | 363 |
| NP >0 MassBank | 124 | 124 | 107 | 102 | 75 | 81 |

No natural-product example family remains after the first draw. Among the 22,938 remaining Enveda-180 families only four have NP-score ≥1 and none of these has a novel exposed-union formula. For NP >0 there, 280 groups across 231 families have median seven raw scans, four supported. Twelve groups are unsupported. Maximum 19 scans, 4 exceed 16. The count of families with possible alternate supported references is optimistic because different library names do not prove independent acquisitions.

Next check physical catalogue presence in the remaining pool. The [exact address assay](2026-12-11_discovery_refit-catalogue.md) and [skeleton uncertainty approach](2026-12-11_discovery_natural-incidence.md) support an efficient exhaustive negative test. A candidate must share a cached heavy-atom skeleton with a target. Scan the pinned skeleton array once and recover all surviving metric keys from physical caches. Count exact witnesses in any group and in native representative positions, unresolved candidates separately. Count COCONUT/LOTUS, PubChem and literature flags only on witnessed rows. Include the actual formula availability and distinction between true metric identity and source flags. No new molecular computation. Predict <20 COCONUT/LOTUS positive families of the 231 and <30 without any catalogue key witness, with most NP-like absences outside Enveda. Do not read predictions or any issued-owner catalogue labels. The census will not assign a new panel.

CPU-only, 2 CPUs 6 GiB 42s. Floor ~2 CPU-s/.25 GiB anonymous plus selective key and signature maps from 37971. Forecast ~4–13 CPU-s (.0037 CPU-h), .7 GiB anonymous plus 4.7 GiB total mapped RSS. Profile one eighth of the narrow metric-key reads, release maps and reuse the same results in the full count. Focused fixtures 2 CPUs 3 GiB 25s.
