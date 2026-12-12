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

### 2026-12-12 · Catalogue evidence and chemistry stress candidate counts

38782 passed three fixtures. 38788 [inventory](../../data/tmp/discovery_prospective_capacity_20261212/inventory.json) SHA-256 1e7715beb3dbf76c08ca14dcf283f275df2612e3fe825358086cbcdd82fa474a. 32,223 distinct owners over 32,545 groups, 37,335 skeleton candidates (3,774 with a native key, 1,105 unresolved after exact cache). Distinguish 36 unconfirmed misses and 909 groups with at least one unmapped alias candidate even when the true metric key is confirmed elsewhere. Time 7.32 CPU-s/.23 GiB anonymous/2.75 GiB RSS, 5.70 GiB including cache. Earlier table detail for novel vs FIT / TRAIN formula capacities was 4,708 / 4,347 overall and 412 / 406 for NP ≥1.

| Remaining source | Groups | Key present | No matching key | Unresolved presence | COCONUT/LOTUS witness | Literature flag | ≥550 Da |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 32,545 | 31,080 | 1,429 | 36 | 1,450 | 3,331 | 588 |
| E180 | 27,487 | 26,478 | 1,003 | 6 | 5 | 412 | 0 |
| NP >0 E180 | 280 | 273 | 7 | 0 | 0 | 0 | 0 |
| NP >0 GNPS | 1,173 | 1,002 | 166 | 5 | 752 | 877 | 372 |
| NP >0 MassBank | 131 | 111 | 15 | 5 | 81 | 108 | 9 |

NP >0 in E180 has no uncertain aliases but zero measured NP-database membership or heavy support. The [historical NP-head mask](2026-11-21_kaggle_the-np-head-read-and-the-hidden-population-s-joint.md) observed .390 of .510 credit on queries whose first answer was NP, not an estimate that 76.5% of truths are NP. Its conditional .14 [.078,.228] E180-like mixture assumes the archived implementation's NP-head rates transfer within source. The same analysis moved its center to .04 when thinning those rates by 15%. This suffices to reject an unqualified E180 validation score. It cannot select a point weight for the NP-like subset. The [acquisition control](2026-12-11_board_acquisition-shift.md) independently warns against extrapolating from visible rehearsal copies.

Before any additional assignment, investigate GNPS and MassBank as an external chemistry stress, with deliberately different instrument support. Existing [D1 protocol](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md) splits PubChem literature ≤10 vs >10 on verified COCONUT/LOTUS members. Read exact count for authenticated physically matching catalogue rows only via their DB addresses. Keep the maximum over NP witnesses and distinguish absent rows from confirmed members having zero publications. Preserve unindexed answers and other NP-like listed molecules. Require NP >0 or NP membership, formula outside all previously declared measured or exposed formulas after dropping formal charge suffixes, complete metric resolution for presence and no uncertain alternative NP witnesses in low-literature or non-NP cells. Temporarily include ambiguous metadata in diagnostics but report its exclusion before allocation. These chemistry rules are applied after the physical source lock by the custodian. Predict ≥500 independent family-and-formula controls including ≥60 unindexed, ≥100 weaker and ≥100 stronger NP witnesses. No selection, release, score read, reserve access or GPU.

2 CPUs 6 GiB 40s, minimum one scan of the screened catalogue skeletons, cached keys on the narrow NP rows, inverse row-map verification and a projected count read, ~3 CPU-s/.28 GiB plus mappings. Forecast 5–12 CPU-s (.0034 CPU-h), .65 GiB anonymous and 2 GiB peak RSS plus file cache, release catalogue maps before authenticating the DB. Focused fixtures 2 CPUs 3 GiB 25s as above.

### 2026-12-12 · Preflight chemistry and independent roster shield

38827 passed four fixtures. 38829 [chemistry projection](../../data/tmp/discovery_prospective_capacity_20261212/transport.json), SHA-256 39b41bae98e968b7cdcce5dd4ef21abf64dd1bb642e7216f486d93895913c049. 4.69 CPU-s/.20 GiB anonymous, 1.04 GiB RSS. GNPS/MassBank together contain 1,916 groups meeting the NP score or membership criterion. 1,064 novel formula strings became 1,063 after dropping charges. 45 ambiguous outcomes or potential NP alternatives have been quarantined. This leaves 1,018 groups in 785 families and 914 formulas, maximum independent matching 777. Individual strata upper bounds are 96 genuinely unindexed controls, 247 weaker NP members, 327 stronger NP members and 146 other listed controls. 33 groups have no currently supported carrier and 68 no own formula group, including 60 of the 126 unindexed. 371 have mass ≥550. These remain in candidate accounting. Literature counts used the public structures table's actual pc_literature via verified inverse addresses. No assigned queries.

A reference-library collaborator needs an opaque embargo to avoid contact before any further pilot. Export one byte per corpus ID with every family touching a currently eligible control prohibited, covering all potential future subsets before acquisition contact screens. Include unresolved family IDs too. This complements existing assignment and H2 vetoes. No candidate roles or labels. Cost floor imports .3 CPU-s/.13 GiB, expected .6 CPU-s/.20 GiB. 1 CPU 2 GiB 15s, zero GPU.

### 2026-12-12 · Physical contact controls

38838 issued [Boolean cover](../../data/tmp/discovery_prospective_cover_20261212.npy) SHA-256 518cb14ddd0901c30a54f9efbb67a2b404866cb63672ecddccd1c57e9fedf7b4, denying 46,546 of 274,194 corpus IDs including unresolved components. .59 CPU-s/.24 GiB RSS. Different sources with a known same-owner spectrum can still be mirrors. For the 1,438 and this stress candidate set compare every other-source high-resolution registered-carrier reference with the raw query. Use the same registered and processed predicates as 38702 and conservatively include ≤3 equal-count peak matches. Close reference-to-reference and query links through all physical spectra under that owner. Report how many have any surviving reference and how many with like polarity or adduct, without issuing them to scoring. Predict at least 10% of initial and 15% of stress upper-bound candidate controls lose all reference support through the direct test. Repeat the 38702 copy check on all stress candidates against TRAIN, initial development and other families, exclude hits and report losses before any proposed study/repeat draw. Count all acquisition qualifiers without making quality, carrier or mass admission cuts. Predict <5% lost to direct TRAIN contacts. No response data.

CPU 2 workers 6 GiB 55s. Floor .002 CPU-h for source-page checks, raw input projection and the 37681 verified block pass. Predict ~12–24 CPU-s (.0067 CPU-h), 1.25 GiB anonymous / 5 GiB mapped RSS from 38654 + 38702. Profile query and donor coordinates before scanning. Fixtures 2 CPUs 3 GiB 25s, 1–7 CPU-s. No GPU.

### 2026-12-12 · Open-library alias shield

For supplemental donor work, extend the existing 38838 candidate veto across the open library by exact metric-key and raw-annotation alias closure. Union H2 mask, all pretrain source owners, all non-FIT owner roles from the existing 100,211 and known historical exclusions, with no direct reserve reads. This mask controls identification aliases. It does not certify all external scaffolds, near neighbours or recordings. Do not give consumers individual reasons for exclusion. Floor one pass through ~414k groups and sparse connected components, .4 CPU-s/.20 GiB. Forecast 1–4 CPU-s (.0012 CPU-h), .65 GiB RSS, 2 CPUs 3 GiB 22s. Zero GPU.

### 2026-12-12 · Alias closure outcome and two scope-specific controls

38859 issued [supplemental training shield](../../data/tmp/discovery_prospective_library_cover_20261212.npy) SHA-256 7ebaa3e973ac62241dffe2da38fa42eef7f1abce7fc06df40167aa02d24fa111. 279,049/413,901 library IDs denied after a corpus family pass then raw and metric-key closure. .73 CPU-s/.52 GiB RSS. For historical inference with permissible external C1 support, retain all hard broad, H2, non-FIT and pretrain prohibitions and alias closure, but remove the extra discretionary historical-control and extended family expansion. The first 1,438 stay covered, including their W1 overlap. Separately diagnose training safety under an even stricter closure where every corpus group with a member outside FIT gets prohibited. No role breakdown exported. Estimate .8–2 CPU-s, .55 GiB RSS vs prior .73 CPU-s/.52 GiB. 2 CPUs 3 GiB 22s as before.
