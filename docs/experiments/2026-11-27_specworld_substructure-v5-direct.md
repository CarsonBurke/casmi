---
date: 2026-11-27
line: specworld
arm: substructure-v5-direct
status: completed
result: Legacy rescues 66/74 NP500 and 25/34 H1 misses. Direct Tanimoto R@128 .51729 W1 disjoint, .73760 NP500, .76324 H1, with archived perm .09716 and rho .28417. Both SwapGuard gates missed.
topics: analogs, retrieval-recall, shortcut-leakage
code: scripts/specworld/substructure_direct.py
scratch: data/tmp/specworld_substructure_v5_20261127/direct/
---

## 2026-11-27 · Frozen miss positions and parameter-free exact analog retrieval

Join the v4 source-adjusted query tape to the signed Stage-1 rescue ledgers on physical query identity. The measured spectral channel top-128 counts are overlapping stand-alone shortlist replays, not a source ablation of the legacy parent candidate generator. The held legacy nominee selectors use frozen Kin2 or Omni-total scores and do not directly consume PubChem SID counts. Do not read a SID feature table. H2 stays sealed.

| First v4 truth rank among misses | NP500 (74) | H1 (34) |
|---|---:|---:|
| 129–256 | 22 | 8 |
| 257–512 | 22 | 10 |
| 513–1,024 | 12 | 7 |
| 1,025–2,048 | 12 | 5 |
| 2,049–4,096 | 5 | 4 |
| 4,097+ | 1 | 0 |
| Median | 412.5 | 463.5 |

Legacy retained 66 of the 74 NP500 misses and 25 of the 34 H1 misses. Among these legacy recoveries, either inverse head retrieved 61/66 and 21/25, Omni likelihood 63/66 and 23/25, and the separate analog score 28/66 and 12/25. The measured spectral-channel union reached 65/66 and 25/25. The remaining NP500 truth crossed the actual Kin2 cutoff via the stable tie rule, with nominal rank 42 and worst tie rank 258. There is no direct SID-only nomination in those frozen selectors. The tapes cannot isolate upstream parent-generation effects.

Compare exact Morgan r2/2048 Tanimoto to each query's existing top-eight same-adduct, V4-admitted, leave-self/copy-disjoint spectral library analogs. Use normalized nonnegative archived spectral similarities as weights. Report a frozen top-one donor control. Donors used for the archived perm and fixed-right replay must come from that wrong acquisition's own role tape. No trained coefficients or source flags enter this arm. Predict strongest gains on the close-donor miss subset, with weaker full-panel recall from analog-only ties and missing contexts.

The CPU pass reads up to 2.12 GB of packed bits in slices and does at most 8.26M × 8 × 32 binary-word intersections/unions before re-used query formulas. It opens the archived guarded donor bank, reads existing cached Morgan keys and retains only query placement tapes. Use 3G host, two CPUs and a three-minute cap, based on comparable whole-slice resource reads.

## 2026-11-27 · CPU diagnostic

Job 28307 scored all 8,261,601 drawings in 14.26 s in process. It matched all 3,390 v4 whole-slice query roles. Missing donor contexts generate tied zero scores with the established expected-tie evaluation policy. Their eligible queries remain in recall and MRR denominators, while constant-score swaps cannot contribute a finite rho.

| True-formula R@128 | Direct weighted | Top-one donor | V3 pure | V4 source-adjusted |
|---|---:|---:|---:|---:|
| W1 | .59164 | .54513 | .71784 | .77485 |
| W1 donor-disjoint | .51729 | .47523 | .66900 | .71921 |
| NP500 | .73760 | .73210 | .82200 | .85200 |
| H1 | .76324 | .71129 | .77273 | .77922 |

Direct weighted Tanimoto supplied 8.48 NP500 and 10.21 H1 top-128 credits within v4's 74 and 34 misses, including fractional tie credits. Top-one donor supplied 11.48 and 6.21. On fixed NP500 K64, weighted Tanimoto gave right .29140, archived perm .09716, fixed-right archived acquisition replay .11937 and median rho .28417. Top-one gave .26564/.10218/.12161/.14492, respectively. Both had 379/500 finite paired queries and missed .095/.12. H2 stayed sealed.

[Direct report and tied recall](../../data/tmp/specworld_substructure_v5_20261127/direct/report.json)

The lead requested keeping the direct read as an additive channel after the v5 fit. Reuse the same V4-embargoed reserve, spectrum evidence and candidate slate as the v4 source calibration. Prepare one additional exact guarded weighted-Tanimoto value per signed candidate without changing the reserve query encoding. Fit the coefficient on that reserve only and keep the pure native v5 and v5-plus-source comparisons independent.

## 2026-11-27 · Independent reserve additive result

Weighted Tanimoto gave seven definite NP500 hits and ten definite H1 hits among v4's misses. Top-one gave ten and six, respectively. The weighted arm used 21 s scoped elapsed time and 1.21 GiB anon.

The [v5 listwise comparison](2026-11-27_specworld_substructure-v5-listwise.md) fit the raw weighted channel once on the 352 competitive reserve acquisitions. Joint source and direct gave .92200 NP500 versus .92000 for source alone, .84297 W1 donor-disjoint versus .84472, and .73377 H1 versus .74675. The source-free additive fit gave archive perm .095269 and matched rho .28682. Direct swap replay used each wrong acquisition's guarded donors.
