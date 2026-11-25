---
date: 2026-11-24
line: analog-ctx
arm: guarded-coverage
status: completed
topics: analogs, eval-protocol, metric-key, shortcut-leakage
result: "Among guarded top 25 hybrid donors, cosine ≥.6 coverage was 444/500 np500, 628/688 clean_z, 134/171 z_np and 148/154 H1. Six matched ions reduced counts to 316, 405, 80 and 101."
code: scripts/analog_ctx/coverage.py
scratch: data/tmp/analog_ctx_20261124/coverage
---

## 2026-11-24 · Guarded analog coverage

**Question.** How often can the serving index supply spectral analogs after a joint evaluation embargo, and how much of that coverage contains both shifted and unshifted ions?

**Prior evidence.** `casmi.records find analogs` found [P9](2026-11-12_legacy_november-6-p9-site-aware-analog-transfer-v1-no-increment.md), which tied the leading rival on 76% of groups using four analogs and a local-environment difference mask. The [judge bank](2026-11-19_legacy_judge-analog-channel.md) found shift matches for 58.2% of donor rows under its older C1-aware retrieval protocol. The [channel probe](2026-11-21_kaggle_channel-transfer-probes-design-and-power-cpu-only.md) measured an NP non-member analog ablation of −.105 [−.153, −.058]. The [simdata guard](2026-11-24_simdata_guarded-populations.md) supplies the audited joint outer keys and physical-copy rule. `casmi.records find 'modified cosine'` found the existing netseed greedy cosine and the [.6 query-network study](2026-11-21_legacy_m1-how-related-are-the-query-sets.md), whose reference universe was other queries.

**Prediction.** Among the top 25 entropy-hybrid donors, at least one modified cosine ≥.4 for 45–75% of np500, 30–65% of clean_z, and 65–90% of H1. At least one ≥.6 for 10–35%, 5–25%, and 25–60%, respectively. At least 25% of each panel has a compatible donor with both a uniquely direct and a uniquely shifted query peak. Withholding recovered references at Morgan r2/2048 ≥.70 reduces the ≥.6 coverage more on H1 than on np500, whose registered guard already removes close series members.

**Method.** Reuse the sealed np500, H1 and 688-query clean-z rosters from simdata, and report the 171-query z_np subset. Apply the signed 18,969-key union to the corrected library identity mapping including extension drawings, apply the signed series and whole-source physical scan exclusions and registered processed copies, then close over n≥1 acquisition mirrors and external release direct copies. Pass excluded physical rows to the published entropy index before top-K selection. Count distinct metric keys. Compute exact greedy modified cosine with unit-normalized square-root intensities at 20 mDa on the selected hybrid acquisition pair per donor. Report counts for K=1/3/5 at both thresholds and for the top-K roster. These threshold counts are conditional on the entropy search and its acquisition choice. Measure the profile after removing returned analogs at truth Tanimoto ≥.70/.80/.90; these counters receive no replacement donors. Localizing shifts require the same singly charged monomer adduct and compatible formula and measured precursor differences. Retain both differences for the localization comparison.

**Compute forecast.** CPU only, zero GPU-s. Bound to four CPU workers and a 4 GiB cap. Predict 0.14 CPU-h and 1.4 GiB peak anonymous RSS. The minimum is about 0.05 CPU-h and 0.45 GiB for the published mmap index queries, the metadata/key join and mirror components, and exact cosine only on at most 33,550 admitted winning pairs. Extra work includes cold file pages, spectrum preparation, worker IPC and receipt hashing. Use a 6-minute limit to accommodate variability across the three batches of index searches.

### 2026-11-24 · Runtime correction during job 24889

The sealed query sets contain 3,569 + 2,173 + 1,997 = 7,739 acquisitions. The old judge analog bank measured 1,348 CPU-s for 6,759 acquisitions, giving a 1,543 CPU-s estimate before panel-specific peak density and index memory traffic. The first search used about 590 CPU-s before yielding its first panel. The initial .14 CPU-h / six-minute bound underpriced the search. Revised forecast .55–.80 CPU-h at four workers, minimum unchanged for a better indexed implementation, with a wall cap of 18 minutes under the observed CPU shares. No change to the query roster, exclusion mask, comparisons or thresholds.

### 2026-11-24 · Primary coverage read

| Panel | Queries | Top-K ≥ 1 / 3 / 5 | Cosine ≥.4, K ≥ 1 / 3 / 5 | Cosine ≥.6, K ≥ 1 / 3 / 5 | Any unique direct and shift in one pair |
|---|---:|---:|---:|---:|---:|
| np500 | 500 | 499 / 499 / 499 | 496 / 490 / 486 | 444 / 412 / 406 | 400 |
| clean_z | 688 | 688 / 688 / 688 | 686 / 679 / 678 | 628 / 599 / 578 | 502 |
| z_np | 171 | 171 / 171 / 171 | 169 / 165 / 164 | 134 / 121 / 111 | 136 |
| H1 | 154 | 154 / 154 / 154 | 153 / 153 / 152 | 148 / 142 / 138 | 108 |

The coverage build (mlq 24889) blocked 407,938 of 2,187,858 library rows, including copy closure from 407,015 seeds, with 18,805 owners blocked by exact or legacy identity. The direct copy search found 3,632 rows for the np500 bench acquisitions and zero for H1. No returned donor had its query's key or addressed a blocked row. Removing recovered donors with Morgan Tanimoto ≥.70 changes K≥1 / cosine≥.6 counts by 0 / −3 / −1 / 0 in panel order. H1 has the highest .6 coverage at 96.1% and averages 13 scans per query. The weak radius effect and unexpectedly high similarity can arise when a sparse spectrum hits common peaks in unrelated structures. Before interpreting breadth, read the already written donor rows with the netseed six-matched-peak rule. Expect the ≥.6 fractions to fall by at least 20 percentage points on np500 and z_np. This is a sub-second projected, grouped count with zero GPU-s and under 250 MiB anonymous memory.

The job used 1,300.94 CPU-s (.361 CPU-h), 2.759 GiB peak anonymous and 3.804 GiB peak inclusive. CPU cost exceeds the .14 CPU-h registration. The [bitwise parity profile](2026-11-24_analog-ctx_entropy-parity.md) profiles the dominant search.

### 2026-11-24 · Six matched ions

| Panel | Queries | Top-K ≥ 1 / 3 / 5 | Cosine ≥.4, K ≥ 1 / 3 / 5 | Cosine ≥.6, K ≥ 1 / 3 / 5 |
|---|---:|---:|---:|---:|
| np500 | 500 | 381 / 326 / 294 | 374 / 315 / 280 | 316 / 250 / 221 |
| clean_z | 688 | 470 / 382 / 328 | 464 / 373 / 312 | 405 / 299 / 251 |
| z_np | 171 | 113 / 91 / 83 | 108 / 85 / 72 | 80 / 54 / 43 |
| H1 | 154 | 110 / 99 / 89 | 110 / 96 / 85 | 101 / 87 / 78 |

The .6 fraction dropped by 25.6 points on np500 and 31.6 on z_np. The direct/shift counts in the primary table use exclusivity on the query side. The mapped-fragment arm also requires each donor ion to have one interpretation.
