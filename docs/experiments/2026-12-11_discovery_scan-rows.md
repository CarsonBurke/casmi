---
date: 2026-12-11
line: discovery
arm: scan-rows
status: completed
result: "38124–38127. All 530,024 TRAIN scans, 72,474,266 positive entries. 69,114 fit and 17,532 receiver owners have ≥2 scans. Four-scan equal-mean, equal-CE example separates by centered covariance +.0625 vs −.0625."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/scan_rows.py, scripts/discovery/scan_rows_issue.py
scratch: data/tmp/discovery_scan_rows_20261211/
---

## 2026-12-11: scan-rows (discovery)

### 2026-12-11 · Before measurement

[38118](2026-12-11_discovery_energy-grade.md) found an unresolved +.001281 over catalogue with signed collision energy moments. [38122](2026-12-11_discovery_isomer-exchange.md) measured 313/438 reciprocal assignments correct but only 118/438 both individually correct. The [spectral alignment stack](../ideas/spectral-alignment-stack.md) motivates learning which ions appear together. [SpecUni](2026-11-30_specuni_incontext-v1.md) combined several changes in a library experiment. Here prepare only the approved query's own rows. No previous scan-rows record found.

Use [approved TRAIN scans](2026-12-11_board_panel-spectra.md), [fixed roles](2026-12-11_board_panel-nested.md) and [energy assignment pins](2026-12-11_discovery_energy-moments.md). The issuer may open the signed measurement stream and label-blind assignment only. It verifies each physical scan and owner against the role before publication. Issue one CSR per role, independently signed. No outcomes, target fields, source metadata, CE labels, scan reassignment, row augmentation, holds or learned quantities. Preserve every physical scan. Nominal fragment and nominal loss occupy separate 1,024-bin halves. Round half up, pooling all higher nominal masses in bin 1,023. For singly charged intact region above precursor minus .55, retain .2 amplitude. Loss assumes charge retention and a difference greater than .55 Da. Sum intensity within each bin, take the square root, normalize every complete scan to unit L2 and supply all scans with equal weight. No top-k truncation. Repeated and stepped acquisitions remain their own measured rows.

Synthetic proof at precursor 300, protonated, energies 10,20,30,40. Equal-intensity peak sets 60/90, 140/180, 140/180, 60/90 versus 60/180, 90/140, 90/140, 60/180 must have identical pooled original features, first CE moments and mean rows. Centered covariance of columns 60 and 90 should be +.0625 versus −.0625. This is a representational claim, with no prediction of rank gain here.

Predict >85% of each role has two or more scans. Expect 65–120 million active columns over both roles, median 5–8 scans per owner, fewer than 1% of multi-scan owners with all scan vectors identical. Measure scan, token and overflow counts, exact repeat geometry, unit norm error and memory per contiguous 1,024-owner block with a worst-case upper bound for arbitrary batches. No empirical fit labels or capsule outputs.

Budget .08 CPU-h and zero GPU. Synthetic checks under cpujob 1 CPU 2G 35s, expect 2–8 CPU-s/.58 GiB RSS versus .9 CPU-s/.25 GiB imports. Profile eight real blocks in the streaming production pass. Mandatory work includes one verified pass through the 87M ordered peaks, two monotone binning passes per scan, bounded role routing, writes and hashes. Forecast 6–20 CPU-s and 3.6 GiB mapped RSS, <1.2 GiB anonymous, minimum 3.2 CPU-s and .26 GiB anonymous from 38102 plus the CSR payload. Use cpujob 2 CPUs 6G 49s. Read each release independently with exact signed pair hashes and column checks. Estimate 1.5–6 CPU-s and 1.3 GiB RSS vs .8 CPU-s and the largest role bytes mapped, cpujob 1 CPU 3G 24s.

### 2026-12-11 · Synthetic proof and measured release

38124 passed all 15 [synthetic tests](../../tests/test_discovery_scan_rows.py) including independent histogram calculations, corruption of the other role, substituted scans, overlapping rosters and the four-scan example. In that example the original 65,536 pooled coordinates agree exactly, the energy channels are all zero and the new means agree. The four nonzero nominal coordinates per scan have amplitude .5. The mean product for fragment columns 60 and 90 is .125 versus zero. Both means are .25, yielding the predicted +.0625 and −.0625 after centering. Comparing just those two columns does not require materializing a full covariance matrix.

38125 profiled 12,203 scans, 1,660,231 entries in .129 CPU-s over the first eight verified physical blocks. The complete [issuer](../../scripts/discovery/scan_rows_issue.py) cost 3.534 process CPU-s, 3.241 GiB RSS and .260 GiB anonymous peak. It walks ascending fragment mass then descending fragment mass for ascending loss. Contiguous duplicate bins coalesce without sorting. It verifies each scan and owner against the predeclared physical pairs in the relevant role before writing. 38127 independently verified both [loader](../../scripts/discovery/scan_rows.py) releases from the prescribed role pins, CSR bounds, token ordering and unit norms. This took .898 process CPU-s, .729 GiB RSS and .126 GiB anonymous peak. The signed arrays are read-only memory maps. No GPU, label or model access. No protected inputs.

| Measured property | [Fit](../../data/tmp/discovery_scan_rows_20261211/fit/receipt.json) | [Receiver](../../data/tmp/discovery_scan_rows_20261211/receiver/receipt.json) |
|---|---:|---:|
| Owners | 70,902 | 18,038 |
| Physical scans | 424,020 | 106,004 |
| Owners with ≥2 scans | 69,114 | 17,532 |
| Of these, identical rows throughout | 2 | 0 |
| Scans per owner, minimum / median / p90 / p95 / p99 / maximum | 1 / 4 / 10 / 15 / 27 / 498 | 1 / 4 / 10 / 15 / 26 / 182 |
| Entries per scan, same quantiles | 1 / 100 / 325 / 370 / 440 / 927 | 1 / 100 / 323 / 369 / 438 / 790 |
| Total entries | 57,987,758 | 14,486,508 |
| Fragment / loss events pooled above nominal 1,023 | 30 / 277 | 4 / 9 |
| Largest absolute squared-norm error | 1.002e−7 | 9.142e−8 |
| Array bytes | 468,145,064 | 116,956,568 |

Each scan has at least one strictly positive coordinate. Median scans per owner were 4, below the forecast. The nonzero channel counts lie in the forecast interval. The maximum 498 scans in an owner makes padding every owner to that width wasteful. In contiguous 1,024-owner blocks including the short tail, fitting scan count has median 6,080 and maximum 6,829. Receiver median is 5,981 and maximum 6,346. Keeping just the physical rows, dense BF16 consumes median 23.75 and 23.36 MiB respectively, with maximum 26.68 and 24.79 MiB. Index and value pairs in the signed sparse representation consume median 6.39 and 6.33 MiB. The 1,024 largest distinct owners require 40,872 and 22,870 scans, or 159.66 and 89.34 MiB dense BF16. Across the complete roles the corresponding dense BF16 storage would require 1,656.33 and 414.08 MiB. These are layout calculations, excluding gradients and other activations. Batch order and repetition of padding owners can change the sizes.

Use `scan_rows.load().for_fit(pairs)` on exactly one approved complete sorted uint32 pair array. The loader opens only that role. The caller gets `owners`, `owner_offsets` into scans, `indptr` into tokens, `indices`, `values` and `sha256`. No scan IDs or acquisition labels are model fields. Producer and consumer keep every original scan in ascending physical order within owner. No weighting other than equal scan inclusion and per-scan normalization is present. Nominal bins lose fine mass distinctions. Covariation can reflect shared acquisition settings as well as structure. This release cannot quantify any scoring effect.

* Fit receipt `21e57120f2f7f62168377e6868dde86ccb18b5d7c4ae55700fc6c074e8bf423e`
* Receiver receipt `4a049a3116da025c279a278ad14e18997f9010db784140baebe2701b4e327021`
* Loader `8afb7d1cb7077648508cc9e7786aa1153469b91637ecb5eda0439f7556979ca7`
* Issuer `352e49f85ff3d543e247cfd1f8b4b840d774acf1b2e339b7ae2c368d76bfeb8c`

Repeat the synthetic fixtures once more with the final receipt constants under the previous budget.

### 2026-12-11 · Final consumer pins

38130 passed 15/15 synthetic fixtures with final receipt constants. Formatting and lint checks pass on the producer, consumer and tests. Both experiment headers validate through the records parser.
