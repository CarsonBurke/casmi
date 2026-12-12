---
date: 2026-12-12
line: discovery
arm: raw-measurement-loss
status: completed
result: "39756 18.55M of 84.01M positive ions dropped in deployment-only B4 prefix. Affected acquisitions median .116% intensity lost, 12,145 of 47,646 affected owners change retained ion identities, sparse cosine .99830."
topics: inverse, instrument-shift, data-sources, training-recipe
code: scripts/discovery/raw_measurement_loss.py
scratch: data/tmp/discovery_deployment_measurements_20261212/
---

## 2026-12-12 · Stored and original positive-ion evidence

Records search for positive peaks, 512 strongest, ABOVE_PRECURSOR, 95,635,833, raw projection and clipping found [39563](2026-12-12_discovery_prospective-streaming.md) and [the earlier cap comparison](2026-11-20_legacy_full-stored-positive-f-observation-on-the-signed-w1-blockers.md) plus [the loss definition](2026-11-20_legacy_physics-full-stored-peaks-and-censoring-step-1-scope.md). The latter comparison used all stored peaks, which still excludes some of the original raw ions. The exact public census found 95,635,833 additional positive mass and intensity pairs across 538,549 physically indexed raw records. Traditional corpus preprocessing discards peaks above precursor +2 Da, clips the remaining lists to the strongest 512 per scan, sorts by m/z and divides by the largest retained intensity. The raw [deployed acquisition path](../../scripts/discovery/inverse_live.py) preserves every finite positive ion. For [native positive support](../ideas/native-positive-ion-support.md), isolate the issue on explicitly authorized data only.

The sole admissible projection is the acquisition subset retained for the independent [production-only supplement](2026-12-12_discovery_deployment-measurements.md) including the complete pre-clipping guard. Require lead approval and a reviewed release. Using physical indices validated by the custodian, strip every non-admitted raw row before any conversion into model features. For prefix owners receive positive intensities on the original observations. Keep the already-issued public suffix unchanged and never use a synthesized 'raw' view for it. Keep original measured precursor, adduct, collision energies, grouping and tie order. Compare both to the authenticated stored axis. Verify the stored measurement can be recovered by the exact clipping operator for all modified spans. No fit or protected comparison, no raw label reads and no grade-conditioned interventions.

Report exact scan and owner counts, lost ion fractions and intensity in excluded high-m/z and weak-tail components. Count leading peak and 96-tuple support changes, and quantify cosine displacement and support overlap in the complete pooled sparse spectrum. Separate N-free oxygen-rich from the rest, and positive from negative mode. Test the plausible mechanism that most missing peaks carry little intensity, while a few change dominant support or normalized objective substantially. Predict ≥20% of owners affected, median missing raw intensity under 8% on modified lists, and <10% of affected owners with more than one quarter of 96 retained ion identities changing. Expect at least 1% of affected owners with sparse cosine below .95. A null support change cannot establish that weak ions are irrelevant to a reader able to treat all product paths.

CPU only. Stream public source through the registered no-prefetch scanner. Use one disk-local compact positive replacement for changed spans, bounded blocks for feature comparisons and interleaved profiling inside the actual projection. Delete temporary arrays, retain aggregate digest only. Expected 34–76 CPU-s (.021 CPU-h), 2.1 GiB anonymous and 5.4 GiB peak RSS against minimum .006 CPU-h and .9 GiB anonymous for issue authentication, sorted raw span reads, retained support and two encodings. 3 CPU 7 GiB cap 125s allowing native JIT and source contention. Fixtures 1 CPU 3 GiB cap 38s, expected 6–12 CPU-s/.75 GiB vs import / JIT floor ~4 CPU-s/.4 GiB.

### 2026-12-12 · Authorized strata

The lead authorized anonymous deployment-only B4 comparisons after the additional guard. [39679](2026-12-12_discovery_carrier-polarity.md) adds a further veto of inconsistent carrier polarity. Group retained scan evidence by declared polarity and collision energy, and include owner-level effects in groups defined by all scans for each owner. Custodial aggregate 39684 measured 235/1,213 actual test scans with >512 ions, and 418/1,213 with a positive peak above precursor +2.0 Da, up to +2.1846 Da. The stored operator would drop 85,551/400,707 positive ions. The comment in [the original operator](../../src/casmi/data/corpus.py) inferring a hard +2.0 Da cap is therefore too strict. Report both the +2.0 to +2.2 interval and beyond, distinguishing measurements still compatible with this observation from larger deviations. Use anonymous 39684 aggregates only. No query acquisitions in this line.

### 2026-12-12 · 39756 aggregate

39744 fixtures passed. [39756 aggregate](../../data/tmp/discovery_deployment_measurements_20261212/raw_loss.json) SHA `56035816d4a8b2e4eed86686da5429d2238f1ff5f299bbe32dfeb6ad058f122a`. Only [39714](2026-12-12_discovery_deployment-measurements.md), checked against anonymous 39735 observations. All 379,684 physically indexed acquisitions reproduce the stored operator bitwise. External additions kept unchanged. Among 84,011,454 original positive peaks on these rows, archival normalization excludes 18,546,270 (22.08%). Of these, 17,557,894 were removed by the 512 bound, 988,376 by the precursor +2.0 threshold. 754,862 are even farther than precursor +2.2. The latter amplitudes are outside the test geometry reported from 39684. The +2.0 and 512 bounds jointly change 104,089 scan lists, with another two altered solely in ordering or normalization.

| Registered prefix acquisition subset | Scans | Lost support | Excluded intensity per scan | Above +2.2 alone | Peak leader changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 379,684 | 22.08% | .312% | .153% | 386 |
| N-free | 14,993 | 47.62% | 1.721% | 1.101% | 128 |
| N-free ≥4 O | 11,608 | 45.41% | 1.700% | .939% | 97 |
| N-bearing | 364,691 | 21.48% | .254% | .114% | 258 |
| Positive | 267,520 | 22.04% | .399% | .208% | 368 |
| Negative | 112,164 | 22.29% | .105% | .023% | 18 |
| No reported collision energy | 34,343 | 46.36% | 1.195% | .647% | 67 |
| One setting below 20 eV | 30,613 | 4.50% | .630% | .534% | 138 |
| One setting 20 to below 35 eV | 58,161 | 9.96% | .316% | .172% | 100 |
| One setting ≥35 eV | 166,402 | 10.24% | .120% | .055% | 73 |
| Multiple settings | 90,165 | 33.82% | .219% | .004% | 8 |

Affected acquisitions lost median .116% and p95 2.60% total intensity. Among 47,646 affected owners, 12,145 changed the identities of retained ion rows, and only 68 lost more than a quarter of their retained tokens. 21,213 of 4,527,458 previously retained tokens displaced. The exact sparse cosine averaged .99830, below .95 for 263/47,646 (.55%, lower than predicted), including 235 owners with no reported energy anywhere. Of 635 affected oxygen-rich N-free owners, 386 changed support and 29 had cosine below .95. This is a chemistry-specific weakness. Comparison on just the 44,003 affected owners with no measurements above precursor +2.2 gave .99926 sparse cosine, with 38 below .95 and just two losing more than a quarter of the tokens. Thus the biggest raw changes track missing acquisition context or peaks outside the deployment geometry. Neither observation identifies individual contaminants.

This measures displacement under the existing 96-token selector and 640-token sparse encoder. Recovering the distal low-intensity tail without moving the observation bottleneck would leave most novel ion identities unused. Preserve the authorized current deployment issue for its intended study. A future ion reader should expose all positive peaks within instrument support through product-specific matching and distinguish a weak recurring ion from high-intensity unassigned background. No outcome labels, component evaluation or fit used. 39756 used 36.29 total CPU-s, 4.49 GiB RSS, 2.14 GiB anonymous. Streaming including exact clipping replay used 16.47 CPU-s and feature comparison 12.73 CPU-s. 54,612,513 replacement peaks staged temporarily then deleted.
