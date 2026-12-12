---
date: 2026-12-12
line: discovery
arm: raw-measurement-loss
status: running
result: unknown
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
