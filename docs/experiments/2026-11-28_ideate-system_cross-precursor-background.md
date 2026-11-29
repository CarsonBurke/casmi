---
date: 2026-11-28
line: ideate-system
arm: cross-precursor-background
status: completed
result: '0/5,714 signed W1/H1 scans supply any centroid beyond precursor+2 Da. Max excess 2.000 W1 and 1.984 H1. A >10 Da background-witness policy has zero support before any recurrence or RR read; censoring resolves the failure.'
topics: instrument-shift, spectrum-density, eval-protocol, forward-model
---

## 2026-11-28 · Prediction before reading

On signed archived W1/H1 scans, use common high-res singly charged monomer adducts only and fix source, instrument domain and ionization mode. A witness peak is at least .01 of its scan base peak and at least 10 Da above the measured precursor. For ordinary peaks at least 3 Da below precursor, require a mass within .006 Da of witnesses on three other owners, in three different 10-Da precursor bins. For W1 also exclude the target's signed owner family from witnesses. Treat this as an archived transductive *diagnostic*, with no training or release inference. Evaluate four preregistered shifts ±.027 and ±.039 Da on the same eligible peaks. Collapse multiple hits on a peak and count the maximum matched TIC fraction in each owner across its native scans. Compare the number of owners with at least 2% TIC in one scan, and compute perfect top-five promotion under that availability cap on archived W1 C1/C2 (.16/.45) and historical H1 K128. Bind labels only for the outcome report. No actual peak removal or scoring.

Predict that at least one W1 below-precursor owner receives a recurrence witness with ≥2% matched TIC (P=.75), that W1 coverage exceeds the mean mass-shift control (P=.70), and that the same-source W1 top-five oracle is below +.01 (P=.75). If even the upper bound of that oracle is below .01, rule out this recurrence trigger as a stand-alone +.01 lever on the archive. Positive witnesses are inconsistent with ordinary fragment-origin assumptions but may arise from misrecorded precursors or recurring legitimate fragments elsewhere. Competition preprocessing censors above-precursor products, so a release policy would need an independently admitted reference/witness bank or a different observation.

The floor is one projected acquisition metadata read, 6,279 sparse spectral gathers and sorted mass searches on eligible peaks. Expect 3–25 CPU-s, .3–.7 GiB RSS excluding cache. Queue one CPU at priority 2 with 2 GiB cap given large mmap files. H2 sealed, zero fits or GPU.

## 2026-11-28 · Censoring read

On 4,046 W1 and 1,668 H1 admitted physical scans, there is no centroid more than 2 Da above recorded precursor, regardless of intensity. Maximum excess is +2.0000 Da on W1 and +1.9844 on H1. The witness and all four shifted controls have zero eligible background signals. Exact C1/C2 regret coverage is zero. There is no population extrapolation required for this deterministic preprocessing constraint.

The two predictions of a positive witness and true-offset enrichment missed. The small ceiling prediction held trivially. Brier .372 on three calls. The source docs used above-precursor censoring, and I assigned positive probability to raw archived peaks beyond the cutoff without verifying the array contract first. That assumption drove the miss. The strict witness route needs approved uncensored acquisition or independently observed blanks. The archive cannot tell whether below-precursor positive recurrence is due to backgrounds or ordinary chemistry.

Priority-2 CPU jobs 29910–29911 completed the comparison and the subsequent cutoff check. The latter used .54 process CPU-s and .326 GiB RSS. [Code](../../data/tmp/ideate_system_20261128/background.py) · [Signed cutoff receipt](../../data/tmp/ideate_system_20261128/background.json)

Failure locus: data. Both input stores censor the positive negative-control peaks required by the proposed observation mechanism.
