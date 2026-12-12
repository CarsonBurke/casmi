---
date: 2026-12-12
line: discovery
arm: reference-odds
status: completed
result: "39141 pre-128 reference likelihood +.02277 [.01584,.03001] RR on 1,438 alternate, +.00394 [−.00524,.01524] on 845 historical and −.00589 FIT control. 92 admitted exact .571→.942."
topics: library-matching, retrieval-recall, eval-protocol, shortcut-leakage, inverse
code: scripts/discovery/reference_odds_fit.py
scratch: data/tmp/discovery_reference_odds_20261212/
---

## 2026-12-12: Can measured spectra move exact candidates before the physical cutoff?

Records search for observed-early, analog-memory, source-held, reference odds and reference likelihood found [39009](2026-12-12_discovery_raw-references.md), [38931](2026-12-12_discovery_observed-early.md), [the FIT assay](2026-12-12_discovery_analog-memory.md). At fragment similarity ≥.70 with at least four matched peaks, 66 of 78 best keys were correct on 1,438 alternate, only 16 of 107 historical and zero of 43 FIT-only prospective. A common hard gate would transfer poorly. At least 15 true strong alternate keys were admitted but previously lost by 128. Forecast +.010 RR@25 alternate against the full early gate, +.003 from before vs after 128, −.003 historical because reference access is suppressed and high-similarity isomers survive. Expect a measurable opportunity cost on prospective FIT-only no-exact control. These are exposed diagnostics, never a blind score.

Train a physical measurement likelihood using only approved 424,020 FIT scans. Hold the complete first source of each multi-source identity out of all donors, draw natural negatives by the same procedure from a fixed subset of single-source owners. Match by observed polarity and precursor ±10 ppm without composition. Reject processed copies and mirrors across whole acquisitions, including same-owner transitive components, and remove source siblings. Inputs are pairwise coincidences, counts, entropy, carrier and mass error aggregated on each identity alone. No labels, provenance, candidate inventories, corpus identifiers or masking flags enter features. Train with an explicit outside state and equal total available/unavailable weight. Include a no-answer view for positives with competitors by deleting the positive after measurement. Keep the base negative features identical. Recover energy from log density vs the outside state and the odds of access to any measured identity. Compare availability .01, .04 (primary), .15. Integrate by adding posterior mass before top 128 under the signed early scoring law, splitting over physical representatives and retaining the unrepresented outside state. Late control limits conditionally available candidates to the original prefix without changing prices.

Authenticate the entire prediction collection before opening any grade material. Evaluate paired reciprocal rank at 25 and support, first, retained counts. Use the prior .85/.15 historical mixture and all 1,438 prospective with old authorizations only, plus train-and-v13-clear sensitivity. No reads of 992 owners or the proposed future cohort. The inference tapes have already been contact screened and are barred from training. No public or hidden leaderboard extrapolation.

CPU-only index and low-dimensional likelihood estimation, no neural training. Forecast 11–23 CPU-s profile on ~400 distributed owners, 45–110 CPU-s (.031 CPU-h) complete fit, 35–65 CPU-s issue and 12–28 CPU-s read. Analytic floor one authenticated metadata and packed peak pass, one measured-pair pass and grouped matrix-vector solve (~10/30 CPU-s), then one early score pass and grouped sparse updates (~21 CPU-s) and one owner read (~8 CPU-s). Profile expected 1.3 GiB anonymous and 3 GiB RSS vs .7 GiB plus source mappings, fit 2.5 GiB and 5 GiB with tiled donors, release 2 GiB and 5 GiB with score mappings, read 1.4 GiB and 3 GiB. Use cpujob 2 CPUs, 6–8 GiB including page charge. Zero GPU-s.

### 2026-12-12: Measured costs

39084 profiled the complete FIT extraction path on every 32nd selected owner. 389 owners, 87,347 scan pairs, 4,223 contacts removed, 4,428 keys, 38 supported positives, 36 with rivals. Peak 1.72 GiB RSS, .82 GiB anonymous and 8.89 CPU-s incl imports. Full cost projected 2.8M pairs and ~140k keys, 2.7 GiB anonymous and ~5 GiB RSS, 58–108 CPU-s including family-disjoint query checks and convex estimation. Use 2 CPUs, 7 GiB and 136s wall guard with I/O headroom. Keep historical and alternate entirely out of estimation. Family checks reuse the reference axis as unlabeled exposures and measure out-of-fold query behavior only.

### 2026-12-12: FIT result and transfer

39091 used 12,445 FIT queries from 4,253 multi-source identities and 8,192 single-source controls. Held every query's first source out of all rivals. Of 2,336,261 measurements, 192,298 removed after transitive copy and sibling screens. 122,997 candidate key groups, 1,096 supported positives, 918 with rivals and 9,803 natural no-match queries with measured competitors. 1,546 queries had no eligible references. Query-family complement checks ranked 1,086/1,096 supported positives first, 911 above posterior .50 with .04 access prior, 78/9,803 false accepts. The fitted joint outside-state loss dropped from 3,252.15 to 287.18 including regularization in 115 steps. 35.36 CPU-s, 4.78 GiB peak RSS, 1.76 GiB anonymous. The [FIT receipt](../../data/tmp/discovery_reference_odds_20261212/fit/receipt.json) is ea3f99ef968807db4e8953e1ac0b726ecb95525762ffbc459a0b241d132042ca.

The sparse update adds exp(f) / K times prior odds on a normalized control. Split equally among the key's physical representatives. Keep the unrepresented contribution outside the physical outcome space. The signed original top 128 and supported addresses suffice because increments are nonnegative and candidates outside this union cannot overtake any unmodified representative. Recheck exact physical scores for every active original prefix, test against dense updates across all views and priors on a 1/19 owner profile. Forecast ~28 CPU-s profile including reading each signed release once (minimum ~15 CPU-s from file hashes and model load), 1.5 GiB anonymous and ~5 GiB with mapped inputs, under 8 GiB cpujob.

### 2026-12-12: Sparse projection profile

39118 exactly matched all dense prefix checks on 14,087,301 physical positions across the four tapes (4,281,546 historical, 2,591,624 visible, 7,214,131 prospective). 14.47 process CPU-s before final duplicate checks, 2.77 GiB RSS, 1.67 GiB anonymous peak, 7.60 GiB total file charge. .04 posterior ≥.50 for 91 history, 53 visible, 33 prospective control and 87 alternate. These are access predictions. They do not measure precision or true prevalence. Expect 24–45 CPU-s and 2.1 GiB anonymous, ~4 GiB RSS and 8 GiB file charge with the full passes and duplicate checks. Use 2 CPUs, 9 GiB and 75s cap.

### 2026-12-12: Decision closure

39127 issued [four complete views](../../data/tmp/discovery_reference_odds_20261212/orders/receipt.json) pin 83529e19bf2960df2fc831a36b7d37ea9f8c3745fe4f8f5b971444457db95c3b. Reconstructed the signed physical controls from 294,238,427 active prices and 90,560 updates. Top-1 changed under .04 in 109 historical, 46 visible, 29 prospective FIT-control and 55 alternate queries. 21.09 process CPU-s, 4.07 GiB RSS, 1.67 GiB anonymous, 8.55 GiB file-inclusive peak. Open aggregate evaluation of the two prior unsealed development roles only, including 1,367 prospective owners without fit, development or historical-family contacts. No new denominator or holdout claims.

### 2026-12-12: Matched movement, harm and scope

39141 [comparison](../../data/tmp/discovery_reference_odds_20261212/comparison.json) SHA-256 216939463718f11ae9e60e268c9aa352e3eb9cbc9b8dd129e09e1678207de24b. 22.49 CPU-s, 3.05 GiB RSS and 1.69 GiB anonymous peak. 39145 passed all six focused tests, including a finite-difference objective, answer deletion invariance, distinct-peak support and ties against exhaustive selection.

| Exposed raw owners | Early | .01 | .04 | .15 | Late .04 | Paired .04 minus early and 95% family interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Alternate references, 1,438 | .548679 | .569319 | .571448 | .570913 | .566876 | +.022769 [.015844,.030010] |
| Historical .85 members / .15 C3, 845 | .347990 | .357515 | .351926 | .346947 | .352993 | +.003935 [−.005240,.015238] |
| FIT control, same 1,438 | .548679 | .545655 | .542788 | .538641 | .543143 | −.005892 [−.008782,−.003439] |

The alternate primary and timing contrasts survive simultaneous correction over the five paired tests within this view. Before 128 adds .004572 [.001452,.008182], simultaneous [.000524,.008620]. Early first 650 → 689, paid 1,133 → 1,149. Of 97 with a surviving exact reference, 92 had an admitted representative and went from .57145 to .94239. All nine lost to the old cut now enter, eight paid and six first. Five remain physically absent. Of 1,341 without an exact reference, mean .54916 → .54813. In the 1,367 contact-clear sensitivity .54924 → .57333.

Transfer is strongly conditioned on reference availability and negative difficulty. 62/400 GNPS have an exact allowed measurement, 28/300 MassBank, 5/700 Enveda-180 and 2/38 Enveda NP. RR changes +.06378, +.02262, −.00071 and +.02482 respectively, hence just +.00060 across 738 tims controls. On the historical 48 C1, .41377 → .66964. On 559 C2, .40903 → .39208. C3 has no available representative and remains zero. The historical .01 access setting adds .009525 [.001581,.019564] with simultaneous [−.001891,.020941]. No tuning on those contrasts.

Posterior ≥.50 at .04 accepts 74 correct-access and 13 wrong-access alternate, 23 and 68 historical, zero and 33 prospective control. Availability conditioning should distinguish nearly identical rival spectra under actual negative exposure. The historical C2 penalty and FIT control harm show why a match can mislead even where no positive is possible. Custody exclusions set reference availability here. The exercise cannot estimate hidden access prevalence or board gain.
