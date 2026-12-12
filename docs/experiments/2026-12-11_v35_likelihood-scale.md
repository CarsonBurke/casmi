---
date: 2026-12-11
line: v35
arm: likelihood-scale
status: running
result: unknown
topics: forward-model, eval-protocol, likelihood-q, instrument-shift, shortlist
code: scripts/v35/likelihood_scale.py
scratch: data/tmp/v35_likelihood_scale_20261211/
---

## 2026-12-11 · Why do the physical gaps collapse on Direct?

The [difficulty census](2026-12-11_v35_difficulty.md) found median raw winner gap 2.3735 nats over 13,730 training scans with ≥4 candidates, 2.3535 on 2,998 internal measurements and .032 on the 2,053 development scans. [Nomination](2026-12-11_v34_nomination.md) fits measured slates conditioned on acquisition and molecular formula and then issues scores on the Direct roster. [Instrument repair](2026-12-11_v34_domain-transfer.md) restored the missing domain IDs. Search found no algebraic score-scale check across these inputs.

Use fit folds 1–4 and anonymous Direct acquisitions only. No internal zero-fold read, answer file, old rank or label joins, fitting, thresholds, grade or protected data. Verify the same FoldA configuration and physical axes for every term. Check the raw and complete nomination units, fit-only RMS values, frozen coefficients, and recover signed complete deployment scores on 34,615 slots. The raw score should equal the observed weighted log mixture plus .2 times the smoothed log matched probability. Primary contrast raw first minus second on the same scan, keeping widths ≥4. Secondary first vs middle and second vs third, profile positive timsTOF 40 eV near acquisition support, charge, observed energy and candidate precursor ppm. Isolate the contribution of selected shared intensity at fixed matched probability, the common probability of any explained ion, the Gaussian density term, one-sided support, other measured centroids outside that projection, and explicit absence. Do this by the log-mixture divided difference and check the residual. Compare local raw intensity derivative (posterior × observed weight) and nomination contribution of learned intensity coordinates. Separate the effects of peak selection and slate order with measurements on already-issued arrays. Report conditional on ranked candidates and make no causal claim about selection.

Predict matching units to <1e−5 across all observations. Common-support gradients per unit log intensity should differ by less than 3× on comparable timsTOF sources. Expect the large difference among leaders to exceed that between runners-up, and to persist within the near-precursor slice. This would implicate information in the normalized intensity contrasts or unmatched peaks. A large non-reconciling residual, mismatched preprocessing, or missed mass support instead requires correcting the scorer before training. No leaderboard extrapolation.

CPU-only via cpujob. Tiny fixtures 2 CPUs, 2G, 28s, minimum .6 CPU-s/.25 GiB with imports, expected 2–7 CPU-s/.6 GiB. One signed observation pass for the fit and transfer grids (6.40M + 3.25M peak rows), output aggregation and exact scales. Minimum ~5 CPU-s/.9 GiB given 37044 and 37069, estimated 9–24 CPU-s (.0067 CPU-h), 1.6 GiB RSS, 2 CPUs, 3G, 58s. Use bounded geometry chunks and calibration reductions. Only a signed aggregate report in scratch.
