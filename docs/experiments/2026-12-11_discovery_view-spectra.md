---
date: 2026-12-11
line: discovery
arm: view-spectra
status: completed
result: "38181 and 38186. Signed FIT-only acquisition views, 70,902 owners and 424,020 original scans. The two views differ on 69,112 of 69,114 multi-scan owners and share exactly the 1,788 singleton scans. 590,378,619 bytes."
topics: inverse, training-recipe, eval-protocol
code: scripts/discovery/view_spectra.py, scripts/discovery/view_spectra_issue.py
scratch: data/tmp/discovery_view_spectra_20261211/
---

## 2026-12-11 · Complete complementary observations for catalogue inverse training

[37896](2026-12-11_board_refit-spectra.md) produced one vector per measured TRAIN owner. [38125](2026-12-11_discovery_scan-rows.md) counted 69,114 multi-scan owners among the 70,902 fitting owners. [38138](2026-12-11_discovery_scan-grade.md) changed the representation and left .52568 vs .52845 unresolved. [Conditioning dropout](../ideas/conditioning-dropout.md) motivates training with partial information. Here the perturbation unit is a whole physical acquisition. Keep the frozen encoder and all corroborating observations at inference. No changes to formula or structure targets.

Use only the signed 38057 complement in [fit projection](2026-12-11_discovery_fit-projection.md). Stream verified TRAIN measurement blocks in the trusted issuer. Select all and only the authorized owner rows before allocating scans to views. Sort each owner's scans by adduct, average positive collision energy, number of specified energies and scan ID. Split adjacent pairs, reversing the split every other pair within each adduct. Alternate any unmatched scans by cumulative owner rank so total and per-adduct counts differ by at most one. Singletons contribute their only scan to both views. Preserve ascending scan order inside each subbag. Evaluate the canonical refit_spectra_features encoder once per distinct subbag and retain the canonical unmodified view for the training mixture. Any invalid or empty scan would violate 37887, stop on a changed measurement. Never synthesize observations, empty bags or targets. Bind exact fit pairs, measured projection and source code. The consumer verifies both views, their shared singleton rows, cross-view coverage and per-owner membership using fit-only material. No grading or held label access.

Predictions before issuance. Expect 425,808 assignments of 424,020 real scans, 1,788 repeated singletons, zero unexplained duplicate or missing scans, at least 95% distinct multi-scan representations. Estimate 420–535 mean sparse tokens per view and under 635 MB combined payload. I predict +.004 RR@25 vs .52845 when training samples these views along with the full input. Losing fine evidence and systematic energy imbalance could reverse that. Fitting and judging are separate jobs.

Budget and lower bound. Unit fixtures via cpujob 1 CPU 3G 29s, 2–7 CPU-s (.002 CPU-h), .72 GiB RSS vs 1.5s/.4 GiB imports and fixture encoder. Trusted issuance via cpujob 2 CPUs 5G 52s, 15–29 CPU-s (.0081 CPU-h) and 3.6 GiB RSS, .95 GiB anonymous. Measured 37896 floor approximately 12 CPU-s and .7 GiB anonymous for 70 million peaks, sparse selection, a streaming write and independent digest read. One thread handles the ordered encoder, native metadata work can use the second. Instrument actual first eight blocks. Independent load via 1 CPU 3G 22s, 2–5 CPU-s, 1.3 GiB RSS vs 1.5s/.95 GiB imports, receipt hashing and aggregate validation. No GPU.

### 2026-12-11 · Before issue

38178 passed all five fixture tests in 1.70 pytest seconds, .46 GiB anonymous, .47 resident. They compare canonical encoder bytes for each view against the corresponding physical selection, including non-fit exclusion, mixed and all singletons, changing ownership, duplicate scan substitution and empty-scan rejection. Proceed with the measured issue as declared above.

### 2026-12-11 · Signed release and consumer verification

[Issuer](../../scripts/discovery/view_spectra_issue.py) 38181 wrote [one receipt](../../data/tmp/discovery_view_spectra_20261211/receipt.json) and twelve typed arrays, 590,378,619 bytes. SHA-256 `e1f10c682dcf4cb064ee806b1ca8cd48b77358b4c9c74d5b7e5f2b6989c986fa`. The physical source is the verified TRAIN projection. The trusted builder streams the authenticated blocks and checks the sorted original scan and owner IDs exactly against the signed 424,020-pair role before encoding any selected subbag. The training worker opens only the signed projection and this [consumer](../../scripts/discovery/view_spectra.py). Existing source files, measurements and receipts are unchanged.

| View | Owners | Scan assignments | Tokens | Mean tokens | Min / median / p95 / max |
| --- | ---: | ---: | ---: | ---: | --- |
| First | 70,902 | 213,034 | 36,613,954 | 516.402 | 9 / 604 / 609 / 626 |
| Second | 70,902 | 212,774 | 36,615,633 | 516.426 | 10 / 604 / 609 / 625 |

Both views fit the original 626-position gather in [round_fit](../../scripts/discovery/round_fit.py). Every singleton keeps its canonical observation, generated once and indexed in both arrays. The disjoint multi-scan views are byte-identical on just two of 69,114 owners. A scan can thus be withheld without changing the remaining data layout. The result measures available acquisition variation. It cannot establish if that variation is useful. The [training arm](../../scripts/discovery/round_models.py) samples the original, first and second views with probabilities .50, .25 and .25 per query.

First eight measurement blocks used .357 CPU-s for 9,826 authorized scans. Full projection, receipt and readback took 14.839 process CPU-s, 3.691 GiB peak RSS and .492 GiB peak sampled anonymous. Memory above the initial 3.6 GiB estimate includes mapped source data. 38186 independent authenticated load took .464 CPU-s, and including imports and equality checks took 1.570 CPU-s, 1.266 GiB peak RSS, .900 GiB peak sampled anonymous. Both fit the declared compute limits. No GPU or outcome data used. The canonical physical partition, strictly increasing scan identifiers inside observations and exact role counts are all required when loading.

The issue command is `scripts/host/cpujob --mem 5G --threads 2 --name view-spectra-issue --time-limit 52s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.view_spectra_issue`. It fails on an occupied destination. The training worker uses `view_spectra.load_fit()` for the verified pair of sparse observations.
