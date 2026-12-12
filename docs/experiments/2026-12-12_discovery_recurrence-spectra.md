---
date: 2026-12-12
line: discovery
arm: recurrence-spectra
status: completed
result: "38348 restored 92.84% of 27,237 repeated missing FIT coordinates without losing any original. 38364 TRAIN 18,038 supplied formula .548708 vs Tower .561678, Δ−.012970 [−.018995,−.006944] simultaneous. 38366 loss larger on owners with new fine terms."
topics: inverse, training-recipe, eval-protocol
code: scripts/discovery/recurrence_spectra.py, scripts/discovery/recurrence_spectra_issue.py
scratch: data/tmp/discovery_recurrence_spectra_20261212/
---

## 2026-12-12 · Bring recurrent coordinates back into the spectrum reader

[38314](2026-12-12_discovery_acquisition-loss.md) counted 3,525,384 fine m/z and neutral loss coordinates retained on at least one measured half but missing from the pooled spectra. 8,831 of 69,114 multiscan owners lost at least one coordinate common to both halves. [38118](2026-12-11_discovery_energy-grade.md) found +.001281 [−.003135,+.005730] on aligned energy moments but +.015117 vs wrong orientation. [Continuous masses](2026-12-11_discovery_continuous-spectra.md) interpolate across bins and still cut each fine channel to 128. The [new representation](../ideas/recurring-weak-ions.md) retains every original sparse coordinate and value and recovers previously inadmissible distinctions.

Use the original 65,536-dimensional measurements, extending their row capacity to 880. On the two existing fine grids, add only at missing coordinates. Draw two different physical acquisitions from independent adduct-balanced observations. Weight each distinct adduct equally within an owner, then each of its scans equally. For each fine bin compute the expectation of its square-root TIC-normalized abundance on the first scan times its detection indicator on the second, conditional on choosing distinct scans. Exclude self-products analytically, including co-occurring peaks in the same bin. Take its square root to compress intensity and preserve dependence on recurrence. Normalize by total available marginal fine abundance, calibrated to the original fine-channel amplitude. A singleton contributes no additional fine features.

Use four signed 1,024-bin channels for CE and adduct shifts for fragments and losses. Scalar CE coefficients use the same within-acquisition-stratum contrast as 38118. For the adduct contrast use centered ion mass shift with equal weight per adduct, then distribute across its scans. Each contrast has L1 norm one when defined. Keep original per-peak power factors. Scale the conditional contrasts to the original corresponding nominal channel's L2 amplitude using total absolute coefficient-weighted signal as the reference. Choose the largest absolute additions within each row's remaining capacity, resolving exact ties by lower index. No intensity threshold. Keep the original coordinates byte-for-byte, no global rescaling. Record residual truncation. Separately signed FIT and receiver arrays, scan axes, roles and source hashes. Training opens only FIT. No protected population or learned input.

**Predictions.** Extra fine terms for >60% of all multiscan owners, condition coordinates for >80%. Less than 10% added amplitude squared on average. [38232](2026-12-11_discovery_rotation-grade.md) .54135 as paired control. Predict .549 with this representation. Most risk lies in overfitting noisy chemistry or acquisition-specific priors. Training and grading are separate.

**Budget.** Synthetic fixtures via cpujob 1 CPU 3 GiB 34s, 3–10 CPU-s, 1.1 GiB peak RSS vs 2s/.45 GiB imports. Single physical pass and integrated verification via cpujob 2 CPUs 6 GiB 75s based on 38181. Estimate 18–42 CPU-s (.012 CPU-h), 3.8 GiB process RSS and 1.5 GiB anonymous vs 11s/.94 GiB for measurement stream, original vector lookup, signed output and validation. Profile in first blocks of that pass. No new scans, role changes or per-owner chemistry computations. No GPU.

### 2026-12-12 · 38334 and 38335, before independent retention count

38334 passed four [fixtures](../../tests/test_discovery_recurrence_spectra.py) in 2.92 pytest seconds. Scope four seconds, .18 GiB sampled anonymous. These validate byte preservation, the conditional expectation against explicit ordered scan pairs, rejection of within-scan doublets as recurrences, sign reversal under CE swap without altering the adduct contrast, unchanged singleton, role isolation, digest rejection and malformed physical inputs.

38335 [issuer](../../scripts/discovery/recurrence_spectra_issue.py) used the authenticated measurement stream for the same 530,024 TRAIN scans and verified both roles before publishing. Profiled first block 2.43 CPU-s including JIT and 2.80 CPU-s cumulative after the following eight blocks. Total 18.86 CPU-s with 3.810 GiB peak RSS, .613 GiB sampled anonymous. Peak RSS exceeded the prediction by .010 GiB, including mapped readback. Number of additional features below is post-selection. Complete raw rows are included.

| Role | Owners | nnz | Faint recurrent | Signed CE | Signed adduct | Added squared norm, mean |
|---|---:|---:|---:|---:|---:|---:|
| FIT | 70,902 | 54,487,512 | 6,289,346 | 6,234,671 | 3,506,858 | .149535 |
| Receiver | 18,038 | 13,815,495 | 1,589,233 | 1,575,272 | 885,129 | .149612 |

Both projections reached the same maximum row width of 880. Of 69,114 multiscan FIT owners, 51,807 receive at least one extra fine ion, 66,453 have signed CE contrast and 27,754 have signed adduct contrast. The added power exceeded .10, a miss on my forecast. 18,457,232 additional fine terms on FIT were available before the shared row budget. [FIT receipt](../../data/tmp/discovery_recurrence_spectra_20261212/fit/receipt.json) 79f688a090569423dbc153e548f851fb79cec569b5c6f98dbe37848ac444befa, 439,015,908 bytes. [Receiver receipt](../../data/tmp/discovery_recurrence_spectra_20261212/receiver/receipt.json) 2397888971b76bc84ed897357e5f3f55ff1d43a418fd66ad215f1f79952e764e, 111,310,429 bytes. [Loader](../../scripts/discovery/recurrence_spectra.py) opens only its requested role, authenticates the pair axis and validates sparse and signed contrast fields. No chemistry or model computations.

**Independent recovery test.** Verify all old coordinates and values against the two signed releases in a separate process, using the pre-existing strict physical projection and owner axes. Re-run the [38314 census](2026-12-12_discovery_acquisition-loss.md) against the new FIT representation for the original 27,237 missing repeated fine terms. Predict ≥90% recovery because repeated strong partial ions should outrank the available additions. No labels beyond the existing FIT group divisions, no score access. CPU job 1 CPU 5 GiB limit 42s, expect 6–15 CPU-s (.0042 CPU-h), 2.4 GiB RSS versus ~4s and 1.85 GiB for loading the three immutable original roles and the added FIT vector. Synthetic check via cpujob 1 CPU 3 GiB 30s, 2–7 CPU-s and 1 GiB RSS vs 1.4s and .4 GiB imports.

### 2026-12-12 · 38344 and 38348 independent audit

38344 passed the [ordered inclusion and value fixture](../../tests/test_discovery_recurrence_audit.py), 2.10 pytest seconds and .44 GiB sampled anonymous. 38348 [audited](../../scripts/discovery/recurrence_audit.py) every original sparse pair. 38,456,637 FIT and 9,765,861 receiver terms reproduced exactly. 5.101 CPU-s, 2.095 GiB peak RSS, 1.714 GiB sampled anonymous. Over the 69,114 multiscan FIT owners, both unchanged physical halves share 11,330,366 fine positions. Previously 27,237 were missing from the complete measurement. Now 1,951 are missing, a recovery of 25,286 (92.84%). This met the >90% prediction. The count of owners losing at least one dropped from 8,831 to 796. For coordinates present on at least one half, 3,525,384 of 19,707,998 were missing before and 1,590,702 are still missing, a 54.88% recovery. The lost contribution to the input halves' total squared amplitude for fine terms fell from 281.663 to 153.104 of 80,818.854. Different exposure among measured peers changes exclusivity, so do not compare counts of private ions without fixing peer support.

CPU commands use `scripts/host/cpujob --mem 6G --threads 2 --name recurrence-spectra-issue --time-limit 75s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.recurrence_spectra_issue` from an empty destination, then `scripts/host/cpujob --mem 5G --threads 1 --name recurrence-spectra-audit --time-limit 42s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.recurrence_audit` with the signed pins in the loader.

The author forecast .549 used a .54135 predecessor. The [actual comparison](2026-12-12_discovery_adaptive-fit.md) tests the projection on the newer .561678 Tower, including increased input width, CE and adduct changes and recovered weak coordinates together. Its allocation of the larger initial projection changes the subsequent initialization trajectory even at the same RNG state. A gain or loss cannot identify the effect of the additional terms individually.

### 2026-12-12 · Before the shared catalogue grade, channel exposure sensitivity

[Adaptive grade](2026-12-12_discovery_adaptive-grade.md) includes singleton and multiscan cases. [Earlier V34](2026-12-11_v35_scan-order.md) found different shifts across acquisition channels, so test the matching mechanism. Restrict to recurrence vs the 38328 Tower. Three signed Boolean indicators on the same 18,038 TRAIN receiver rows, separately. An owner has a new fine bin if its fine-token count increased. It has nonzero CE or adduct information if columns 65536–67583 or 67584–69631 are present. Report the RR@25 delta for each indicator and its complement plus the difference of deltas with simultaneous intervals over all nine. Use the aligned frozen counts and tie metric from the independent judge and resample the 10,668 families 4,096 times, keeping the denominators paired. Include all 446 misses. Preserve channel overlap. This is a descriptive contrast on exposed development data, with no outcome-based feature choice and no isolation from chemistry, acquisition count or source.

Forecast +.006 vs Tower overall, +.009 on recurring-coordinate additions, +.011 on the adduct group and no resolved between-group contrast. Test synthetic fixtures via cpujob 1 CPU 3 GiB 30s, ~3–7 CPU-s, 1 GiB RSS vs 1.5s/.5 GiB imports. Read via cpujob 1 CPU 4 GiB 34s, forecast 4–10 CPU-s .0028 CPU-h, 1.6 GiB peak RSS against 2.4s/1.05 GiB signed arrays, grade and imports. Use no GPU or additional model scores.

### 2026-12-12 · Competing against the original Tower

[38364](2026-12-12_discovery_adaptive-grade.md) RR@25 .548708 vs .561678 Tower, −.012970 [−.018995,−.006944] simultaneous. 4,170 improved and 4,672 harmed. The .549 forecast used the smaller .54135 paired model. Its numerical proximity to the outcome for a different network does not validate the forecast. The registered +.006 vs Tower missed by .019. Among 169 matched pairs, double decisions rose 45→55 and full-list double firsts 20→25. On queries with a nearest rival ≥.65, near loss changed −.000862 [−.006903,+.005179] and far loss rose .012393 [.003211,.021575]. The complete credit difference there was −.011531. Loss on lists below 128 was .00358 against .01733 at 2,048–9,999 and .01479 at 10,000 or more.

38357 passed both [exposure fixtures](../../tests/test_discovery_recurrence_exposure.py), 2.38 pytest seconds and .44 GiB anonymous. 38366 [counted](../../scripts/discovery/recurrence_exposure.py) signed exposures and repeated the exact paired full-population controls from [the adaptive grade](../../data/tmp/discovery_adaptive_grade_20261212/grade/grade.json). 2.570 CPU-s and 1.306 GiB process peak RSS. Simultaneous 95% family bootstrap across the nine estimates below. Cells overlap.

| New feature | Owners with | Δ with | Δ without | Difference |
|---|---:|---:|---:|---:|
| Recurrent fine terms | 13,018 | −.016745 [−.023958,−.009532] | −.003180 [−.015016,+.008657] | −.013565 [−.027034,−.000097] |
| Energy contrast | 16,760 | −.013440 [−.019993,−.006888] | −.006796 [−.029015,+.015423] | −.006645 [−.029636,+.016347] |
| Adduct contrast | 6,979 | −.018323 [−.028458,−.008187] | −.009592 [−.017683,−.001500] | −.008731 [−.021658,+.004196] |

The difference associated with extra fine support just excludes zero in this comparison. The other two intervals contain zero. Molecule families, scan counts, signal richness and acquisition domains are confounded. The recurrent terms reuse the same m/z embeddings as the strongest ions with a different amplitude scale. The observed errors justify isolating weak evidence from raw abundance through a separate projection whose contribution can depend on the query. Isolating the effect requires matched initialization and single-component removals.

Reproduce via `scripts/host/cpujob --mem 4G --threads 1 --name recurrence-strata --time-limit 34s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.recurrence_exposure --grade 7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755`.
