---
date: 2026-12-11
line: discovery
arm: energy-moments
status: completed
result: "38102/38105. CE trends on 66,452/70,902 fit and 16,760/18,038 receiver owners. 38112 recovered randomized orientation on 97.01% of active rows in both roles from loss moments alone."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/energy_moments.py, scripts/discovery/energy_moments_issue.py
scratch: data/tmp/discovery_energy_moments_20261211/
---

## 2026-12-11: energy-moments (discovery)

### 2026-12-11 · Before access

The [original owner spectrum](2026-12-11_board_refit-spectra.md) separately sums collision-energy (CE) counts and ion evidence. Swapping two scans’ peaks between their observed CEs at equal adduct and precursor preserves those sums. It can erase which ions strengthen with CE. [Stepped exposures](2026-12-03_physics_top8-tautomer-and-stepped-ce.md) and [unknown energy](2026-12-03_forward_latent-ce-zeroce.md) require distinct interpretations. [Matched acquisition roles](2026-12-11_v33_energy-roles.md) did not resolve the effect of retaining signed trends on the [new isomer task](2026-12-11_discovery_isomer-energy.md). No previous energy-moments record found.

Issue only an additive 4,096-column signed CSR side input from [approved TRAIN measurements](2026-12-11_board_panel-spectra.md). Bind the sorted 424,020 fit and 106,004 receiver pairs separately using the [signed assignment](2026-12-11_board_panel-nested.md). Every owner is present, including empty rows. Do not open labels, drawings, scores or outcomes. The 65,536 original columns stay untouched. Owner identifiers are for binding and a fixed random sign only. Never use running population moments.

For each owner retain scans with a positive scalar CE, ignoring NaN padding and rejecting unknown, zero and multi-energy exposures. Within equal adduct, instrument domain and resolution flag, center CE and divide by the stratum mean. Normalize these signed coefficients over the owner to sum of absolute values one. This removes any constant spectrum per stratum, gives larger relative contrasts more weight and is invariant to multiplying all CEs within a stratum by the same positive constant. Use the square root of within-scan intensity fraction summed in each nominal mass bin, attenuating the singly charged precursor region by .2 in amplitude. Add the same representation for nominal charge-preserving loss above .55 Da. Keep all nonzero signed sums in each of 2,048 fragment and 2,048 loss bins, scaled by .5. Each channel has nonnegative per-scan entries with L2 norm at most one, so the total added norm is at most .5. Loss assumes a conserved charge state. A stepped scan is never attributed to individual CEs.

Control multiplies the whole appended row by one fixed SHA-256-derived ±1 sign per owner, training and inference alike. It keeps the exact support, norm, unlabelled energy response magnitude and cross-ion relative signs. It tests the utility of a consistent orientation. It is not an exchangeable reassignment of the actual settings for general scan sets, and an orientation inferred from a characteristic ion like precursor decay can weaken the test. Predict nonzero rows for >40% of each role, an absolute median active norm between .12 and .45 and signs within .02 of balanced. No score, label or model access here.

CPU budget .075 CPU-h, zero GPU. Synthetic tests via cpujob 1 CPU 2G 34s, estimate 2–8 CPU-s and .6 GiB peak RSS, minimum .9 CPU-s and .25 GiB imports. Project all 88,940 owners once from the 348 signed blocks. Profile the first eight physical blocks in the production pass. Mandatory cost is verifying sources and 87M typed peaks, three sparse intensity passes for CE-contributing scans, two role writes and hashes. Expect 5–19 CPU-s and 3.6 GiB RSS including maps vs approximately 2.6 CPU-s and .24 GiB anonymous minimum. Use cpujob 2 CPUs 6G 48s. Independent loader proof both roles, no model, estimate 1–4 CPU-s and .7 GiB peak RSS vs .4 CPU-s and .18 GiB minimum, cpujob 1 CPU 2G 22s. Report occupancy, observed CE counts, signed support and orientation, numerical checks and role hashes.

### 2026-12-11 · Before the role binding

Compute the pair pins independently via panel_nested.Plan() on approved owner and fold axes only, no spectra. Forecast .5–2 CPU-s/.3 GiB RSS vs .3 CPU-s/.1 GiB for imports and signed assignment verification. Use cpujob 1 CPU 2G 17s. Profile the actual first eight measured blocks before processing the remaining acquisition stream. Include all bins and no top-k. Treat cancellation roundoff below 1e−14 in the pre-scaled double-precision moment as zero.

### 2026-12-11 · Role pins and fixture correction before issue

38085 verified exact fit pairs `771bec5f` and receiver pairs `9e3d5abe` from the signed role assignment in .502 CPU-s, .261 GiB RSS. 38096 passed 13 fixtures but the remaining synthetic swap oracle used Python list multiplication by a float. Cast that expected vector to NumPy and repeat the same suite under the same budget. The implementation had already verified the original feature vectors match under the swap. No physical projection yet.

### 2026-12-11 · Packaged measurements and independent replay

38099 passed all 14 [synthetic tests](../../tests/test_discovery_energy_moments.py). The original 65,536-column encoder gives identical bytes for two scans when swapping the CE labels, while the new measurement reverses sign on that example. Other checks cover duplicate nominal bins, precursor attenuation, doubly charged losses, unknown and stepped exposures, zero contrasts, a direct numerical oracle and role isolation on a corrupted sibling release.

38102 profiled 2,048 physical owners and 500,239 entries in .513 CPU-s including initial dispatch. It issued both roles together in 3.446 process CPU-s, 3.263 GiB RSS and .258 GiB anonymous memory. 38105 independently loaded both from the code pins, validating the exact pair and owner axes, CSR, sign and norm in .900 process CPU-s and .510 GiB RSS. Release paths are [fit](../../data/tmp/discovery_energy_moments_20261211/fit/receipt.json) and [receiver](../../data/tmp/discovery_energy_moments_20261211/receiver/receipt.json). The immutable data arrays occupy 140,512,976 and 35,368,856 bytes respectively. No new scores, labels or model comparisons.

| Measured quantity | TRAIN fit | TRAIN receiver |
|---|---:|---:|
| Owners | 70,902 | 18,038 |
| Positive scalar CE scans | 290,490 | 72,230 |
| Stepped CE scans | 112,867 | 28,235 |
| Other or unknown CE scans | 20,663 | 5,539 |
| Owners with within-stratum CE variation | 66,453 | 16,760 |
| Nonzero added rows | 66,452 | 16,760 |
| Nonzero coefficients | 17,422,317 | 4,385,030 |
| Median / maximum columns per owner | 230 / 1,341 | 228 / 784 |
| Active median / p99 L2 norm | .27283 / .45093 | .27405 / .45524 |
| Positive control signs on active rows | 33,394 | 8,423 |

The one zero fit row despite recorded CE variation is consistent with zero nominal contrast. The sign multiplies the entire added row once, including at inference. Never multiply the first 65,536 features. The maximum encoded L2 norm is .500000011 after float32 rounding. The [issuer](../../scripts/discovery/energy_moments_issue.py) requires the full signed acquisition projection. The [loader](../../scripts/discovery/energy_moments.py) opens only the requested role package, through `energy_moments.load().for_fit(rows)`, accepting only the exact ordered uint32 pairs of a single role. `np.diff(x.indptr)>0` selects nonzero moment rows.

* Fit receipt `9b56a36c46b09d279a9b176459991951c96de9ab4d21d0fd2c14b2966bae6802`
* Receiver receipt `9ffded56a9c8a8a9d4c79779cafdb1ce8b09eb476d2edb3ef5d7b04aa68cfc67`
* Loader `3ba454f0294748c02dcdd8e037ec68aa6ae6c093552c9d21c992f04bcd16526a`
* Issuer `5200a74b8352d8a71dedbae48c7a1bf80bfb3101d969ddeb9f36735b46e3bdc2`

### 2026-12-11 · Before a control interpretation check

How opaque is the fixed random sign? For a nonempty control row, predict the applied sign by the sign of the sum of its loss-channel values times nominal loss, giving ties half. Larger losses strengthening at higher CE would make this positive when the true orientation is retained. Expect >.65 recovery on active rows, with no fitted quantities. Apply unchanged to both measurement roles. This uses only the signed energy inputs, no other spectra, labels or models. A recoverable sign means a nonlinear model might learn orientation in the control. This check cannot show which predictor learns it. Estimate 1–3 CPU-s vs .8 CPU-s prior verified load, .8 GiB RSS vs .51 GiB measured prior, cpujob 1 CPU 2G 24s. Repeat the same synthetic tests under the previous budget after pinning the two receipts.

### 2026-12-11 · Orientation is largely recoverable

38112 recovered the applied sign from control loss moments alone on **64,466 of 66,452** nonempty fitting rows (97.0114%) and **16,259 of 16,760** nonempty receiver rows (97.0107%), no ties. For negative vs positive applied signs the respective rates were 96.95% and 97.07% in fitting and 97.22% and 96.81% in the receiver. The control thus presents a substantial orientation clue. A nonlinear model might learn to orient these signed rows. Similar grades of the two arms would leave the usefulness of CE pairing unresolved. An aligned win would measure the benefit of a directly readable orientation for this architecture. No per-query sign is present as a separate model input.

Reproduction from the bound role projection `x` used the loss-index dot product. Linearity permits multiplying each sum by the row sign instead of expanding signs to the full sparse vector.

```python
active = np.diff(x.indptr) > 0
start = x.indptr[:-1][active]
weight = np.maximum(x.indices - 2048, 0) * x.values.astype(np.float64)
truth = np.add.reduceat(weight, start)
y = x.sign[active]
pred = np.sign(y * truth)
accuracy = ((pred == y) + .5 * (pred == 0)).mean()
```

38112 cost 1.632 CPU-s, .575 GiB peak RSS, .334 GiB anonymous. 38113 passed all 14 tests with the final receipt pins. Both module and fixture lint checks pass. No GPU work in this record.
