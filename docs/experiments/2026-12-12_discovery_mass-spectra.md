---
date: 2026-12-12
line: discovery
arm: mass-spectra
status: completed
result: "38438 issued two TRAIN projections. Receiver mean m/z slots 116.70 → 119.63, fraction at cap .7895 → .8450. All 37,833,985 non-mass entries matched exactly across both roles."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/mass_spectra.py, scripts/discovery/mass_spectra_issue.py, tests/test_discovery_mass_spectra.py
scratch: data/tmp/discovery_mass_spectra_20261212/
---

## 2026-12-12 · Isolate the m/z partition

Records search found [38428](2026-12-12_discovery_challenge-live.md) .303626 to .212570 mixed RR@25 after fragment mass rounding on 845 historical menus in a frozen model. [38187](2026-12-11_discovery_continuous-spectra.md) displaced 17.90% of receiver fragment coordinates by linear interpolation within the original 128-slot budget, carrying only .529% of channel power. Both point to the importance of mass placement, with uncertainty about the discriminative value of weak peaks. The former also includes a precision shift between fitting and scoring.

Issue the [FIT-only grid](2026-12-12_discovery_mass-grid.md) as two independent projections for the [mass-resolution](../ideas/mass-resolution.md) comparison. Freeze all seven other channels, including exact loss coordinates. Require unchanged physical scan axes, 65,536 input width, at most 640 entries per owner, positive unit-norm weights, at most 128 in the changed channel and old m/z squared power to within 2e−6 for every owner. The old channel power remains a dependency on the original grid. Compare number of fine entries, fractions at the cap, and per-owner gains and losses of support size. The new indices have a different physical meaning so counting matching integer IDs across the two partitions would be misleading.

Predict zero changed entries in the seven fixed channels. Finer cells around common ions should increase mean occupancy by 1–5 bins on TRAIN receiver, with >70% at the cap. I predict +.010 against Structure on the 18,038 supplied-formula development owners in [the downstream test](2026-12-12_discovery_mass-fit.md). Underrepresented fragments could lose precision. This record uses no targets, grade, protected data or GPU.

**Compute before access.** Based on [38170](2026-12-11_discovery_continuous-spectra.md) and [38335](2026-12-12_discovery_recurrence-spectra.md), fixtures via cpujob 1 CPU 3 GiB 32s expect 2–10 CPU-s (.0028 CPU-h) and 1 GiB RSS vs 1.5 CPU-s and .45 GiB imports. Single-pass CPU issue and independent readback via cpujob 2 CPUs 6 GiB 75s, profile initial blocks in this same pass. Expect 15–45 CPU-s (.0125 CPU-h), 4 GiB RSS, 1.1 GiB anonymous vs 4 CPU-s, 3.2 GiB mapped and .55 GiB anonymous for a verified traversal including one grid assignment per peak, reading the 400 MB original CSR and hashing the resulting 400 MB. Optional independent pin verification 1 CPU 3 GiB 28s, forecast 2–6 CPU-s (.0017 CPU-h), .9 GiB RSS vs .8 CPU-s/.6 GiB for reading and hashing.

## 2026-12-12 · Authenticated projections

38436 passed five fixtures in 4.90 pytest seconds and .54 GiB sampled anonymous. They cover merging and splitting local peaks, nonzero CSR offsets, changed m/z power despite total power within tolerance, over-budget and altered-channel rejection, substituted physical roles or grid, immutable independent reads, incomplete issue, overwrite refusal and links.

38438 published and reopened the [FIT](../../data/tmp/discovery_mass_spectra_20261212/fit/receipt.json) and [receiver](../../data/tmp/discovery_mass_spectra_20261212/receiver/receipt.json) projections. They bind grid 4d0eaf8c and the source of the grid encoder and projection issuer. The independent checks compare original versus updated rows by physical owner, boundary and scan positions. All seven fixed channels agreed in length, coordinate and FP32 bits.

| Quantity | FIT | TRAIN receiver |
| --- | ---: | ---: |
| Owners | 70,902 | 18,038 |
| Physical scans | 424,020 | 106,004 |
| Unchanged non-mass entries | 30,173,238 | 7,660,747 |
| Old → new m/z entries | 8,283,399 → 8,482,492 | 2,105,114 → 2,157,943 |
| Mean entries | 116.829 → 119.637 | 116.704 → 119.633 |
| At 128 slots | 79.25% → 84.75% | 78.95% → 84.50% |
| Owners with more / fewer slots | 13,731 / 88 | 3,576 / 22 |
| Maximum absolute error in squared m/z power | 3.82e−8 | 3.69e−8 |
| Bytes including receipt | 312,361,818 | 79,336,155 |

The predictions for support and conservation held. Most receivers already filled all 128 positions, so a local increase in resolution can still remove weaker observations that compete for the last slot. The aggregate occupancy gain leaves this question open. [Allocation](2026-12-12_discovery_mass-allocation.md) separately examines transfer of the learned coordinates to the TRAIN receiver.

Measured .151 CPU-s for the first 256 owners and .310 through 2,304, including verification and writing within the block loop. Full process 9.241 CPU-s (.00257 CPU-h), 4.253 GiB peak RSS. The timed scope measured 8.140 CPU-s and .839 GiB sampled anonymous. The mapped physical projection, buffer-backed CSR and imports account for the larger process footprint. The readback ran before atomic publication. [Mass issue](2026-12-12_discovery_mass-issue.md) owns a separate pinned comparison so an extra standalone read here would duplicate it. No GPU work.

### Reproduction

The second command requires an absent destination and the exact [frozen grid](2026-12-12_discovery_mass-grid.md). Consumers read each role via `scripts.discovery.mass_spectra.load_fit()` or `load_receiver()`.

```sh
scripts/host/cpujob --mem 3G --threads 1 --name mass-spectra-tests --time-limit 32s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q --tb=short tests/test_discovery_mass_spectra.py
scripts/host/cpujob --mem 6G --threads 2 --name mass-spectra-issue --time-limit 75s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.mass_spectra_issue
```
