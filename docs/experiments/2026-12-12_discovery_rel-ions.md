---
date: 2026-12-12
line: discovery
arm: rel-ions
status: completed
result: "38498 and 38507 issued 96 joint ions per owner with padding. TRAIN receiver retained 105,827 of 106,004 scans and .92094 mean total ion current. Both pooled ambiguity witnesses resolved. FIT and receiver owner axes byte-exact."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/rel_ions.py, scripts/discovery/rel_ions_encode.py, scripts/discovery/rel_ions_issue.py, tests/test_discovery_rel_ions.py
scratch: data/tmp/discovery_rel_ions_20261212/
---

## 2026-12-12 · Which scan supplied each ion?

Search for mass-fit, opt-ions and mass-spectra found [38468](2026-12-12_discovery_mass-fit.md) −.00837 RR@25 from replacing the m/z bins. [38457 and 38469](2026-12-12_discovery_ion-transfer.md) establish that 13,463/18,038 TRAIN receivers admit a change in the assignment of energies to ions which the original pooled observables cannot see, and that separate exact fragment and loss histograms can miss different pairings. [38438](2026-12-12_discovery_mass-spectra.md) verified physical identities and independent releases for that grid. Use that same audience, protocol and ordinary pooled inputs. Issue additional joint observations for the [site model](../ideas/rooted-ion-credit.md). The observation step has no access to answer keys, generated products or the reserve.

For each owner allow 96 ions. Maximize the number of distinct scans represented, then the sum of retained fractions of measured total ion current, giving every acquisition the same original total. Select the strongest peak per scan first, then all other peaks in descending fractional intensity across the owner until the budget fills. Under overflow of scan count, retain strongest fractional base peaks. Resolve equal fractions by measured mass then local position. Normalize against all positive measured peaks before selection. No learned or label-dependent filters. Keep m/z, signed precursor minus fragment m/z computed in FP64 then cast separately, measured precursor, fractional and raw intensity, owner-local scan ordinal for equality, observed adduct, polarity, CE count, total scans, and six measured collision energies. Use exactly the same encoder with live queries. Report count of retained ions and represented scans, and mean TIC fraction averaging scans within owners. Investigate the two ambiguous inputs from the earlier audit. Retain the original projection in the model, since selecting 96 rows can erase low intensity ions. I predict >99% of physical scans represented, .75–.95 mean TIC retained, and both counterexamples distinguished. These are observability checks. The integrated fit owns the ranking forecast.

**Before compute.** Fixtures under cpujob 1 CPU 3 GiB 35s, 3–13 CPU-s (.0036 CPU-h), peak 1 GiB RSS with .6 GiB anonymous vs imports and Numba compilation floor 2 CPU-s/.45 GiB. Full authenticated pass, role issue and readback under cpujob 2 CPUs 6 GiB 56s. Expect 10–27 CPU-s (.0075 CPU-h), 4.3 GiB peak process RSS and 1.3 GiB anonymous. Minimum approximately 4 CPU-s and 3 GiB mapped/.55 GiB anonymous for the authenticated traversal of 87 million peaks, linear scan and streaming/hash verification of 546 MB FP32. Profile initial blocks in that same pass. Independent pin verification only if required by a code change, 2–6 CPU-s (.0017 CPU-h), .9 GiB RSS vs .8 CPU-s/.6 GiB for reads and hashing. Zero GPU.

### 2026-12-12 · Test correction and publication

38496 passed the energy and exact loss-pairing witnesses, immutability, substitution and validation checks. One test sum differed by 1.08e−7 because the fixture requested FP32 accumulation. Changed the assertion to use a FP64 reduction of the same selected values as the issue statistics and kept its tolerance. 38497 passed all six in .68 pytest seconds, .12 GiB sampled anonymous. Synthetic checks also include a scan with every ion weaker in relative terms than 100 ions of another scan, 130 one-peak scans, and a signed negative loss smaller than the rounding error in a FP32 precursor. The two collision witnesses distinguish associations lost by the original pooled inputs. They leave open whether the learned model will exploit those associations.

38498 issued and reopened disjoint [FIT](../../data/tmp/discovery_rel_ions_20261212/fit/receipt.json) and [TRAIN receiver](../../data/tmp/discovery_rel_ions_20261212/receiver/receipt.json) observations.

| Measurement | FIT | TRAIN receiver |
|---|---:|---:|
| Owners | 70,902 | 18,038 |
| Represented scans / approved scans | 421,767 / 424,020 | 105,827 / 106,004 |
| Owners with more than 96 scans | 38 | 7 |
| Retained / observed peaks | 6,652,999 / 69,648,363 | 1,693,564 / 17,351,851 |
| Mean retained fraction of TIC | .92046 | .92094 |
| TIC retention 10th / 50th / 90th percentile | .82675 / .94089 / .98971 | .82636 / .94102 / .98985 |
| Release bytes | 439,015,349 | 111,674,810 |

The first 256 and 2,304 owners cost 1.989 and 2.095 CPU-s including compilation. Full process 6.825 CPU-s (.00190 CPU-h) and 3.647 GiB RSS. Scope 6.274 CPU-s, .284 GiB sampled anonymous, 4.336 GiB total including page cache. The scheduler sampled .60 GiB anonymous. The sealed role readback happened within this job. Production pins were then set in rel_ions.py. Verify those final API bindings under the optional cost budget above by comparing owner bytes to fitted and catalogue axes. Check each retained row for finite context and local scan range and count missing CE rows. Expect exact axes and only valid metadata encodings, no prediction for the missing CE fraction.

### 2026-12-12 · Frozen API readback

38507 read the published role pins via `load_fit()` and `load_receiver()`. Owner bytes match [fit_projection](../../scripts/discovery/fit_projection.py) `0bd1eb7d` and the [replayed catalogue layout](../../scripts/discovery/catalogue_replay.py) `3df8969b` exactly in their native orders. Role receipt SHA-256 values are `5a7d4750301b86504bc65f098ce3e98c267b6b213cd996494278643ce03d943b` and `9f8dd020a3045d4dd777dacfc6f1b8c9cd9008ba6449006eb7305d0990d96334`. All 8,346,563 ion tuples passed finite, local scan index, fraction, adduct, polarity, energy padding and masked-row checks. 246,231 FIT and 78,006 receiver rows carry no CE values. 1,859,005 FIT and 466,276 receiver rows carry two or more. These counts weight energetic scans by retained ion count. 1.680 CPU-s and .756 GiB process RSS, 1.204 CPU-s and .616 GiB sampled anonymous within scope.

The coverage forecasts held. A high TIC share leaves open weak-ion specificity. Only 9.76% of observed peaks survive on the receiver. Keep the broad projected representation and measure incremental performance versus a control that disrupts these extra correspondences. Compare scan indices only for equality within one owner. Absolute index and peak order are acquisition metadata that a model could misuse.

### Reproduction

Publishing requires the destination to be absent. Use the pinned readers for existing data.

```sh
scripts/host/cpujob --mem 3G --threads 1 --name rel-ions-tests --time-limit 35s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q --tb=short tests/test_discovery_rel_ions.py
scripts/host/cpujob --mem 6G --threads 2 --name rel-ions-release --time-limit 56s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.rel_ions_issue
```
