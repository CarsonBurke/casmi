---
date: 2026-12-11
line: discovery
arm: continuous-spectra
status: completed
result: "38170, 38173 and 38187. TRAIN disjoint 70,902 fitting and 18,038 receiver owner spectra. Linear interpolation removes 17.90% of old receiver fragment coordinates carrying .529% of channel power. All six other channels are byte-identical."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/continuous_spectra.py, scripts/discovery/continuous_spectra_issue.py
scratch: data/tmp/discovery_continuous_spectra_20261211/
---

## 2026-12-11 · Before issuing spectra

[38165](2026-12-11_discovery_stem-scale.md) observed that the split across 99.08 and 99.10 explained half of one matched pair's positive assignment gap. Both independent calls remained identical. The records searches for continuous mass, adjacent bins and refit-spectra found [cross-peak mass error](../ideas/cross-peak-mass-error.md), [legacy spectrum part smoothing](2026-11-09_legacy_casmi-generate-partspec-the-part-spectrum-generator-and.md) and the [reference pooled release](2026-12-11_board_refit-spectra.md). There is no reason to expect every neighboring signal to be unrelated chemistry or every small mass shift to be noise.

Retain all 530,024 signed TRAIN scans and 88,940 owners, including repeated observations. In just the fine fragment and neutral-loss channels, deposit each root-intensity coefficient on the two nearest enclosing grid centers by physical distance. Widths change from .02 to .1 to 1 at the existing breakpoints. Clip only beyond the last center as before. Preserve the existing per-channel limit of 128, order, tie rule, precursor attenuation and charge scaling. Restore each of these two channels' L2 power from the original row, retaining all six remaining channels bitwise. This isolates mass placement. The old two scalar powers still depend on the old hard boundaries. The retained coordinates can also change discontinuously around the strongest 128. Measure lost pre-rescale power under that truncation. Publish disjoint fit-only and receiver releases bound to the same [role pairs](2026-12-11_board_panel-nested.md). Use the original observation store only in the trusted projection process. Consumers load one role. No training, grade, protected label, H2 or reserve in this record.

Prediction. Fewer than 57 million active positions. Expect over 70% of owners to retain exactly 128 fine fragment bins, mean retained power over .9 per channel, zero changes to unaffected channels and within 2e−6 of old channel powers. On 99.0892 versus 99.0904 the mass spacing is .0012. Expect a cosine above .99 for solitary normalized fine vectors, versus zero before. My prediction for a subsequent catalogue test is .5300 versus .52845, with substantial uncertainty because the treatment forces a tighter peak budget and may blur useful distinctions.

Costs from 37896 (16.37 CPU-s) and 38126. Synthetic cpujob 1 CPU 3 GiB 30s, estimate 3–10 CPU-s/.70 GiB RSS vs 2 CPU-s/.3 GiB load and JIT. Real path CPU profile on initial approved blocks followed by full issue in one command, 2 CPUs 5 GiB 51s, forecast 11–28 CPU-s (.008 CPU-h), 3.9 GiB RSS, 1.05 GiB anonymous vs 3 CPU-s, 3.2 GiB mapped, .55 GiB anonymous for reading and hashing the signed original projections, 87M peak assignments and 400 MB new payload. Independent consumer verification 1 CPU 3 GiB 22s, forecast 1–5 CPU-s, 1.5 GiB RSS vs .8 CPU-s/.8 GiB for loading and hashing. Zero GPU.

## 2026-12-11 · Issue and independent verification

38169 passed all nine synthetic tests. They cover the two grid transitions, loss orientation across the 99.09 boundary, last-bin saturation, a channel with no losses, tie ordering, immutable reads, changed projections and independent availability of either role. Pytest ran for 3.48s with .18 GiB peak sampled anonymous.

38170 issued and reread both disjoint releases under `data/tmp/discovery_continuous_spectra_20261211/`. Each release has one receipt and six CSR and physical axes. Receipt bindings include source code, the approved measurement projection, original feature encoding, exact physical pairs and every payload digest. The first 256 owners took .088 CPU-s, the next 2,048 took .207 CPU-s. Total 9.078 process CPU-s, 3.746 GiB peak RSS and .612 GiB sampled anonymous. This was below forecast with cached compilation and direct copying of six unchanged channels. There are 49,462,687 positions across the two roles.

| Quantity | Fit | Receiver |
| --- | ---: | ---: |
| Owners | 70,902 | 18,038 |
| Physical scans | 424,020 | 106,004 |
| Active indices | 39,439,397 | 10,023,290 |
| Logical bytes | 318,630,759 | 80,972,560 |
| At the 128 budget, fragments / losses | .9130 / .9038 | .9117 / .9019 |
| Exceeding the budget before retention | .9122 / .9025 | .9102 / .9009 |
| Mean retained squared power | .98289 / .98435 | .98251 / .98408 |
| p10 retained squared power | .95492 / .95899 | .95499 / .95902 |

The [fit receipt](../../data/tmp/discovery_continuous_spectra_20261211/fit/receipt.json) is `5792d88edbe180259f32b670e1d0d8cf0214a4959ae59387531dbb7bedf96516`. The [receiver receipt](../../data/tmp/discovery_continuous_spectra_20261211/receiver/receipt.json) is `e15f29151c0ca007903969963e051e58d655550e9599d1bb5d102c7b1474e859`. The [consumer](../../scripts/discovery/continuous_spectra.py) exposes `load_fit()` for the isolated fit worker and `load_receiver()` for the separate issuer.

The [38173 independent check](../../scripts/discovery/continuous_verify.py) reloaded both roles separately, comparing each against the matching complete original role. All physical scan axes agreed. Nonfine counts, indices and coefficient bytes were identical for 21,979,353 fitting entries and 5,578,360 receiver entries. Maximum per-fine-channel squared-power differences were 3.96e−8 on fit and 3.70e−8 on receiver. 3.129 CPU-s, 1.406 GiB peak RSS, 1.094 GiB sampled anonymous.

## 2026-12-11 · Before quantifying displacement

High retained power can conceal the disappearance of many weak signals. Compare the fine support for each owner to the original, tracking retained-bin fractions and original power on missing coordinates. This checks one confound for the subsequent catalogue comparison. Predicted fraction of previously retained bins displaced .10–.35, squared power lost <.08. Check whether the projection alters the median support on the two channels with no label information. Use the same independent command under cpujob 1 CPU 3 GiB 24s. Estimate 4–8 CPU-s, 1.5 GiB RSS versus the 38173 3.1 CPU-s and 1.41 GiB footprint plus one sparse merge. Additional synthetic checks in the same 1 CPU 3 GiB 30s admission as 38169, 2–6 CPU-s, .7 GiB RSS versus 1.5 CPU-s / .3 GiB. Zero GPU.

## 2026-12-11 · Support and coefficient displacement

38185 passed 11 synthetic tests in 1.12 pytest seconds and .12 GiB sampled anonymous. This includes checking that a coordinate cannot match a different owner's position and detecting altered coefficients. 38187 used 3.495 CPU-s, 1.399 GiB RSS and 1.074 GiB peak sampled anonymous. All owner and coefficient checks again passed. Retention counts come from a sparse sorted merge of each original row with the corresponding smoothed row. Only exact coordinates count as retained. No stored model, activation or label was read.

| Population and fine channel | Old count | New count | Old coordinates absent | Absent fraction | Fraction of original channel power on those coordinates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit fragments | 8,283,399 | 8,747,811 | 1,473,030 | .17783 | .00522 |
| Fit losses | 8,193,885 | 8,712,233 | 1,459,139 | .17808 | .00488 |
| Receiver fragments | 2,105,114 | 2,227,071 | 376,822 | .17900 | .00529 |
| Receiver losses | 2,082,387 | 2,217,859 | 372,982 | .17911 | .00493 |

Both channels had median 128 coordinates per owner before and after. Individual receiver owners had a p90 missing fraction of .24219 for both. A displaced bin can leave evidence on a neighbor. Aggregate squared power cannot determine the discriminative value of those signals. This is a comparison of mass placement at fixed capacity, with consequent changes in support. Interpretation of the model grade should retain this qualification.

### Reproduction

The first command is only for an absent release and refuses an overwrite. The consumer and verification checks use the frozen hash constants.

```sh
scripts/host/cpujob --threads 2 --mem 5G --time-limit 51s --name continuous-spectra-issue -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.continuous_spectra_issue
scripts/host/cpujob --threads 1 --mem 3G --time-limit 24s --name continuous-retention -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.continuous_verify
scripts/host/cpujob --threads 1 --mem 3G --time-limit 30s --name continuous-diagnose-test -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_discovery_continuous_spectra.py
```
