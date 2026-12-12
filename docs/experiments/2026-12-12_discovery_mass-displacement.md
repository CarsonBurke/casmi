---
date: 2026-12-12
line: discovery
arm: mass-displacement
status: completed
result: "38470 on 18,038 TRAIN receivers. FIT grid drops 38.40% of old retained occurrences carrying 1.264% of retained power per owner. 49.85% of all power split. All three grade differences by displacement include zero."
topics: inverse, eval-protocol, training-recipe, architecture
code: scripts/discovery/mass_displacement.py, tests/test_discovery_mass_displacement.py
---

## 2026-12-12 · Count physical peaks that lose their positions

Search for peak displacement and physical support did not find a physical-occurrence comparison across partitions. [38187](2026-12-11_discovery_continuous-spectra.md) measured displacement across identical axis labels. [38438](2026-12-12_discovery_mass-spectra.md) raised the fraction of receiver owners with a full 128-bin m/z channel from .7895 to .8450, while the physical meaning of integer coordinates changed. [Mass allocation](2026-12-12_discovery_mass-allocation.md) measures FIT reuse. Here ask what the cap and changed partition do to each raw TRAIN receiver observation.

Count every physical peak in the 106,004 approved scans once, indexing both signed m/z supports. Measure raw peak counts and average fractions of attenuated physical power per owner. Physical power is intensity divided by scan total and owner scan count, multiplied by .04 when the channel's .2 attenuation applies, then renormalized within each owner. These fractions precede pooling and co-occurrence reinforcement. A peak counts as retained if the cell to which it contributed survived the channel budget. Four states exhaust the possibilities. Among peaks present in both, call a peak split if another retained peak from the same owner shares its old but differs in its new coordinate. Reverse this for merged peaks. Repeat within each physical scan alone. Peaks split only across scans can represent real chemistry, calibration drift or both. None of these measurements identifies a unique ion formula.

Predict <1.5% of old retained power becomes unavailable, losses exceed gains, and ≥70% of split power is split across scans only. On the [factorial grade](2026-12-12_discovery_mass-grade.md), compute the paired RR@25 change from mass alone vs Structure and from joint vs anchor, averaged within owner after independent judgments. For each of three observed fractions use strictly above the receiver 75th percentile versus its complement, retaining all 18,038 owners including misses. The fractions are power lost as a share of old retained, power split as a share of all physical power and power merged as a share of all physical power. Predict differences in changes of −.009, −.006 and −.004 respectively, each uncertain because of shared confounders of measurement quality and molecular complexity. Use the [38366](2026-12-12_discovery_recurrence-spectra.md) simultaneous paired family intervals for all nine estimates. Descriptive TRAIN analysis only.

CPU via cpujob 1 CPU 3 GiB 35s for fixtures. Forecast 2–10 CPU-s (.0028 CPU-h), .9 GiB RSS vs 1.6s and .4 GiB imports. Grade-linked measurement via cpujob 2 CPUs 6 GiB 48s, 6–15 CPU-s (.0042 CPU-h), 4 GiB peak RSS, 1.2 GiB anonymous. Minimum 3s, 3.2 GiB mapped and .6 GiB anonymous for signed source verification, direct receiver-only lookups and resampling sufficient family counts. Profile initial blocks within the same stream. No model inference or GPU.

## 2026-12-12 · Before grade

38448 passed three physical-occurrence fixtures in 3.71 pytest seconds and .48 GiB sampled anonymous. These exercise retention states, repeated support across different owners, acquisition-only splits, within-scan mergers and an unmatched active position. Reuse the [allocation comparison](2026-12-12_discovery_mass-allocation-grade.md) grade reader to put both diagnostics on the same exact RR arrays, checking the factorial order before use. Add two synthetic fixtures for metric averaging and threshold ties. Repeat the original CPU fixture budget.

## 2026-12-12 · Physical support and paired changes

38466 passed all five fixtures in 3.88 pytest seconds with .48 GiB sampled anonymous. 38470 measured 17,351,851 physical occurrences on all 18,038 TRAIN receivers. The first four rows are exhaustive. The remaining rows are subsets of the fourth and can overlap. Fractions are relative to all physical power, averaged equally across owners. No individual peak or owner summaries were retained on disk.

| Physical occurrence | Count | Mean power fraction | Owners with ≥1 |
| --- | ---: | ---: | ---: |
| Neither support | 8,451,346 | .014629 | 14,206 |
| Old only | 3,352,685 | .012204 | 15,164 |
| New only | 170,056 | .001138 | 10,995 |
| Both supports | 5,377,764 | .972028 | 18,038 |
| Split | 1,834,885 | .498467 | 17,732 |
| Merged | 177,200 | .020416 | 13,673 |
| Split within one scan | 1,001,634 | .248760 | 17,374 |
| Merged within one scan | 76,475 | .001430 | 6,491 |

At the cap, 38.402% of previously retained peak occurrences disappear from the fine fragment channel. Mean retained physical power .984233 → .973167. Per-owner displaced fractions averaged .012643 of previously retained and .001264 of newly retained. Half of the split power (.500949) split exclusively between scans, below the forecast of ≥.70. Within-scan subdivision contributes comparably. A split counts the power of every contributing occurrence when a distinct destination is observed. Even a weak shoulder can mark a dominant peak as split. This does not mean that half of all physical power switched away from a dominant bin. [38428](2026-12-12_discovery_challenge-live.md) changed precision in another trained architecture, and [ion transfer](2026-12-12_discovery_ion-transfer.md) measures repeat-window perturbations independently of retention.

[38468](2026-12-12_discovery_mass-grade.md) observed .568604 for mass versus .576972 for Structure, Δ−.008368 against my +.010 prediction in [38438](2026-12-12_discovery_mass-spectra.md). The corresponding grade change under anchor was .558600 − .560656. Averaging the two grade changes yields −.005212. The following paired RR@25 differences include misses. Above each cutoff are 4,510 owners, with 13,528 in the complement. Each interval is simultaneous across the nine comparisons, using 4,096 family draws.

| Physical statistic and cutoff | Above cutoff | Complement | Difference |
| --- | ---: | ---: | ---: |
| Old retained power lost >.016987 | −.00693 [−.01815,+.00429] | −.00464 [−.01090,+.00162] | −.00229 [−.01489,+.01030] |
| Split power >.715346 | −.00484 [−.01601,+.00632] | −.00534 [−.01169,+.00102] | +.00049 [−.01222,+.01321] |
| Merged power >.013570 | −.00050 [−.01140,+.01040] | −.00678 [−.01316,−.00041] | +.00628 [−.00616,+.01873] |

No between-group difference resolved. In particular the prediction of more harm where subdivisions are extensive has no directional support here. The high displacement of weak physical occurrences is an exposure difference, with unresolved relevance to ranking. Reallocating high-resolution positions also changes the effective number of training owners per position, the local similarity geometry and how repeated observations reinforce one another. A cleaner measurement can select the original 128 cells first and preserve their strength while conditioning on their unrounded positions. This separates the competition for positions from extra precision.

The integrated profile used 1.521 CPU-s through 52 receivers, 1.601 through 475, including JIT. Full process 6.970 CPU-s (.00194 CPU-h), peak RSS 3.928 GiB. Timed scope 5.742 CPU-s and .787 GiB sampled anonymous. No GPU.

### Reproduction

```sh
scripts/host/cpujob --mem 3G --threads 1 --name mass-displacement-test --time-limit 35s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q --tb=short tests/test_discovery_mass_displacement.py
scripts/host/cpujob --mem 6G --threads 2 --name mass-displacement --time-limit 48s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.mass_displacement --grade 9ca01b990b7b5efaf45397820129c2065dd7f7c831a7779ddf22721194264d1e
```
