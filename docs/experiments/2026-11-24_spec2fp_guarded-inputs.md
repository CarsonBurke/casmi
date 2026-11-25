---
date: 2026-11-24
line: spec2fp
arm: guarded-inputs
status: completed
topics: eval-protocol, shortcut-leakage, metric-key, inverse
result: "Bound 1,626,517 jointly guarded annotated fit scans (97.0%), including 320,230 public NP; zero held exact keys or fit–selection key overlap. Shared annotations cover 2,540 of 13,895 internal selection scans."
code: scripts/spec2fp/population.py
scratch: data/tmp/spec2fp_20261124/population
---

## 2026-11-24 · Spec2FP physical training population

The from-scratch reader will predict several fingerprint families from measured peaks and their formula-conditioned neutral products and losses. Its two outputs estimate a formula-only bit law and a spectrum-conditioned residual. Score the independent bit likelihood ratio separately from the contrastive readout. The [P3 result](2026-11-12_legacy_november-6-p3-spectrum-fingerprint-feature-likelihood-frozen.md), found via `casmi.records find 'P3 spectrum-to-fingerprint'`, measured .196 same-formula RR and −.0007 [−.0049, +.0034] fused after fine-tuning the incumbent inverse tower on raw fingerprint likelihood. The [pretrained MIST transfer](2026-11-19_legacy_frigid-audit-frigid-mist-code-audit-and-cpu-reads-on-writer.md) reported .264 fingerprint Tanimoto on its CASMI spectra. The current recipe changes the input, objective, chemistry mixture, and embargo. It uses measured training data from the allowed corpus.

**Prediction.** Of the 1,676,597 signed simdata fit scans, ≥90% will be compatible with the existing isotope-aware 128-peak archive. Expect ≥250,000 public NP scans, and zero protected exact keys across fit and internal selection after binding the physical rows. The archive's original training roles explicitly excluded old validation scans, so fewer than 10% of the signed 13,895 selection scans may have an existing annotation. If this holds, annotate that internal selection population once under its own formulas and keep the external panels for the frozen gate.

**Method.** Assert the writer archive's physical corpus ordinals, owners, adduct IDs, precursor values, same neutral formula and peak offsets. Use the signed simdata v2 fit and selection scans and apply the [analog-ctx embargo](2026-11-24_analog-ctx_guarded-coverage.md) with full-library n≥1 copy closure, registered series and whole-source masks, np500 and H1 physical direct-copy checks, and processed W1 copies. Report strata from physical scan source and the bound catalogue NP flags. The output is a row locator. It reuses the stored annotations and holds no new per-peak arrays.

**Compute before submission.** Estimate .015 CPU-h, zero GPU-s and 1.6 GiB peak anonymous. The minimum is one projected read of the 2.18M-row corpus and 1.87M-row annotation metadata, a linear masked join with the released owner table, and the existing acquisition closure. Forecast a payload floor of .40 GiB and CPU floor .004 CPU-h. Admit two CPUs and 3 GiB memory; set a 2-minute limit including cold reads and exact-key checks.

### 2026-11-24 · Peak-count binding correction

Job 25011 stopped before publishing rows. The 128-peak archive links its acquisition metadata to WPack2, whose stored `n_peaks` caps the same scans at 64. The physical rows and original counts agree. Validate the 128-peak payload against the signed cap and raw offsets, and use its actual counts in the census. All 887,363 rows that disagree with the linked 64-peak count agree with min(raw count, 128). Retry under the same resource forecast.

### 2026-11-24 · Result

Job 25013 bound 1,626,517 of 1,676,597 signed fit scans (97.0%) across 247,622 distinct physical owners. The archive fit includes 320,230 public NP scans from 16,311 owners, 519,452 other public scans and 786,835 Enveda-180 scans. The latter represent 48.4% of available scans. The training sampler will cap their realized share at 25%. The extra physical reference embargo removed none of the signed rows present in the archive. There were zero outer exact keys and zero fit–selection exact-key overlap.

The archive covered 2,540 of 13,895 internal selection scans (18.3%), including 1,486 public NP scans. The selection overlap was higher than predicted and has no public-other scans. The [internal calibration supplement](2026-11-24_spec2fp_internal-calibration-inputs.md) restores the missing safe scans. Job 25013 used 7.66 CPU-s, 1.09 GiB peak anonymous and 2.85 GiB inclusive. [Population receipt](../../data/tmp/spec2fp_20261124/population/population.json)
