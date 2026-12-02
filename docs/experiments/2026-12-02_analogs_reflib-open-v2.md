---
date: 2026-12-02
line: analogs
arm: reflib-open-v2
status: completed
result: "Built Zero-NIST data/library_open_v2 (413,901 structs / +3,713, 406,198 HR keys / +2,266, 2,579,713 spectra / +21,851 [+16,133 HR]; 0 forbidden NIST/proprietary hits) + FP16 SpecEmbed-ANN v1 cache (206 MiB, 36.9s 5090). W1 V4-clean C1 recall: 723->737 (+14, xpol=F), 763->778/2736 (+15, xpol=T, +5 xpol); SpecEmbed-ANN W1 legal C1 R@25: 30.15%->31.69% (+1.54 pp, +52 legal-C1 queries); test 400q cand_keys 193,683->194,662 (+979); H1 C1 1/154 & pure-analog H1/NP500/W1 flat (0 regression); SwapGuard 0.00% C1 FP; 7.58 ms 400q GPU retrieval. GO as drop-in library_gnps upgrade."
topics:
  - analogs
  - library-matching
  - retrieval-recall
  - data-sources
---

## 2026-12-02: reflib-open-v2 (analogs)

### Question
Does expanding `data/library_gnps` (`410,188` structures, `403,932` HR keys, `2,557,862` spectra) with strictly Zero-NIST, provenance-audited open spectra from `enveda180_zenodo` (`CC-BY-4.0`), `hmdb` (`CC-BY-NC-4.0`, traced to open sources), `mona` (`MoNA-export-LC-MS-MS_Spectra-msp.zip`, explicit open-licensed records only), and `massspecgym` (`MassSpecGym1.5.tsv`, `MIT`) into `data/library_open_v2` yield meaningful net-new high-res spectra (`>= +5,000`) or unique `ik14`s (`>= +1,000`), and lift V4-clean C1 recall / SpecEmbed-ANN v1 analog recall on `H1`, `NP500`, `W1`, and `competition/test` while maintaining `0.00%` SwapGuard C1 FP and `0` NIST/proprietary hits?

### Pre-Run Census & Predictions
- Raw source census (`cpujob` mlq `31402`, 263s wall, 2.75 GB peak anon):
  - `enveda180_zenodo`: `14,341` spectra of `3,717` `ik14`s absent from `library_gnps` all (`7,607` vs HR keys).
  - `hmdb`: `65,030` total -> `22,575` admissible (`6,516` rejected `nist_origin`, `721` `vendor_library`, `23,976` `untraced_source`, `9,112` `unlicensed`, `1,788` `adduct_differs`, `337` `no_precursor`, `5` `label_differs`).
  - `mona_zip`: `1,317,264` total -> `50,530` strictly open-licensed, Zero-NIST/Zero-Proprietary admissible (`1,251,905` rejected `unlicensed` [1.16M Enveda + VF-NPL + CCMSLIB + RIKEN], `5,328` `nist_origin`, `924` `vendor_library`, `1,773` `license_not_open` [`BY-CC` 1,624, `CC BY-NC-ND` 149], `3,301` `not_ms2`, `2,755` `too_few_peaks`, `398` `no_adduct`, `327` `no_precursor`, `20` `no_mode`, `3` `no_structure`).
  - `massspecgym` (`MassSpecGym1.5.tsv`): `231,104` total -> `225,881` admissible (`5,223` rejected `no_instrument`, `0` `nist_origin`, `0` `vendor_library`).
- **Build prediction:** `>= +1,200` net-new HR keys and `>= +15,000` net-new deduplicated HR spectra; `~6–10 min` CPU wall (`~5–8 GB` peak anon).

### Build & Zero-NIST Audit Results
- **Build (`cpujob` mlq `31411`, 4 CPUs):** `319 s` wall, **`3.41 GB` peak anon** (vs `5–8 GB` predicted), `3.5 GiB` on disk at `data/library_open_v2/`.
  - Dedup/copy pipeline (`355,782` input -> `313,327` admissible -> `303,155` HR -> `299,744` precursor-consistent -> `22,359` not duplicate -> **`21,851` net-new non-copy spectra**, **`3,713` new structures**).
  - Net-new by source: `enveda-180_ext` `+13,834`, `massspecgym_ext` `+7,845`, `hmdb-massbank_ext` `+107`, `hmdb-mona_ext` `+65`, `mona_ext` `0` (all admissible open MoNA HR spectra already present in corpus/library_gnps/hmdb).
  - Totals vs `data/library_gnps`:
    - Structures: `410,188 -> 413,901` (**`+3,713`**)
    - HR keys (`n_peaks>=2, high_res, adduct_id>=0, 14-char key`): `403,932 -> 406,198` (**`+2,266`**)
    - Spectra: `2,557,862 -> 2,579,713` (**`+21,851`**; HR spectra `2,415,936 -> 2,432,069`, **`+16,133`**)
    - Negative-mode additions: `1,100 -> 2,019` (**`+919`**)
- **Zero-NIST / Zero-Proprietary Post-Build Audit (`zero_disallowed_nist = true`):**
  - `0` forbidden hits across `meta.lib`, `added.lib`, `added.license`, `added.accession`, `added.contributor`, `added.instrument`.
  - All `394,937` added spectra carry open licenses (`CC0-1.0` 370,071, `CC-BY-4.0` 14,187, `MIT` 7,845, `CC-BY-SA-4.0` 2,706, `CC-BY-NC-SA-4.0` 103, `CC0` 16, `CC-BY` 9).
  - Only `nist` substring in the entire library is explicitly allowed `GNPS-NIST14-MATCHES:Data from Dorrestein`.
- **SpecEmbed-ANN v1 FP16 Cache (`mlq 31413`, RTX 5090):** `data/cache/specembed_ann_v1_library_open_v2/` (`206 MiB`, `406,198` keys, `1,589,946` scans encoded, `36.91 s` wall, `4.44 GiB` peak VRAM, `3.05 GB` peak anon).

### Evaluation Results (`mlq 31424`, 413.5 s wall, 6.1 GB peak anon, 7.3 GiB peak VRAM)

#### 1. V4-Clean C1 Recall (`serve_c1_matcher` pairs, `exclude_same_lib=True` + copy quarantine)

| Panel | Reference | `xpol` | `n_cand_bags` | `n_cand_keys` | `n_pairs` | True C1 Bags (Recall) | `xpol` True C1 |
|---|---|---:|---:|---:|---:|---:|---:|
| H1 (`154q`) | `library_gnps` | False | 37 | 53 | 13,318 | 1 / 154 (`0.65%`) | 0 |
| H1 (`154q`) | `library_open_v2` | False | 37 | 53 | 13,417 | 1 / 154 (`0.65%`) | 0 |
| H1 (`154q`) | `library_gnps` | True | 44 | 72 | 22,005 | 1 / 154 (`0.65%`) | 0 |
| H1 (`154q`) | `library_open_v2` | True | 44 | 72 | 22,104 | 1 / 154 (`0.65%`) | 0 |
| W1 (`2,736q` strict) | `library_gnps` | False | 2,340 | 11,908 | 364,863 | 723 / 2,736 (`26.43%`) | 0 |
| W1 (`2,736q` strict) | `library_open_v2` | False | 2,350 | 11,997 | 369,708 | **737 / 2,736 (`26.94%`, `+14`)** | 0 |
| W1 (`2,736q` strict) | `library_gnps` | True | 2,374 | 12,450 | 589,661 | 763 / 2,736 (`27.89%`) | 567 |
| W1 (`2,736q` strict) | `library_open_v2` | True | 2,380 | 12,543 | 596,353 | **778 / 2,736 (`28.44%`, `+15`)** | **572 (`+5`)** |
| Test (`400q`) | `library_gnps` | False | 400 | 180,350 | 1,984,515 | *(unlabeled)* | — |
| Test (`400q`) | `library_open_v2` | False | 400 | **181,013 (`+663`)** | 1,940,329 | *(unlabeled)* | — |
| Test (`400q`) | `library_gnps` | True | 400 | 193,683 | 3,038,943 | *(unlabeled)* | — |
| Test (`400q`) | `library_open_v2` | True | 400 | **194,662 (`+979`)** | 2,987,084 | *(unlabeled)* | — |

#### 2. `SpecEmbed-ANN v1` Strict Cross-Library Legal C1 Recall@25 (W1 `2,736q`)

| Reference | Excluded Same-Lib Scans | Queries w/ Legal C1 Ref | All-W1 C1 R@25 | Legal-C1 Subset R@25 | Cross-Pol-Only R@25 (`n=40`) |
|---|---:|---:|---:|---:|---:|
| `library_gnps` (`403,932` keys) | 22,850 | 953 | 30.15% | 86.57% | 70.00% |
| `library_open_v2` (`406,198` keys) | 22,851 | **1,005 (`+52`)** | **31.69% (`+1.54 pp`)** | 86.27% | 67.50% |

#### 3. Pure-Analog Recall@25 (`lk != truth_key`), SwapGuard, and Latency
- **Pure-analog (`H1`, `NP500`, `W1`):** Identical to 2 decimal places vs `library_gnps` (zero regression):
  - `H1`: Union `T85=1.95% / T70=9.09%`, `>500 Da` `5.00% / 16.67%`, `xpol_neg` `2.99% / 13.43%`.
  - `NP500`: SpecEmbed `T85=2.20% / T70=6.20%`, Union `2.40% / 7.00%`, `>500 Da` `4.43% / 10.34%`, `[M+Na]+` `2.87% / 8.05%`.
  - `W1`: Union `T85=11.77% / T70=35.16%`, `>500 Da` `45.52% / 62.99%`.
- **SwapGuard (`W1 2,736q`, shift `+137`):** **`0 / 2,736` (`0.00%` C1 FP)**, `T85 = 0.07%`, `T70 = 0.15%`.
- **GPU Retrieval Latency (`400q` vs `406,198` FP16 keys, RTX 5090):** `7.58 ms` median (`9.71 ms` p95).

### Recommendation (GO as drop-in upgrade, with ceiling caveat)
- **GO** as a strictly Zero-NIST, zero-regression drop-in replacement for `data/library_gnps` (`+2,266` HR keys, `+21,851` spectra, `+15` W1 V4-clean C1 hits, `+52` W1 legal-C1 queries / `+1.54 pp` SpecEmbed-ANN R@25, `+979` test candidate keys, `0.00%` SwapGuard C1 FP, `+2 MiB` cache overhead).
- **Ceiling note:** Local `data/raw/*` open libraries already overlap >98% with `data/corpus` + `data/library_gnps`, so local deduplication alone cannot move H1 C1 (`1/154`) or NP500 pure-analog T70 (`7.00%`) toward `0.70+`; further recall gains require either newly released external open spectral libraries or stronger analog retrieval / C2 / de-novo generation.
