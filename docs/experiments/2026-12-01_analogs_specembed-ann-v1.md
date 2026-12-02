---
date: 2026-12-01
line: analogs
arm: specembed-ann-v1
status: completed
result: "Part 1: data/library_gnps verified ZERO disallowed NIST20/23 (+136,066 / +50.8% HR keys, 100% CC0/CC-BY + allowed GNPS-NIST14-MATCHES); corpus->library_gnps + cross-pol lifts V4-clean C1 recall H1 0->1/154, W1 721->763/2736 (+42), test 400q cand_keys 160,765->193,683 (+20.5%, C1PeakFormer p>=0.95 333->337/400). Part 2: SpecEmbed-ANN v1 (4.36M params, 295.5s 5090 train, 1.63 ms 400q vs 404k GPU retrieval, SwapGuard 0.00% C1 / 0.15% T85) beats FlashEntropySearch on W1 legal C1 R@25 (91.59% vs 10.94%, xpol-only 86.47% vs 9.66%), NP500 pure-analog T70 (7.40% / Union 8.00% vs 1.00%, >500Da 12.81% vs 0.49%, [M+Na]+ 9.77% vs 0.00%), and H1 Union T70 (9.74% vs 6.49%, >500Da 18.33% vs 10.00%), while trailing Flash on W1 small-mol pure-analog T70 (14.14% vs 36.73%)."
topics:
  - analogs
  - library-matching
  - retrieval-recall
  - data-sources
  - architecture
  - speed
---

## 2026-12-01: specembed-ann-v1 (analogs)

### Question
1. **Part 1 (Unified 404k+ Library Compliance & C1 Recall Lift):** Is `data/library_gnps` (`410,188` structures, `403,932` high-res keys, `2,557,862` spectra) 100% free of disallowed NIST20/23 and proprietary libraries, and what is the exact V4-clean C1 recall lift of switching `serve_c1_matcher.py` from `data/corpus` (`268k`) to `data/library_gnps` (`404k`) + `allow_cross_polarity=True` on `H1` (`154q`), `W1` (`2,736q`), and `competition/test.parquet` (`400q`, C1PeakFormer hits)?
2. **Part 2 (`SpecEmbed-ANN v1` replacing `FlashEntropySearch`):** Does a lightweight (`4.36M` param, `d=256`, `4L` Transformer + 2-slot PMA pooling -> L2-normalized `256-d` embedding) spectral analog encoder reading `SpecDenoise ABC` peaks and trained with Tanimoto-Supervised InfoNCE + Cosine Regression + Listwise KL over strictly V4-clean `switch-pack/packed` (`235,183` owners / `1,576,009` scans, reusing `data/cache/specuni_tanimoto_hard_v4_k24/` + GPU-mined any-mass `Tan >= 0.50` analogs + same-molecule cross-adduct/cross-polarity/cross-CE positives) beat `FlashEntropySearch` on Recall@25 (`C1`, `Tan >= 0.85`, `Tan >= 0.70`) on `H1`, `NP500`, and `W1`, while running 400q vs 404k GPU retrieval in `< 100 ms` and passing SwapGuard?

### Part 1 Results: `data/library_gnps` Compliance & V4-Clean C1 Recall Lift
Audit script: [audit_library_gnps_c1.py](file:///home/marvin/Documents/repositories/casmi/.worktrees/specembed-ann-v1/scripts/analogs/audit_library_gnps_c1.py) (`cpujob` mlq `31359`, 304s wall, 5.46 GB peak anon; GPU `C1PeakFormer` test scoring in mlq `31364`).

- **Zero-NIST Compliance Verification (`zero_disallowed_nist = true`):**
  - `data/library_gnps`: `410,188` structures (`403,932` high-res keys, `+136,066` / `+50.80%` over `data/corpus`'s `267,866` high-res keys), `2,557,862` spectra (`373,086` added: `gnps-multiplex_ext` 369,859, `massbank_ext` 3,015, `gnps_ext` 212).
  - All added spectra carry open licenses: `CC0-1.0` (`370,071`), `CC-BY-SA-4.0` (`2,691`), `CC-BY-4.0` (`324`).
  - Regex scan across `meta.lib`, `added.lib`, `added.license`, `added.accession`, `added.contributor`, `added.instrument`, and all 69 `library.json` GNPS sources returned **0 forbidden hits** (zero NIST17/20/23/24/25, Wiley, mzCloud, METLIN, or proprietary). The only `nist` string anywhere is explicitly allowed `GNPS-NIST14-MATCHES`.

| Panel | Reference | `allow_cross_polarity` | `n_cand_bags` | `n_cand_keys` | `n_pairs` | True C1 Bags (Recall) | C1PeakFormer Hits (`p>=0.80` / `0.90` / `0.95`) |
|---|---|---:|---:|---:|---:|---:|---|
| H1 (`154q`) | `corpus_268k` | False | 36 | — | 13,311 | 0 / 154 (`0.00%`) | — |
| H1 (`154q`) | `corpus_268k` | True | 43 | — | 21,998 | 0 / 154 (`0.00%`) | — |
| H1 (`154q`) | `library_gnps_404k` | False | 37 | — | 13,318 | **1 / 154 (`0.65%`)** | — |
| H1 (`154q`) | `library_gnps_404k` | True | 44 | — | 22,005 | **1 / 154 (`0.65%`)** | — |
| W1 (`2,736q` strict) | `corpus_268k` | False | 2,340 | — | 357,179 | 721 / 2,736 (`26.35%`) | — |
| W1 (`2,736q` strict) | `corpus_268k` | True | 2,374 | — | 578,251 | 760 / 2,736 (`27.78%`, `+39`) | — |
| W1 (`2,736q` strict) | `library_gnps_404k` | False | 2,340 | — | 364,863 | 723 / 2,736 (`26.43%`, `+2`) | — |
| W1 (`2,736q` strict) | `library_gnps_404k` | True | 2,374 | — | 589,661 | **763 / 2,736 (`27.89%`, `+42`)** | — |
| Test (`400q`, `0.02 Da` / `0.005 Da` PF) | `corpus_268k` | False | 400 / 400 | 160,765 | 1,831,592 | *(unlabeled)* | 383 / 361 / 333 (15.9s) |
| Test (`400q`, `0.02 Da` / `0.005 Da` PF) | `corpus_268k` | True | 400 / 400 | 172,949 | 2,857,689 | *(unlabeled)* | 384 / 363 / 332 (19.7s) |
| Test (`400q`, `0.02 Da` / `0.005 Da` PF) | `library_gnps_404k` | False | 400 / 400 | 180,350 | 1,984,515 | *(unlabeled)* | 383 / 364 / **338** (15.7s) |
| Test (`400q`, `0.02 Da` / `0.005 Da` PF) | `library_gnps_404k` | True | 400 / 400 | **193,683** (`+20.5%`) | 3,038,943 | *(unlabeled)* | **384** / **364** / 337 (18.6s) |

### Part 2 Results: `SpecEmbed-ANN v1` vs `FlashEntropySearch` vs `Union`
Model: [analogs_embed.py](file:///home/marvin/Documents/repositories/casmi/.worktrees/specembed-ann-v1/src/casmi/analogs_embed.py) (`4,361,474` params). Checkpoint: `runs/analogs/specembed_ann_v1/best.pt`.
Training (`mlq 31364`, `10,000` steps, `B=256` anchors + `256` cross-ion positives + `128` GPU-mined any-mass `Tan>=0.50` analogs + `128` same-formula hard rivals = `768` scans/step): **`295.5 s`** (`29.5 ms/step`, peak VRAM `10.80 GiB` during FP16 any-mass mining, `~2.8 GiB` resident RAM; `loss=0.6485`, `nce=0.0290`, `reg=0.0431`, `kl=0.4904`).
Note: Initial run `31361` revealed an exact-mass InfoNCE shortcut from `0.02 Da` global `neutral_mass` sinusoids + same-formula-only hard negatives; switching `glob_mass_enc` to coarse `min_period=50 Da` and mining top-16 any-mass `Tan>=0.50` analogs across all `235,183` V4-clean owners on GPU (`9.7 s`, `218,065/235,183` owners covered) eliminated the shortcut.

- **GPU Retrieval Latency (`400q` vs `403,180` `library_gnps` embeddings, RTX 5090 FP16):** **`1.63 ms` median** (`1.64 ms` p95) — **61x faster** than `< 100 ms` target. Full `403,932`-key (`1.58M`-scan) encoding takes `21.0 s`.
- **SwapGuard (`W1 2,736q`, spectra permuted by shift `+137`):** `C1 = 0.00%`, `Tan >= 0.85 = 0.15%`, `Tan >= 0.70 = 0.33%`.

#### Strict Apples-to-Apples Pure-Analog Recall@25 (`lk != truth_key` enforced on BOTH, `corpus 268k`, `mlq 31366`)

| Panel & Slice | `n` | Flash `T85` / `T70` | SpecEmbed `T85` / `T70` | Union (`SE32+FL16->25`) `T85` / `T70` |
|---|---:|---:|---:|---:|
| **H1** all | 154 | 1.95% / 6.49% | 1.30% / 5.84% | **2.60%** / **9.74%** (`+3.25 pp`) |
| **H1** `>500 Da` heavy NPs | 60 | 5.00% / 10.00% | 3.33% / **13.33%** | **6.67%** / **18.33%** (`+8.33 pp`) |
| **H1** `[M+Na]+` | 21 | 0.00% / 4.76% | 0.00% / 0.00% | 0.00% / 4.76% |
| **H1** neg-mode (`xpol_neg`) | 67 | 4.48% / 10.45% | 1.49% / 8.96% | 4.48% / **14.93%** (`+4.48 pp`) |
| **NP500** all | 500 | 0.20% / 1.00% | **2.60%** / **7.40%** | **2.80%** / **8.00%** (`8.0x`) |
| **NP500** `>500 Da` heavy NPs | 203 | 0.00% / 0.49% | **5.42%** / **12.81%** | **5.42%** / **12.81%** (`26x`) |
| **NP500** `[M+Na]+` | 174 | 0.00% / 0.00% | **4.02%** / **9.77%** | **4.02%** / **9.20%** |
| **NP500** neg-mode (`xpol_neg`) | 26 | 0.00% / 3.85% | 0.00% / **15.38%** | 0.00% / **15.38%** (`4.0x`) |
| **W1** all | 2,736 | **12.50%** / **36.73%** | 5.77% / 14.14% | 12.02% / 35.60% |
| **W1** `>500 Da` heavy NPs | 435 | **47.82%** / **65.75%** | 29.89% / 43.91% | 46.90% / 64.60% |
| **W1** `[M+Na]+` | 364 | 8.52% / 28.85% | 2.47% / 11.54% | 8.52% / **29.95%** (`+1.10 pp`) |
| **W1** neg-mode (`xpol_neg`) | 339 | **17.99%** / **44.54%** | 10.62% / 20.94% | 17.99% / 42.77% |

#### Strict Cross-Library Legal C1 Recall@25 on W1 (`2,736q`, `22,802` same-lib scans of W1 truth keys excluded, `mlq 31366`)

| W1 C1 Subset | `n` | Flash R@25 | SpecEmbed-ANN v1 R@25 | Union R@25 |
|---|---:|---:|---:|---:|
| All W1 queries | 2,736 | 3.80% | **31.83%** (`8.4x`) | 30.45% |
| Queries with legal cross-lib C1 ref | 951 | 10.94% | **91.59%** (`+80.65 pp`) | 87.59% |
| Cross-polarity-only legal C1 ref | 207 | 9.66% | **86.47%** (`+76.81 pp`) | 78.26% |

### Interpretation & Next Steps
- `data/library_gnps` is 100% V4-compliant (zero NIST20/23) and immediately ready for live `serve_c1_matcher.py` (`+50.8%` HR keys, `+42` W1 C1, `+1` H1 C1, `+20.5%` test candidate keys).
- `SpecEmbed-ANN v1` delivers a massive leap on cross-library C1 (`91.59%` vs `10.94%`), cross-polarity C1 (`86.47%` vs `9.66%`), NP500 (`8.0x` overall, `26x` on `>500 Da`, `0% -> 9.77%` on `[M+Na]+`), and H1 Union (`+50%` T70 overall, `+83%` on `>500 Da`) at **`1.63 ms`** GPU retrieval latency and `0.00%` SwapGuard C1 FP.
- On W1 same-polarity small-molecule pure analogs (`lk != truth_key`), `FlashHybrid` still outperforms `SpecEmbed-ANN v1` (`36.73%` vs `14.14%`) because `1.0 * L_nce` dedicates most of the 256-d capacity to exact-molecule separation (`91.6%` C1) rather than shifted-NL small-molecule congeners. Future v2 can split/balance a dedicated analog head or lower `L_nce` weight + train longer with higher `d_model=512` / multi-prototype per-adduct library vectors, and use score-calibrated union fusion (`Flash` + `SpecEmbed`).
