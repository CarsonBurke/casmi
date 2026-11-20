# NN-FP baselines: nearest-neighbour baselines for fingerprint prediction from MS/MS spectra under different assumptions

| | |
|---|---|
| Authors, venue, year | Ling Min Serena Khoo (MIT). arXiv report, 30 Sep 2026 (v1, only version as of 2026-11-19); 6 pages, no venue. Follows Khoo and Barzilay, "Why machine learning fails at mass spectrometry for small molecules", Nature Metabolism 8:1247 (2026), which we have not read. |
| Links | arXiv 2610.02249 (https://arxiv.org/abs/2610.02249). Code: a public GitHub repo (`benchmarked_models/nearest_neighbour/run_nn.py`); the paper does not give the URL. |
| Full text | [full/nn-fp-baselines.md](full/nn-fp-baselines.md) |
| Task | Baselines for inverse prediction (spectrum → fingerprint), i.e. the conditioning signal of fingerprint-to-structure generators |
| Input → output | MS/MS spectrum (± formula, ± formula-annotated peaks) → 4096-bit Morgan r2 fingerprint copied or averaged from training neighbours |

## Claim in one paragraph

Nearest-neighbour retrieval over the training split is a strong fingerprint predictor, but how strong depends
on what the method is told at inference. The report compares five spectral similarities (cosine, modified
cosine, neutral-loss cosine, DreaMS embedding cosine, binned cosine) under three assumptions: no formula, the
true formula (retrieve among same-formula training spectra), and peaks annotated with subformulas of the true
formula. MIST takes the third kind of input. Formula-annotated peaks give the best fingerprints on every split.
A "sub-formula rule" scores training spectra by fragment and neutral-loss subformula tokens plus a
heteroatom-weighted formula similarity, then softmax-averages the top-k fingerprints. It reaches a Jaccard
index of 0.337 / 0.381 on NPLIB1 / MassSpecGym scaffold splits and 0.757 / 0.937 on random splits. On scaffold
splits the formula filter alone helps little, because only 38–41 % of test formulas occur in training. The
report gives no neural-model numbers on the same splits, so it sets baselines rather than claiming to beat MIST.

## Method

- **Assumption 1 (no formula).** Copy the fingerprint of the most similar training spectrum over the whole
  training split.
- **Assumption 2 (formula).** Restrict to same-formula training spectra; fall back to the whole training split
  when there are none.
- **Assumption 3 (formula-annotated peaks).**
  - The 100 most intense peaks are annotated by mass decomposition against the true precursor-ion formula
    F+, within max(0.01 Da, 20 ppm).
  - Each annotated peak contributes a fragment token f and a loss token F+ − f, weighted by sqrt(I). Their L2-
    normalised sparse vectors give s_SF.
  - s_F is an element-weighted Bray–Curtis similarity of the formulas, with heteroatoms weighted w and C, H
    weighted 1.
  - Score = s_SF + α·s_F. The prediction is the softmax(T)-weighted mean of the top-k training fingerprints.
  - Variants: (i) same-formula retrieval with the spectral similarity, using the rule only when no same-formula
    training spectrum exists; (ii) the rule for every spectrum.
  - w, α, T and k are picked on validation; MassSpecGym scaffold uses w = 8, α = 1, T = 0.05, k = 20.
- **Metrics.**
  - Jaccard (Tanimoto) of the prediction binarised at 0.5 against the true Morgan r2 4096-bit fingerprint.
  - Cosine of the raw prediction against the true fingerprint.

## Data

- **Benchmarks.** NPLIB1 and MassSpecGym, each under the author's own scaffold split and a random split, not
  MassSpecGym's official MCES split.

  | Dataset | Split | Train | Val | Test | Formula coverage | Structure leakage | Single-neighbour FP oracle |
  |---|---|---|---|---|---|---|---|
  | NPLIB1 | Scaffold | 12,909 | 2,688 | 2,689 | 38.2 % | 1.6 % | 0.523 |
  | NPLIB1 | Random | 12,800 | 2,742 | 2,744 | 80.7 % | 62.9 % | 0.870 |
  | MassSpecGym | Scaffold | 76,243 | 16,041 | 16,042 | 41.0 % | 14.3 % | 0.562 |
  | MassSpecGym | Random | 75,828 | 16,248 | 16,250 | 97.1 % | 95.3 % | 0.977 |

  Table 3. "Leakage" is the share of test spectra whose InChIKey14 occurs in training. The FP oracle is the mean
  best Tanimoto from the true fingerprint to any training fingerprint.
- **Inputs.** DreaMS is the pretrained checkpoint without contrastive fine-tuning.
- **Forbidden-source flags.** These are the same benchmarks as elsewhere: MassSpecGym includes
  GNPS-NIST14-MATCHES and HMDB-derived spectra, and NPLIB1's provenance is disputed. Nothing here needs those
  sources; the method is training-free and runs on any library, ours included.

## Results

Table 1: Jaccard (Tanimoto) of the binarised predicted fingerprint against the truth, mean over the test split.

| Assumption | Similarity | NPLIB1 scaffold | NPLIB1 random | MSG scaffold | MSG random |
|---|---|---|---|---|---|
| (1) No formula | Cosine | 0.208 | 0.519 | 0.235 | 0.740 |
| | Modified cosine | 0.236 | 0.517 | 0.246 | 0.700 |
| | Neutral-loss cosine | 0.187 | 0.533 | 0.220 | 0.749 |
| | DreaMS cosine | 0.263 | 0.691 | 0.299 | 0.895 |
| | Binned cosine | 0.178 | 0.592 | 0.231 | 0.850 |
| (2) Formula | Cosine | 0.221 | 0.717 | 0.278 | 0.933 |
| | Modified cosine | 0.242 | 0.732 | 0.291 | 0.934 |
| | Neutral-loss cosine | 0.206 | 0.707 | 0.268 | 0.936 |
| | DreaMS cosine | 0.259 | 0.745 | 0.308 | 0.945 |
| | Binned cosine | 0.197 | 0.696 | 0.258 | 0.929 |
| (3) Formula-annotated peaks | Cosine + sub-formula | 0.309 | 0.753 | 0.365 | 0.937 |
| | Modified cosine + sub-formula | 0.309 | 0.752 | 0.365 | 0.937 |
| | Neutral-loss cosine + sub-formula | 0.308 | 0.751 | 0.364 | 0.942 |
| | DreaMS cosine + sub-formula | 0.311 | 0.758 | 0.371 | 0.947 |
| | Binned cosine + sub-formula | 0.312 | 0.752 | 0.365 | 0.935 |
| | Sub-formula rule only | **0.337** | 0.757 | **0.381** | 0.937 |

Table 2 (cosine of the raw prediction): the sub-formula rule alone gives 0.528 / 0.842 / 0.556 / 0.952, the best
on both scaffold splits.

- Under assumption 2 on scaffold splits, test spectra with no same-formula training spectrum are predicted
  poorly: Jaccard 0.135–0.236 on NPLIB1 and 0.119–0.194 on MassSpecGym.
- Under assumption 3 the choice of spectral similarity barely matters: the five variants lie within 0.013.

## Limitations and caveats

- **No neural comparison.** There are no MIST or other learned numbers on these splits. Whether NN matches MIST
  rests on the cited Comment and on Wild/Gupta, not on this report.
- **Not the official split.** The scaffold splits are the author's own (MassSpecGym scaffold leaks 14.3 % of
  test structures), so results are not comparable with MCES-split MIST numbers.
- **Metric choice.** Fingerprint Jaccard is only a proxy for downstream generation or retrieval accuracy.
- **Oracle input.** The true formula is used in assumptions 2 and 3.

## Relevance to CASMI

- **Hardest honest split.** NPLIB1 scaffold at 0.337 Jaccard (FP oracle 0.523) and MassSpecGym scaffold at
  0.381 (oracle 0.562).
  - FRIGID's Table 9 links fingerprint Tanimoto to de novo top-1: ≥ 0.75 gives 42–60 % top-1, 0.25–0.5 gives
    3–6 %.
  - A mean of 0.34–0.38 sits in the band where generators rarely hit exactly.
  - Out-of-series fingerprint quality is the binding limit for every fingerprint-conditioned writer (GEMS
    shows the same with its exact-fingerprint oracle).
- **Leakage and oracle use.** The true formula is used, which is fair for us. The random-split numbers (0.94)
  are mostly copies of the same structure (95 % structure leakage on MassSpecGym random).
- **For our losses.**
  - This is the cheapest possible prior on fingerprint bits: subformula-token nearest neighbours over our 2.18M
    allowed spectra.
  - It is a fair baseline for our inverse model's fingerprint head and for the conditioning of any writer we
    train. Our c2 / inverse model should be compared with it on our series-held-out panels before we claim the
    encoder adds structure information beyond library lookup.
  - On novel truths (no same-formula, same-series neighbour), the report predicts weak conditioning. That fits
    our measured low value of every writing mechanism.
- **Reach versus verification.** Nothing direct. A fingerprint used to rank near isomers inherits this
  ceiling. The single-neighbour oracle of 0.52–0.56 on scaffold splits says that copying a neighbour's
  fingerprint cannot separate a truth from its series siblings.
