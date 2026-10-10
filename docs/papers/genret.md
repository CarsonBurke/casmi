# GLMR: Breaking the Modality Barrier: Generative Modeling for Accurate Molecule Retrieval from Mass Spectra

| | |
|---|---|
| Authors, venue, year | Yiwen Zhang, Keyan Ding, Yihang Wu, Xiang Zhuang, Yi Yang, Qiang Zhang, Huajun Chen (Zhejiang University); AAAI 2026 (arXiv comment "Accepted by AAAI 2026"); arXiv v1 2025-11-09 |
| Links | arXiv https://arxiv.org/abs/2511.06259 ; no code or checkpoint link in the paper |
| Full text | [full/genret.md](full/genret.md) |
| Task | inverse retrieval (contrastive pre-retrieval + generate-then-rerank); de novo generation used only as a reranking signal |
| Input → output | MS/MS peak list (m/z, intensity; no formula, adduct or CE input) + candidate library → reranked candidate list (top-K=40 from pre-retrieval) |

Slug is `genret`; the method's own name is GLMR (Generative Language Model-based Retrieval).

## Claim in one paragraph

GLMR retrieves the top-40 candidates from a library with a CLIP-style spectrum/SMILES contrastive model, then feeds the query spectrum plus those 40 candidates (via cross-attention) into a ChemFormer decoder that generates one SMILES. The candidates are reranked by cosine similarity between the ChemFormer embedding of the generated molecule and each candidate's embedding. On MassSpecGym retrieval it reports Recall@1 64.17% (mass-based candidate lists) and 68.48% (formula-based), against 17.6% and 11.8% for JESTR in the same table (Table 1). Without the generation stage, its own pre-retrieval gets 20.34% / 46.03% (Table 4). As a pure generator it does not beat DiffMS on MassSpecGym similarity metrics (Table 3).

## Method

- Pre-retrieval (Sec. 3.1, App. B): the molecular encoder is a frozen pretrained ChemFormer (BART) encoder with 4 layers and d=256. It reads SMILES with a prepended [CLS] token, whose hidden state is the molecule embedding. The spectral encoder is trained from scratch: an FC layer, then 6 transformer encoder layers over up to 61 (m/z, relative intensity) tuples. It uses no binning, no formula and no subformula annotation, and its output is mean-pooled. The loss is a symmetric InfoNCE with tau = 0.1. For mol->spec, negatives are intensity-perturbed copies of the spectrum (N = 1). For spec->mol, negatives are other molecules in the batch (M = 1 per App. B). Training runs 300 epochs, AdamW, lr 1e-4, weight decay 0.1. Retrieval uses cosine similarity, and the top K = 40 candidates are kept.
- Generative stage (Sec. 3.2): the spectral encoder outputs the token sequence H^s and the molecular encoder outputs H^m_K for each of the K candidates (token-level). A cross-fusion module (queries from the spectrum; keys and values from the candidates) produces H^ca. A ChemFormer decoder (4 layers, initialised from pretrained weights) generates SMILES autoregressively. Training uses token-level cross-entropy for 30 epochs; both encoders are frozen, and only the fusion module and decoder are trained. The paper does not say how candidate sets are built at training time (e.g. whether the true molecule can appear among the K context candidates during training).
- Inference (App. B): beam search with beam 5 and max length 512. Only the first beam output is used. It is encoded with the ChemFormer encoder, and the K = 40 pre-retrieved candidates are reranked by cosine(E_gen, E_cand). Candidates outside the top-40 keep no defined position in the reported description (Recall@20 is computed within the reranked list).
- Total parameter count is 13.6M. Inference takes 0.41 s for pre-retrieval plus 0.69 s for generative retrieval per instance on MassSpecGym (Table A3; hardware not stated).

## Data

- Training: MassSpecGym training split only, for both stages (Sec. 4.1). The paper does not state whether MassSpecGym's MCES split and candidate lists are used unchanged; it implies the standard benchmark ("weight-based" = MassSpecGym mass-based candidates, "formula-based" = formula-based candidates).
- Evaluation: the MassSpecGym test set, plus the new MassRET-20k. **MassRET-20k is built from NIST20** (App. A) and is a zero-shot test set of about 20k spectra. It removes SMILES that occur in MassSpecGym train, covers 12 adducts, and all entries have NCE. Its candidate libraries are not described beyond "weight-based" and "formula-based". Forbidden for us: NIST20 is evaluation-only here; the model itself is trained on MassSpecGym only. ChemFormer weights come from ZINC pretraining (allowed).

## Results

All rows below are from one run of each method, with no seeds or error bars. The paper does not say whether baseline numbers were re-run or copied. Its MIST and JESTR rows do not obviously match other papers' quotes of MassSpecGym's baselines: MetGenX's SI Table 1 quotes MassSpecGym's MIST at 9.57% hit@1 (candidate setting not stated there), while GLMR lists MIST at 18.455% mass-based and 10.942% formula-based.

Table 1, MassSpecGym retrieval (%; MCES@1 is an edit distance, lower is better):

| Library | Method | R@1 | R@5 | R@20 | MRR | MCES@1 |
|---|---|---|---|---|---|---|
| Mass-based | Random | 0.296 | 1.874 | 7.684 | 1.319 | 31.01 |
| Mass-based | DeepSets | 1.117 | 4.049 | 13.459 | 3.923 | 25.47 |
| Mass-based | Fingerprint FFN | 3.076 | 9.211 | 22.699 | 7.477 | 23.85 |
| Mass-based | DeepSets + Fourier | 9.028 | 21.081 | 38.898 | 15.679 | 20.87 |
| Mass-based | MIST | 18.455 | 40.009 | 64.388 | 29.302 | 15.37 |
| Mass-based | JESTR | 17.617 | 40.355 | 64.764 | 29.121 | 15.82 |
| Mass-based | GLMR | 64.172 | 72.961 | 78.782 | 67.817 | 11.14 |
| Formula-based | Random | 2.470 | 10.584 | 21.251 | 5.411 | 13.51 |
| Formula-based | DeepSets | 4.699 | 12.355 | 29.289 | 9.901 | 13.12 |
| Formula-based | Fingerprint FFN | 4.978 | 15.505 | 33.168 | 11.193 | 13.09 |
| Formula-based | DeepSets + Fourier | 10.104 | 22.015 | 40.681 | 16.967 | 13.01 |
| Formula-based | MIST | 10.942 | 23.815 | 44.634 | 18.257 | 12.75 |
| Formula-based | JESTR | 11.772 | 33.258 | 61.006 | 22.825 | 11.73 |
| Formula-based | GLMR | 68.478 | 78.087 | 84.216 | 72.472 | 5.05 |

Table 4, MassSpecGym ablation (same columns):

| Library | Variant | R@1 | R@5 | R@20 | MRR | MCES@1 |
|---|---|---|---|---|---|---|
| Mass-based | w/o generative retrieval (contrastive only) | 20.341 | 52.789 | 74.630 | 32.190 | 22.45 |
| Mass-based | w/o pre-retrieval (generation without candidate context) | 41.501 | 59.313 | 73.279 | 49.714 | 18.92 |
| Mass-based | GLMR | 64.172 | 72.961 | 78.782 | 67.817 | 11.14 |
| Formula-based | w/o generative retrieval | 46.030 | 67.925 | 83.202 | 55.900 | 7.83 |
| Formula-based | w/o pre-retrieval | 52.968 | 70.460 | 83.214 | 60.805 | 7.27 |
| Formula-based | GLMR | 68.478 | 78.087 | 84.216 | 72.472 | 5.05 |

Table 2, MassRET-20k (NIST20, zero-shot), GLMR vs best baseline: mass-based R@1 54.042, R@5 64.347, R@20 72.984, MRR 58.835, MCES@1 12.08 (JESTR: 16.490 / 38.450 / 60.636 / 27.454 / 18.03). Formula-based: 51.141 / 60.062 / 70.671 / 55.565 / 6.94 (JESTR: 7.440 / 23.314 / 47.356 / 16.282 / 11.86). Ablation in App. Table A2: w/o generation R@1 15.234 (mass) and 36.448 (formula); w/o pre-retrieval 34.563 and 42.065.

Table 3, de novo generation quality on the MassSpecGym test set. Baselines are copied from the DiffMS and MADGEN papers. These are top-1 metrics from GLMR's single beam-5 output; DiffMS uses the true formula and GLMR does not:

| Method | MCES | Morgan Tanimoto | RDK Tanimoto |
|---|---|---|---|
| SMILES-Trans | 79.39 | 0.07 | 0.03 |
| SELFIES-Trans | 33.28 | 0.10 | 0.08 |
| Spec2Mol | 37.76 | 0.12 | 0.19 |
| MADGEN_Pred | 74.19 | 0.08 | 0.13 |
| DiffMS | 18.45 | 0.28 | 0.49 |
| GLMR generator | 21.83 | 0.21 | 0.42 |

No exact-match accuracy is reported for the generator alone. Fig. 4 (sensitivity to K) is figure-only: the metrics plateau for K > 40.

## Limitations and caveats

- These are implausibly large jumps (+46 points R@1 over JESTR) for a 13.6M-parameter model trained on MassSpecGym alone, and nothing is released to check them. The "w/o generative retrieval" variant is already at 46.0% formula-based R@1, about 4x the strongest baseline in the same table. A plain contrastive ChemFormer-plus-peak-transformer reaching that would by itself be a major result, and the paper does not discuss it. This is a red flag for leakage or evaluation differences: the candidate list may contain the truth with a distinguishable SMILES form, or train/test molecules may overlap through the candidate pool. Treat the numbers as unverified.
- Leakage mechanism to suspect: the decoder conditions on the 40 candidates, which contain the true molecule whenever pre-retrieval recall@40 hits. A decoder that learns to "pick and copy" a candidate turns reranking into a learned selection over the candidates. This is legitimate at test time but is not de novo generation. The paper does not report how often the generated SMILES exactly equals a candidate.
- Generation without candidates ("w/o pre-retrieval") still gives 41.5% R@1 on mass-based lists. That means a single beam-5 output's embedding nearest-neighbour finds the truth 41% of the time in MassSpecGym's MCES-split test, while the same generator's MCES to the truth is 21.83 on average (Table 3). These two numbers are hard to reconcile unless the embedding similarity is much more discriminative than structural similarity suggests.
- Only one generated molecule is used. There is no formula constraint and no adduct or CE conditioning. The spectrum is truncated to 61 peaks.
- MassRET-20k uses NIST20 and is not public. There are no error bars, and baseline provenance is unclear (see Results note).

## Relevance to CASMI

- Idea worth testing, cheaply: rerank our existing top-K retrieval list by similarity to a molecule generated conditioned on the spectrum plus the top-K candidates themselves. This is a learned "consensus/selection" over candidates, close to our setting where the top-20 already often share the truth's scaffold (median nearest Tanimoto 0.64). It is a reranking signal, not a source of new candidates. GLMR proposes no new structures to the final list.
- The cross-attention "spectrum attends to candidates" fusion is the transferable component. It is a set-conditioned reranker. We could implement it more directly as a discriminative listwise reranker over (spectrum, candidate set) without generation. The paper's ablation (generation without candidates is worse) suggests the candidate context is doing much of the work.
- Prediction for us: unknown. The headline gains are not credible enough to plan on, and we already have formula, forward/inverse spectrum scoring and a reranker. If tried, expect at most a modest MRR change. Validate only on our own non-forbidden held-out data.
- Compute: 13.6M params, about 1.1 s per query (hardware unstated). This is trivially T4-feasible.
- Availability: no code, no checkpoints, no license stated. Reimplementation would need ChemFormer weights (ZINC; Apache-2.0 per ChemFormer's own repo, not checked here) and MassSpecGym training. No forbidden data is needed for training.
