# FLARE: Fine-grained Learning for Alignment of spectra-molecule REpresentation Enhances Metabolite Annotation

| | |
|---|---|
| Authors, venue, year | Yan Zhou Chen, Blake Rushing, Soha Hassoun (Tufts, Hassoun lab; UNC Chapel Hill). bioRxiv preprint, v1 posted 2026-01-28, not peer reviewed. CC-BY 4.0 |
| Links | [DOI 10.64898/2026.01.27.702086](https://doi.org/10.64898/2026.01.27.702086) / [code, checkpoints, demo (HF Space)](https://huggingface.co/spaces/HassounLab/FLARE) |
| Full text | [full/flare.md](full/flare.md) (hand-checked extract + full PDF text conversion, CC-BY 4.0) |
| Task | inverse retrieval (contrastive joint embedding, late interaction) |
| Input → output | MS/MS spectrum with peaks annotated by subformulae (requires precursor formula + adduct) + candidate set → candidates ranked by bidirectional peak-atom MaxSim |

## Claim in one paragraph

FLARE keeps the JESTR/MVP contrastive recipe of a spectrum encoder, a molecule GCN and InfoNCE, but changes how the score is computed. Instead of a cosine between two pooled vectors, it keeps one embedding per peak and one per atom and scores with FILIP-style late interaction. For each peak it takes the best-matching atom, for each atom the best-matching peak, averages both directions, and trains that score contrastively. On MassSpecGym it reports rank@1 of 43.15% with mass candidates and 22.66% with formula candidates (Table 1). These are the best contrastive numbers found, about 1.6x (mass) and 2x (formula) MVP's single-spectrum figures. MassSpecGym in the Wild independently lists FLARE as the best non-generative, non-forward method on the formula track, with the same 22.66 / 50.00 / 75.15 (its Table 3). FLARE is also one of the five models in the best rank-product ensemble of the Spectraverse benchmark (spurious-evals). Its mass-track number uses the ground-truth formula to annotate peaks, which leaks the formula (see caveats).

## Method

- Spectrum tokens (Sec. 4.2):
  - Each peak gets a subformula from MIST's enumeration given the precursor formula, within ±20 ppm. Only the 60 most intense peaks are kept.
  - Token = 14-element count vector (C, H, O, N, P, S, Cl, F, Br, I, B, As, Si, Se), each count divided by its training-set maximum, plus normalized intensity.
  - The precursor formula is appended as an extra token with intensity 1.1.
  - Tokens pass through a shallow MLP, then a transformer encoder (selected: 4 heads, 2 layers; Table S2).
  - m/z itself is not an input; peaks are represented only through their assigned subformula.
- Molecule tokens: a GCN over atoms (atom type, mass, valence, ring, charge, radicals, chirality, degree, H count, aromaticity), giving node embeddings. Final peak/node embedding dimension is 512 (Table S2).
- Score (Eq. 1-2), on unit vectors:
  - h(s,m) = mean over peaks of the max over atoms of cos
  - h(m,s) = mean over atoms of the max over peaks of cos
  - final score = (h(s,m) + h(m,s)) / 2
- Loss (Eq. 3-4): symmetric InfoNCE over in-batch pairs with temperature 0.0227. There is no candidate-set or same-formula hard-negative term.
- Training hyperparameters (Table S2, Optuna, selected on validation loss): lr 2.8813e-5, batch 64, dropout 0.157, weight decay 1.84e-5. Epoch count is not stated in the text.
- Inference: score every candidate with the late-interaction function. For million-scale search (Sec. 4.7), they first take the top-20 by Faiss cosine on mean-pooled embeddings, then rerank them with the fine-grained score.

## Data

- Training and evaluation: MassSpecGym only, using its MCES split (train 194,119 spectra / 25,046 molecules; val 19,429 / 3,386; test 17,556 / 3,170; Table S1).
- No NIST, NPAtlas, NPASS or HMDB is used for training or the benchmark.
- The breast-cancer case study (Sec. 2.6) retrieved candidates from HMDB, COCONUT, a curated biological database, and structures from MassSpecGym, NIST23 and GNPS MULTIPLEX. This affects only the case study, not the weights.
- Public checkpoints are trained on MassSpecGym, which is assembled from public libraries. No forbidden source is apparent, but the code licence was not checked.

## Results

Table 1 (Sec. 2.2), MassSpecGym test set; candidates as provided by MassSpecGym (≤256; "by mass" = 10 ppm, "by formula" = same formula). Single model, no confidence intervals or seeds reported. Baselines in the same table were evidently copied from the MVP paper (identical numbers).

| Candidates | Model | rank@1 | rank@5 | rank@20 | MCES@1 (lower better) |
|---|---|---|---|---|---|
| Mass | MIST | 14.64 | 34.87 | 59.15 | 15.37 |
| Mass | ESP | 10.71 | 24.84 | 42.66 | 35.36 |
| Mass | JESTR | 15.13 | 36.75 | 60.32 | 20.71 |
| Mass | MVP | 26.37 | 58.90 | 86.88 | 12.27 |
| Mass | FLARE | 43.15 | 75.59 | 92.89 | 7.84 |
| Formula | MIST | 9.57 | 22.11 | 41.12 | 12.75 |
| Formula | ESP | 11.05 | 27.42 | 52.20 | 16.44 |
| Formula | JESTR | 11.85 | 32.95 | 61.46 | 11.68 |
| Formula | MVP | 11.10 | 31.14 | 61.99 | 11.61 |
| Formula | FLARE | 22.66 | 50.00 | 75.15 | 9.00 |

Conditioning:
- Both tracks assume the precursor formula and adduct are known. Peaks are annotated with the ground-truth formula; Sec. 4.2 says FLARE "takes a spectrum and a molecule as input, assuming that the parent chemical formula and adduct are known".
- On the mass track this means candidates with a different formula can be rejected from the formula token alone.
- The MVP row is MVP's single-spectrum view (mol-s), not its consensus view.

Other numbers:
- Sec. 2.3 / Fig. 2b: correlation of embedding cosine with Morgan r2 Tanimoto, over >50k pairs and 5 runs.
  - Molecule embeddings: Pearson 0.848, Spearman 0.861.
  - Spectrum embeddings: Pearson 0.664, Spearman 0.657.
  - FLARE beats MS2DeepScore and DreaMS here; their values are only in the figure.
- Sec. 2.4 / Fig. 3, FLARE vs JESTR on formula candidates:
  - per-spectrum Spearman of candidate ranks: mean 0.34, median 0.38
  - top-10 Jaccard: mean 0.27, median 0.18
  - FLARE's advantage grows as test molecules get less similar to training (Fig. 3h, figure only)
  - The authors suggest a hybrid of local and global scores.
- Sec. 2.6, real data: 116 spectra matched in-house standards; the truth was in the candidate set for 74. Rank@1 was 29/74 = 39.19%, or 29/66 = 43.9% where the SIRIUS formula was correct.
- Independent re-evaluations:
  - MassSpecGym in the Wild, Table 3 (formula track): FLARE 22.66 / 50.00 / 75.15, MCES@1 9.00. Of the methods free of the known canonicalization and batching artifacts, it beats every non-forward, non-generative one; it trails ICEBERG forward retrieval (36.18) and MIST trained with ICEBERG augmentation (53.76).
  - Gupta et al. 2026 (spurious-evals) retrained FLARE on Spectraverse with S4-generated decoys. Its per-model value is figure-only (Fig. 4a). FLARE is one of the five models in the best rank-product ensemble (top-1 24.0%, top-10 50.8%, formula candidates), and is not one of the two models (FraGNNet, ICEBERG) that significantly beat the modified-cosine nearest-neighbor baseline.

## Limitations and caveats

- Formula leakage on the mass track. Peaks are annotated using the true formula, and the formula token is a model input. This is the same issue the loss-tradeoff paper flags for MIST (MassSpecGym GitHub issue #52), and MassSpecGym in the Wild flags it for the mass track generally. The 43.15% mass-track figure is therefore effectively a formula-known number on a mixed-formula candidate set. The formula-track 22.66% is the clean comparison.
- Results are a single preprint table with no seeds or confidence intervals. There is no ablation of late interaction versus pooled cosine under otherwise identical settings: there is no FLARE-with-global-pooling row, so how much of the gain comes from MaxSim rather than tuning is not isolated. The comparison is against JESTR and MVP, which use different featurizers and hyperparameters.
- The Optuna search selected on validation loss, so per-architecture tuning effort is unequal across baselines.
- Subformula assignment is naive (closest mass, adduct assumed on every fragment). The authors show failures come from wrong subformulae (Sec. 2.5).
- Peaks that cannot be annotated, and m/z information beyond the formula, are discarded.
- Only in-batch negatives are used, with no explicit same-formula decoys during training. Yet the formula-track gain is large, which suggests per-atom interaction does discriminate isomers.
- On the generated-decoy Spectraverse benchmark (spurious-evals) it does not significantly beat a modified-cosine nearest-neighbor baseline. Part of its MassSpecGym margin may therefore come from candidate-set artifacts that affect all MassSpecGym methods. Note the S4 decoy setting differs from MassSpecGym.
- Not peer reviewed (as of the 2026-01-28 version).

## Relevance to CASMI

- Our v3_frag already has a cross head close to FLARE's idea, but stronger in some ways. Its 64 strongest peak states, plus formula and fragment annotations, attend over the candidate's graph-transformer atom states. It is trained with CE against 15 same-formula decoys alongside a contrastive retrieval CE.
  - FLARE is effectively a cheaper, parameter-free version of that interaction: max over atoms and peaks of cosine, with no attention layers.
  - FLARE's 22.66% formula-track hit@1 from a 2-layer peak transformer and a GCN trained only on MassSpecGym is a useful reference point. We have no MassSpecGym-protocol number for v3_frag to compare against directly, so the gap is unknown. Evaluating v3_frag on the MassSpecGym formula track (with canonicalization fixed, as in MassSpecGym in the Wild) would place us on this leaderboard.
- Ideas worth adopting:
  - Add the FLARE MaxSim score as an extra feature in our reranker. It costs one (peaks x atoms) cosine matrix per candidate, which is cheap on a T4 for ≤256 candidates. Our cross head's per-peak attention could produce such a score directly with little cost: mean over peaks of max attention or cosine.
  - Represent the precursor formula as a token with a special intensity (1.1). We already condition on the formula, but this is a cheap trick to check against our encoding.
  - Run a hybrid of global and late-interaction scores. FLARE and JESTR rankings correlate weakly (Spearman 0.34, top-10 Jaccard 0.27), and the spurious-evals rank-product ensemble gains about 4 points top-1 over the best single model. Our retrieval tower (global) plus cross head (local) is already such a hybrid; the evidence supports keeping both and combining them in the reranker rather than replacing one with the other.
- Do not expect large gains from pure contrastive improvements alone. The formula track is our setting because the formula is effectively known. There the best clean contrastive model is about 23% hit@1 on MassSpecGym, while forward-simulation and generative routes (ICEBERG 36%, MIST trained with ICEBERG augmentation 54%, MassSpecGym in the Wild Tables 1 and 3) are well ahead.
- Our queries are natural products, and MassSpecGym is closer to drug and metabolite chemistry. FLARE reports its advantage grows on molecules dissimilar to training (Fig. 3h), which is mildly favourable for NP shift, but this is not quantified in text.
- The HF Space code and checkpoint are trained on MassSpecGym only, so they appear usable for us if the licence permits. Not checked. They would need the MIST subformula annotator at inference; we already compute formula and fragment annotations.
