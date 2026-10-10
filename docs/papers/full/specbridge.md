<!-- Source: arXiv 2601.17204 (https://arxiv.org/abs/2601.17204). v1 2026-01-23, v2 2026-01-27 (read here: https://arxiv.org/html/2601.17204v2), v3 2026-03-03 = WITHDRAWN, arXiv comment: "We have found a problem in the preprocessing/evaluation pipeline". License: arXiv non-exclusive distribution licence (not open), so this file is a factual extract with short quotes, not a full-text conversion; references dropped. Fetched 2026-10-09. Local raw HTML: ~/.cache/casmi-papers/raw/specbridge/page.html. -->

# SpecBridge: Bridging Mass Spectrometry and Molecular Representations via Cross-Modal Alignment

Authors: Yinkai Wang, Yan Zhou Chen, Xiaohui Chen, Li-Ping Liu, Soha Hassoun (Tufts University). Venue: arXiv preprint only, now withdrawn.

WARNING: the authors withdrew the paper on 2026-03-03, citing a problem in the preprocessing/evaluation pipeline. MassSpecGym in the Wild (arXiv 2606.19624, Table 3, see docs/papers/full/massspecgym-wild.md) re-evaluated a "DreaMS+ChemBERTa alignment" model of this design: 82.41% hit@1 with the original pipeline and 6.70% after the SMILES canonicalization shortcut was removed. Treat every MassSpecGym number below as invalid.

## Paper outline (v2)

1 Introduction; 2 Related work; 3 Method (3.1 problem setup; 3.2 encoders: DreaMS spectrum encoder, frozen ChemBERTa-2 molecule encoder, residual projection mapper; 3.3 training objectives: cosine alignment, geometric regularization; 3.4 efficient retrieval with precomputed molecule embeddings); 4 Experiments (4.1 setup and datasets, Table 1; 4.2 main results, Table 2; 4.3 ablation, Table 3; 4.4 candidate pool size, Fig. 2; 4.5 training dynamics, Fig. 3; 4.6 cosine separation, Fig. 4); 5 Discussion; 6 Conclusion; Appendix (hyperparameters Table 4, parameter counts Table 5, mapper capacity Table 6, encoder unfreezing Table 7, mapper initialization Table 8, candidate hardness Table 9).

## Method (extract)

- Spectrum encoder: DreaMS self-supervised checkpoint (d = 1024), only the last two transformer blocks fine-tuned, plus a projection head to d_proj = 2048.
- Molecule encoder: ChemBERTa-2 (checkpoint "Derify/ChemBERTa_augmented_pubchem_13m", Table 4), [CLS] hidden state, d = 768, "completely frozen".
- Mapper: linear projection W (2048 to 768, orthogonal init) then n = 8 residual blocks z_k = z_{k-1} + MLP_k(LayerNorm(z_{k-1})), each MLP 768-2048-768.
- Loss (plain text): L_align = mean over batch of ||z_hat - y_hat||^2 = mean(2 - 2 cos(z, y)) on L2-normalized embeddings, with no negatives; plus lambda_ortho * ||W W^T - I||_F^2 (lambda_ortho = 1e-3, alignment weight 5.0, contrastive weights 0 in standard runs; Table 4).
- Training (Table 4): lr 1e-4, batch 128, 2 epochs, checkpoint every 200 steps, model selection on validation Recall@5.
- Retrieval: cosine against precomputed frozen ChemBERTa embeddings of the candidate pool.
- Parameters (Table 5): 172,584,389 total, 58,247,936 trainable.

## Results tables (numbers transcribed from v2 HTML)

Table 1. Datasets

| Dataset | #Spectra | #Molecules | #Formulas | Split rule | Cand. source | Cand. size (test mean) |
|---|---|---|---|---|---|---|
| MassSpecGym | 227,495 | 31,448 | 17,547 | Benchmark | Provided | 162.5 |
| Spectraverse | 464,346 | 42,308 | 22,735 | Formula-disjoint | PubChem | 1494.0 |
| MSnLib | 560,084 | 48,597 | 21,107 | Formula-disjoint | PubChem | 3041.1 |

Spectraverse and MSnLib candidates were retrieved from PubChem by exact neutral formula (Table 1 caption). MassSpecGym mean pool size 162.5 indicates the formula (bonus) candidate set.

Table 2. Main retrieval results (Recall@K, MRR in %, MCES@1 lower is better). "Missing entries (-) indicate methods where official training implementations were unavailable."

| Benchmark | Method | R@1 | R@5 | R@20 | MRR | MCES@1 |
|---|---|---|---|---|---|---|
| MassSpecGym | Random | 2.470 | 10.584 | 21.251 | 5.411 | 13.51 |
| MassSpecGym | DeepSets | 4.699 | 12.355 | 29.289 | 9.901 | 13.12 |
| MassSpecGym | Fingerprint FFN | 4.978 | 15.505 | 33.168 | 11.193 | 13.09 |
| MassSpecGym | DeepSets + Fourier | 10.104 | 22.015 | 40.681 | 16.967 | 13.01 |
| MassSpecGym | MIST | 10.942 | 23.815 | 44.634 | 18.257 | 12.75 |
| MassSpecGym | JESTR | 11.772 | 33.258 | 61.006 | 22.825 | 11.73 |
| MassSpecGym | MVP | 13.961 | 36.882 | 68.119 | 26.261 | 10.365 |
| MassSpecGym | GLMR | 68.478 | 78.087 | 84.216 | 72.472 | 5.05 |
| MassSpecGym | SpecBridge | 84.695 | 92.310 | 96.850 | 88.149 | 2.37 |
| Spectraverse | Random | 1.319 | 6.231 | 18.982 | 4.913 | 11.94 |
| Spectraverse | DeepSets | 1.620 | 9.084 | 24.632 | 6.362 | 12.33 |
| Spectraverse | Fingerprint FFN | 4.889 | 15.674 | 34.327 | 11.138 | 10.82 |
| Spectraverse | DeepSets + Fourier | 6.800 | 21.805 | 40.805 | 14.573 | 9.520 |
| Spectraverse | MIST | 7.827 | 31.508 | 53.755 | 19.610 | 7.306 |
| Spectraverse | JESTR | 5.688 | 17.782 | 39.022 | 10.173 | 12.725 |
| Spectraverse | MVP | 1.194 | 7.175 | 23.202 | 5.280 | 13.686 |
| Spectraverse | GLMR | - | - | - | - | - |
| Spectraverse | SpecBridge | 36.580 | 46.357 | 58.922 | 41.766 | 6.76 |
| MSnLib | Random | 0.649 | 3.115 | 8.622 | 3.115 | 14.11 |
| MSnLib | DeepSets | 0.817 | 5.092 | 13.523 | 3.562 | 13.57 |
| MSnLib | Fingerprint FFN | 1.955 | 7.965 | 18.049 | 5.525 | 12.91 |
| MSnLib | DeepSets + Fourier | 4.031 | 13.479 | 27.627 | 9.28 | 11.61 |
| MSnLib | MIST | 16.270 | 35.614 | 53.164 | 25.563 | 8.71 |
| MSnLib | JESTR | 2.810 | 9.409 | 21.342 | 6.864 | 13.35 |
| MSnLib | MVP | 2.477 | 7.154 | 17.003 | 4.581 | 12.98 |
| MSnLib | GLMR | - | - | - | - | - |
| MSnLib | SpecBridge | 53.368 | 59.874 | 67.087 | 56.875 | 6.14 |

Table 3. Ablation on Spectraverse

| Objective | Pretraining | Spec. encoder | R@1 | R@5 | R@20 | MRR | MCES@1 |
|---|---|---|---|---|---|---|---|
| Align | Pretrained | Fine-tune (Last-2) | 36.58 | 46.36 | 58.92 | 41.77 | 6.76 |
| Align | Pretrained | Frozen | 31.33 | 41.18 | 54.06 | 36.59 | 7.64 |
| Align | Random Init | Joint Train | 24.34 | 31.99 | 41.89 | 28.73 | 10.15 |
| Contrastive | Pretrained | Fine-tune (Last-2) | 30.35 | 41.30 | 56.49 | 36.40 | 7.29 |
| Contrastive | Pretrained | Frozen | 27.19 | 36.43 | 50.32 | 32.42 | 7.99 |
| Contrastive | Random Init | Joint Train | 30.80 | 34.46 | 45.63 | 33.62 | 8.58 |

Table 6. Mapper capacity on Spectraverse (depth n, width h): R@1 ranges from 26.209 (n=0, h=512) to 36.580 (n=8, h=2048); n=2/h=2048 31.155; n=4/h=2048 31.171; n=8/h=1024 30.629. Full grid in the local raw HTML.

Table 7. Spectrum encoder unfreezing on Spectraverse (R@1 / R@5 / R@20 / MRR / MCES@1): Frozen 31.327 / 41.179 / 54.061 / 36.587 / 7.64; Last-1 36.186 / 46.084 / 58.931 / 41.494 / 6.81; Last-2 36.580 / 46.357 / 58.922 / 41.766 / 6.76; Last-4 33.612 / 42.588 / 55.099 / 38.548 / 7.23.

Table 8. Mapper initialization on Spectraverse: Random (Xavier) 34.24 / 44.31 / 56.68 / 39.55 / 7.11; Orthogonal 36.58 / 46.36 / 58.92 / 41.77 / 6.76.

Table 9. Candidate hardness (max Tanimoto of candidates to target): mean max similarity 0.55 (MassSpecGym) vs 0.69 (Spectraverse); median 0.56 vs 0.71; hard candidates (> 0.8) per query 1.4 vs 11.9.

Sec. 4.3 text: with the same DreaMS backbone and schedule, alignment beats symmetric contrastive "36.6% vs 30.4% Recall@1" (Table 3 rows 1 vs 4). Sec. 4.4 / Fig. 2: performance decreases monotonically as the Spectraverse pool cap grows from 128 to all candidates (values only in figure).
