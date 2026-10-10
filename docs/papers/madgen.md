# MADGEN: Mass-Spec attends to De Novo Molecular generation

| | |
|---|---|
| Authors, venue, year | Yinkai Wang, Xiaohui Chen, Liping Liu, Soha Hassoun (Tufts University); ICLR 2025 (arXiv comment; OpenReview id 78tc3EiUrN); arXiv v1 3 Jan 2025, latest v4 29 Apr 2025 |
| Links | arXiv 2501.01950 (https://arxiv.org/abs/2501.01950); code https://github.com/HassounLab/MADGEN (MIT license); processed MSG/CANOPUS data Zenodo 15036069; MSG and CANOPUS checkpoints and scaffold-retrieval rankings Zenodo 17115068 (per README, checked 2026-10-09) |
| Full text | [full/madgen.md](full/madgen.md) |
| Task | de novo generation (scaffold-conditioned) |
| Input → output | MS/MS spectrum (m/z, intensity peaks) + molecular formula + a Murcko scaffold (retrieved from formula-matched candidates, or oracle) → molecules completed around the scaffold, top-k |

## Claim in one paragraph

MADGEN splits de novo generation into two stages. Stage 1 retrieves a Bemis-Murcko scaffold for the spectrum by contrastive (CLIP/JESTR-style) ranking of the scaffolds of formula-matched candidate molecules. Stage 2 completes the molecule: with the scaffold's atoms and bonds fixed and the remaining "free" atoms given by the formula, a Markov-bridge discrete graph generator (adapted from RetroBridge) adds edges, conditioned on the spectrum through peak-token cross-attention and classifier-free guidance. Performance hinges on Stage 1. With the **predicted** scaffold (scaffold prediction accuracy 13.2-40.3%), top-1 exact match is 1.31% on MassSpecGym, 2.10% on CANOPUS and 4.6% on NIST23. With an **oracle** (ground-truth) scaffold it is 10.5%, 18.7% and 49.0% respectively (Table 2). The oracle numbers are not de novo results: they assume the true scaffold is known.

## Method

- Stage 1, scaffold retrieval (Sec. 3.1, App. A.1.1):
  - Input X = (spectrum, chemical formula). Candidate scaffolds are the Murcko scaffolds of formula-matched candidate molecules with the target molecule removed, so the true scaffold may be absent.
  - Candidate sources (Sec. 4.2): for NIST23 and CANOPUS, all PubChem molecules with the formula; for MassSpecGym, the benchmark's 256 formula-based candidates per test molecule, minus the target.
  - Encoders: an MLP on binned spectra ("MLP_BIN") and a GNN with max pooling over the scaffold graph, trained with an InfoNCE-style contrastive loss. The score is exp(cos(z_spec, z_scaf)/tau).
  - Aggregation: retrieve the top-k scaffolds, count frequency in this top-k, and pick the most frequent scaffold per formula. k is not given in the text.
  - Inconsistency: App. A.1.1 also describes an "interaction MLP" on concatenated embeddings that predicts the score, while Sec. 3.1 scores by cosine similarity.
- Oracle retrieval: a lookup table giving the RDKit Murcko scaffold of the true molecule.
- Stage 2, generation (Sec. 3.2):
  - The atom set V comes from the formula. The scaffold's edges E^S are fixed, and the model generates the remaining edges (E minus E^S).
  - Markov bridge from E_0 = empty (no bonds from free atoms) to E_T = E, with absorbing transition matrices Q_t(e_T) = alpha_t I + (1 - alpha_t) e_T 1^T. The network predicts the endpoint e_T, trained by an ELBO (sum of KLs, App. A.3).
  - Network: a 5-layer graph transformer / FC-GNN over a fully connected graph with non-edges as a type. Node, edge and spectral features are 64-dimensional; there are 8 heads (App. A.2).
  - Spectrum encoding: each peak becomes concat(MLP(m/z), MLP(intensity)), followed by self-attention over peaks, and is injected into each layer by cross-attention (node, edge or both).
  - Classifier-free guidance: logit_g = (1 + lambda_t) logit_c - lambda_t logit_u. The spectrum is dropped with p = 0.1 during training. Node-only CFG is best (Table 3).
  - No peak-formula annotations are used. The authors suggest adding them as future work (Sec. 5).
- Hyperparameters are inconsistent in the text. Sec. 4.2 says 50 diffusion steps and AdamW lr 1e-5. App. A.2 says lr 2e-4, weight decay 1e-12, batch 64, 2000 epochs and a 100-step Markov bridge.
- Sampling: the paper says only that the top-k generated molecules "are ranked by the probabilistic nature of the model" (Sec. 4.2). The number of samples per spectrum and the ranking rule are not stated. The README examples use `--n_samples 50` or `100` and `--n_steps 100`.

## Data

- Three datasets, models trained per dataset (Table 1):
  - **NIST23**: 689,358 spectra, 40,934 molecules, 13,560 scaffolds. **Forbidden for us**, but it is a separate experiment; the MSG and CANOPUS models do not use it, per the per-dataset configs and checkpoints in the README.
  - CANOPUS (NPLIB1): 6,618 spectra, 6,618 molecules, 3,137 scaffolds.
  - MassSpecGym: 231,104 spectra, 31,602 molecules, 15,649 scaffolds.
- Average free atoms per molecule: 6.6 (NIST23), 8.5 (CANOPUS), 10.9 (MSG).
- Splits: NIST23 and CANOPUS are re-split by scaffold (scaffolds unique to each split), so MADGEN's CANOPUS split is not the standard NPLIB1 split used by DiffMS/MIST. MassSpecGym uses the benchmark MCES split.
- No decoder pretraining on external molecule corpora, and no HMDB/NPAtlas/NPASS use is reported. Candidate scaffolds come from PubChem (NIST23, CANOPUS) or MassSpecGym candidate lists.
- Preprocessing: intensity normalization and removal of low-intensity peaks (threshold not given).

## Results

Table 2 (Sec. 4.3). Every row assumes the **formula is known**: generation fills a formula-fixed atom set, and scaffold candidates are formula-matched. SPA = scaffold prediction accuracy.

| Dataset | Retriever | SPA | Top-1 Acc | Top-1 Tanimoto | Top-1 MCES | Top-10 Acc | Top-10 Tanimoto | Top-10 MCES |
|---|---|---|---|---|---|---|---|---|
| NIST23 | Spec2Mol | - | 0.0% | 0.10 | 20.88 | 0.0% | 0.12 | 13.66 |
| NIST23 | MSNovelist | - | 0.0% | - | - | 0.0% | - | - |
| NIST23 | MADGEN Pred. | 40.3% | 4.6% | 0.11 | 72.38 | 7.3% | 0.18 | 69.34 |
| NIST23 | MADGEN Oracle | 100% | 49.0% | 0.63 | 18.48 | 65.5% | 0.80 | 3.88 |
| CANOPUS | Spec2Mol | - | 0.0% | 0.09 | 38.97 | 0.0% | 0.14 | 23.97 |
| CANOPUS | MSNovelist | - | 0.0% | - | - | 0.0% | - | - |
| CANOPUS | MADGEN Pred. | 17.7% | 2.10% | 0.22 | 20.56 | 2.39% | 0.27 | 12.69 |
| CANOPUS | MADGEN Oracle | 100% | 18.7% | 0.51 | 9.72 | 22.2% | 0.59 | 4.44 |
| MassSpecGym | Rand. Gen. | - | 0.0% | 0.08 | 21.11 | 0.0% | 0.11 | 18.25 |
| MassSpecGym | SMILES Transformer | - | 0.0% | 0.03 | 79.39 | 0.0% | 0.10 | 52.13 |
| MassSpecGym | SELFIES Transformer | - | 0.0% | 0.08 | 38.88 | 0.0% | 0.13 | 26.87 |
| MassSpecGym | Spec2Mol | - | 0.0% | 0.09 | 45.89 | 0.0% | 0.13 | 32.60 |
| MassSpecGym | MSNovelist | - | 0.0% | - | - | 0.0% | - | - |
| MassSpecGym | MADGEN Pred. | 13.2% | 1.31% | 0.20 | 27.47 | 1.54% | 0.26 | 16.84 |
| MassSpecGym | MADGEN Oracle | 100% | 10.5% | 0.43 | 16.27 | 12.4% | 0.53 | 7.08 |

- Baseline provenance: the MassSpecGym Rand./SMILES/SELFIES rows equal the rows DiffMS marks as "reproduced from MassSpecGym", except Random top-10 MCES, which is 18.25 here vs 18.26 in DiffMS. So they are presumably copied from the MassSpecGym paper. MADGEN does not say where its Spec2Mol and MSNovelist numbers come from.
- Tanimoto: Morgan r=2, 2048 bits per Sec. 4.2. DiffMS claims MADGEN used RDKit fingerprints.
- Oddity: NIST23 MADGEN Pred. top-1 MCES 72.38 is far worse than its baselines despite higher accuracy. The paper does not explain this.

Table 3 (conditioning ablation; the dataset is not stated, but the best row equals NIST23 Oracle top-1 accuracy and MCES, so presumably NIST23 with the oracle scaffold, top-1):

| Encoding | Conditioning | Accuracy | Similarity | MCES |
|---|---|---|---|---|
| Binning + MLP | Concatenation | 4.30% | 0.068 | 87.89 |
| Tokenization | Cross-Attn | 13.0% | 0.304 | 55.25 |
| Tokenization + Self-Attn | Cross-Attn | 42.5% | 0.642 | 23.90 |
| Tokenization + Self-Attn | Cross-Attn + CFG (edge) | 42.0% | 0.632 | 25.01 |
| Tokenization + Self-Attn | Cross-Attn + CFG (node) | 49.0% | 0.694 | 18.48 |
| Tokenization + Self-Attn | Cross-Attn + CFG (both) | 45.9% | 0.667 | 21.89 |

The 0.694 similarity in the best row does not match the 0.63 reported for the same setting in Table 2.

Free atoms (Sec. 4.5, Fig. 3; values only in the figure): accuracy falls as the number of free atoms to attach grows.

Later comparisons: DiffMS (Table 1) and MassSpecGym in the Wild (Table 9) list only the predicted-scaffold MassSpecGym row (1.31% / 27.47 / 0.20; 1.54% / 16.84 / 0.26). DiffMS excludes MADGEN-Oracle as not de novo. DiffMS also lists MADGEN on NPLIB1 as 2.10% / 20.56 / 0.22 and 2.39% / 12.64 / 0.27. Those are MADGEN's CANOPUS numbers on MADGEN's own scaffold split (top-10 MCES given as 12.64 there vs 12.69 here), not the standard NPLIB1 split.

## Limitations and caveats

- Conceded: scaffold prediction is the bottleneck (SPA 13.2-40.3%). Accuracy drops with more free atoms. An end-to-end model might reduce error compounding (Sec. 5).
- The oracle results are an upper bound for Stage 2 that uses ground-truth information. Do not compare them with de novo methods. In the conclusion the authors themselves mix up figures ("For the MassSpecGym benchmark, we achieved an accuracy of 2.10% and 1.31%"; 2.10% is CANOPUS).
- Sample count and ranking procedure are unspecified, and hyperparameters are inconsistent between Sec. 4.2 and App. A.2. Table 2 and Table 3 disagree on similarity. The Stage 1 scorer description is inconsistent (cosine vs interaction MLP).
- CANOPUS uses a custom scaffold split, so its numbers are not comparable to NPLIB1 results from DiffMS/MIST, despite DiffMS's table placing them side by side.
- The MassSpecGym scaffold candidates come from the benchmark's formula candidate list, which is a retrieval-style dependency. Ranking-bias artefacts in those candidate lists (MassSpecGym in the Wild, Sec. 5) could in principle help scaffold retrieval. This has not been tested.
- Because the scaffold is fixed, the model can never recover the truth if the chosen scaffold is wrong: there is no repair of the scaffold.

## Relevance to CASMI

- Closest published analogue to our analog-generation idea. Our retrieval already gives a scaffold "retriever" far better than MADGEN's Stage 1: the nearest of our top-20 candidates has median Tanimoto 0.64 to the truth, while MADGEN's SPA is 13.2% on MSG. So our expected performance lies between the Pred. and Oracle rows, depending on how often one of our top candidates has exactly the truth's Murcko scaffold. We should measure that rate on our validation queries before investing.
- Upper bound if the scaffold is right, formula known: about 10.5% top-1 / 12.4% top-10 on MSG and 18.7% / 22.2% on CANOPUS (NP-like, but a scaffold split). This is exact connectivity match from the generator alone. Feeding several retrieved scaffolds (e.g. distinct Murcko scaffolds of our top-5 to top-20 candidates) and letting our forward/inverse scorer rerank the union is the natural adaptation. MADGEN conditions on a single scaffold.
- Adoptable: MIT code, and released MSG and CANOPUS checkpoints trained only on those datasets (no forbidden data reported). This needs verification before use, because CASMI-like queries may overlap MSG/CANOPUS training molecules, which is fine for us but matters for validation leakage. Generation is a small model (5 layers, 64-dimensional), so it is plausibly cheap on a T4, but no runtime is reported.
- Weaknesses for us:
  - Murcko scaffolds of NPs are large and often differ from the truth by ring substitutions, not just side chains.
  - MADGEN cannot edit the scaffold itself.
  - It does not use peak-formula annotations, which other work (MIST, DiffMS) finds important.
  - Treat it as a candidate proposer whose outputs our reranker scores, not as a ranker.
