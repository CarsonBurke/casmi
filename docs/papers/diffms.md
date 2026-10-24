# DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra

| | |
|---|---|
| Authors, venue, year | Montgomery Bohde, Mrunali Manjrekar, Runzhong Wang, Shuiwang Ji, Connor W. Coley (MIT; Texas A&M); ICML 2025 (arXiv comment); arXiv v1 13 Feb 2025, v2 27 May 2025 (latest as of 2026-10-09) |
| Links | arXiv 2502.09571 (https://arxiv.org/abs/2502.09571); code https://github.com/coleygroup/DiffMS (MIT license; adapted from DiGress); checkpoints (end-to-end, pretrained encoder, pretrained decoder) on Zenodo https://zenodo.org/records/15122968 |
| Full text | [full/diffms.md](full/diffms.md) |
| Task | de novo generation |
| Input → output | MS/MS spectrum with SIRIUS-style peak formula annotations + known molecular formula (heavy atoms) → 100 sampled molecular graphs, ranked by sample frequency |

## Claim in one paragraph

DiffMS is a formula-constrained encoder-decoder: a MIST formula transformer encodes the peak-formula-annotated spectrum, and a DiGress-style discrete graph diffusion decoder generates only the bond (adjacency) matrix over a fixed set of heavy atoms taken from the known formula. The decoder is pretrained on 2.8M fingerprint-molecule pairs, the encoder is pretrained to predict fingerprints, and the whole model is then finetuned end to end on spectra. With the true formula, 100 samples per spectrum and frequency ranking, it reports 8.34% top-1 / 15.44% top-10 exact match on NPLIB1 (CANOPUS) and 2.30% / 4.25% on MassSpecGym (Table 1), the best numbers at the time. Accuracy scales with decoder-pretraining size (Table 5). Exact-match on MassSpecGym is low; the case for usefulness rests on close matches (Table 4).

## Method

- Representation: molecule = (A, X, y). X = one-hot heavy-atom types, fixed from the formula. A = n x n x 5 one-hot bond tensor (none, single, double, triple, aromatic). y = conditioning vector. Hydrogens are implicit, so generated molecules can differ from the true formula in H count (Sec. 3.1). The code's atom vocabulary is C, O, P, N, S, Cl, F, H (`atom_decoder` in `src/datasets/spec2mol_dataset.py`, checked 2026-10-09). Molecules containing Br, I or other elements cannot be represented. The paper does not say how such test spectra are handled.
- Diffusion (Sec. 3.2): discrete diffusion on the edges only, with noise applied to the upper triangle. Transition matrix Qbar_t = alphabar_t I + betabar_t 1 m^T, where m is the marginal edge-type distribution in the training data. Cosine schedule. The network predicts the clean adjacency p(A0 | Mt). Loss = sum over pairs i<j of CE(a_ij, ahat_ij). Sampling starts from A_T ~ m and posterior-marginalizes. Prior ablation (Table 6): marginal beats empty and fully-connected.
- Encoder: MIST formula transformer (Goldman et al. 2023). Each peak is embedded with its SIRIUS subformula assignment, and a set transformer models pairwise neutral losses. The precursor-peak embedding becomes y. The encoder is pretrained on the same labelled dataset (NPLIB1 or MassSpecGym) to predict fingerprints with the MIST multi-objective loss, for 100 epochs with RAdam (Sec. 3.3, App. A).
- Decoder: Graph Transformer with separate MLP embeddings for A_t, X and y. Pretrained for 100 epochs (AdamW, cosine) on 2.8M (2048-bit Morgan r=2 fingerprint, molecule) pairs, with the fingerprint as y (App. A).
- Finetuning: end to end with the diffusion CE only. 50 epochs on NPLIB1 and 15 epochs on MassSpecGym (App. A). Code config `configs/dataset/msg.yaml` sets `merge: 'downproject_4096'`, `morgan_nbits: 2048`, and the encoder featurizer uses `morgan4096` fingerprints, so the MIST encoder predicts 4096-bit fingerprints while the decoder was pretrained on 2048-bit ones. The exact bridging is not described in the paper.
- Decoding and ranking (Sec. 4.1): sample 100 molecules per spectrum, drop invalid or disconnected ones, rank by frequency of the identical structure, and take the top-k. The same post-processing is applied to the re-implemented baselines, except MIST+MSNovelist, which uses beam width 100 and ranks by log-likelihood (Sec. 4.2).
- Unknown formula (Sec. 4.5): take MIST-CF top-5 formulas and split the 100 samples across them.
- Compute (App. A): 2080 Ti 12 GB GPUs. Finetuning takes 1.45 min/epoch on CANOPUS and 46 min/epoch on MassSpecGym. "It takes 4 minutes on average to generate 100 samples from DiffMS", presumably per spectrum. CoRe-Gen (arXiv 2605.12980) separately reports about 160 s per spectrum for DiffMS.

## Data

- Labelled: NPLIB1 (CANOPUS subset of GNPS; no scaffold split, many test molecules are near-identical, Tanimoto > 0.85, to train molecules, Sec. 4.3) and MassSpecGym (MCES split: no test molecule has MCES < 10 to any training molecule).
- Decoder pretraining: 2.8M molecules sampled from DSSTox, **HMDB**, COCONUT and MOSES (Sec. 3.3, App. A). NPLIB1 and MassSpecGym test and validation molecules were removed. The paper does not state the matching criterion. MassSpecGym in the Wild (Sec. 4.1, App. A.1) says these corpora typically exclude test compounds only by exact 2D InChIKey. The download script `data_processing/00_download_fp2mol_data.sh` fetches `hmdb.ca/.../structures.zip` directly.
- **Forbidden-data flag: HMDB is in the decoder pretraining set.** The released pretrained decoder and the end-to-end checkpoints (Zenodo 15122968) are therefore unusable for us as-is. Retraining must use only PubChem, COCONUT, LOTUS and competition data under the project allowlist; DSSTox and MOSES are not authorized.
- The paper names NIST only to note that NIST20/23 is not public and was not used (Sec. 4.2). Fig. 1 shows NIST spectra as an illustration.
- MassSpecGym filtering: the paper text describes no extra filtering of the MassSpecGym test set. The code uses preprocessed MassSpecGym data downloaded from Zenodo (`msg_preprocessed.tar.gz`, records/15008938) with a MIST-style split file, and the atom vocabulary above excludes Br, I and others. MassSpecGym in the Wild's own MIST+MolForge evaluation (App. A.1.2) drops the 474 test spectra with atoms outside {C, O, P, N, S, Cl, F, H} (leaving 17,082 spectra, 2,905 molecules) for the same reason. Whether DiffMS's reported MassSpecGym numbers use the full test set or a filtered one cannot be determined from the paper. Treat cross-paper comparisons as possibly on slightly different test sets.

## Results

All main numbers assume the **true formula is given** (heavy atoms fixed), 100 samples per spectrum, invalid or disconnected samples removed, and ranking by frequency. Splits are the standard NPLIB1 split and the MassSpecGym MCES split. Baselines marked * were re-implemented by the authors and trained only on these datasets (MSNovelist and Neuraldecipher decoders were pretrained on the same 2.8M set). Baselines marked ‡ were copied from MassSpecGym. MADGEN is the predicted-scaffold variant copied from the MADGEN paper. MADGEN-Oracle is excluded as not de novo.

Table 1 (de novo, true formula):

| Dataset | Model | Top-1 Acc | Top-1 MCES | Top-1 Tanimoto | Top-10 Acc | Top-10 MCES | Top-10 Tanimoto |
|---|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol* | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| NPLIB1 | MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.64 | 0.27 |
| NPLIB1 | MIST + Neuraldecipher* | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| NPLIB1 | MIST + MSNovelist* | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| NPLIB1 | DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MassSpecGym | SMILES Transformer‡ | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MassSpecGym | MIST + MSNovelist* | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| MassSpecGym | SELFIES Transformer‡ | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| MassSpecGym | Spec2Mol* | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MassSpecGym | MIST + Neuraldecipher* | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| MassSpecGym | Random Generation‡ | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MassSpecGym | MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MassSpecGym | DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |

Note: DiffMS says MADGEN's Tanimoto uses RDKit fingerprints and that it "exclude[s] their Tanimoto similarities" (Sec. 4.2), yet Table 1 still lists MADGEN Tanimoto values. MADGEN itself states Morgan r=2, 2048 bits.

Table 3 (formula source; MIST-CF top-5 formulas with the 100 samples split across them, vs true formula):

| Dataset | Formulae | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| NPLIB1 | MIST-CF | 7.03% | 11.81 | 0.36 | 14.98% | 9.39 | 0.48 |
| NPLIB1 | True | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MassSpecGym | MIST-CF | 1.86% | 17.83 | 0.27 | 4.10% | 13.71 | 0.40 |
| MassSpecGym | True | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |

Formula annotation accuracy (App. D, Table 7; no MS1/precursor isotope data available in either dataset):

| Tool | NPLIB1 top-1 | NPLIB1 top-5 | MassSpecGym top-1 | MassSpecGym top-5 |
|---|---|---|---|---|
| BUDDY | 78% | 83% | 59% | 71% |
| MIST-CF | 84% | 92% | 48% | 69% |

Table 4 (validity; meaningful match = Tanimoto >= 0.4, close match = Tanimoto >= 0.675, thresholds from MS2Mol):

| Dataset | Model | % Valid | Top-1 meaningful | Top-1 close | Top-10 meaningful | Top-10 close |
|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol | 66.5% | 0.00% | 0.00% | 0.00% | 0.00% |
| NPLIB1 | MIST + Neuraldecipher | 91.11% | 29.30% | 7.33% | 41.39% | 12.82% |
| NPLIB1 | MIST + MSNovelist | 98.60% | 32.90% | 11.78% | 44.79% | 19.02% |
| NPLIB1 | DiffMS | 100.0% | 27.40% | 12.83% | 46.45% | 22.04% |
| MassSpecGym | Spec2Mol | 68.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| MassSpecGym | MIST + Neuraldecipher | 81.78% | 0.29% | 0.01% | 0.39% | 0.09% |
| MassSpecGym | MIST + MSNovelist | 98.58% | 0.66% | 0.00% | 1.92% | 0.00% |
| MassSpecGym | DiffMS | 100.0% | 12.41% | 3.78% | 32.47% | 6.73% |

Ablations, all on NPLIB1 with the true formula:
- Encoder pretraining (Table 2). Without pretraining: top-1 4.36% / MCES 12.34 / Tan 0.31, top-10 11.46% / 9.31 / 0.44. With pretraining: 8.34% / 11.95 / 0.35, 15.44% / 9.23 / 0.47.
- Decoder pretraining size (Table 5), top-1 acc / MCES / Tan then top-10 acc / MCES / Tan:
  - 0: 2.22% / 15.37 / 0.22; 4.86% / 12.06 / 0.34
  - 0.2M: 3.61% / 13.22 / 0.28; 10.71% / 9.85 / 0.41
  - 0.8M: 5.60% / 13.02 / 0.30; 12.70% / 9.86 / 0.44
  - 1.2M: 7.22% / 11.63 / 0.33; 14.69% / 9.23 / 0.43
  - 2.8M: 8.34% / 11.95 / 0.35; 15.44% / 9.23 / 0.47
- Prior (Table 6), top-1 acc / top-10 acc: fully connected 3.36% / 7.60%; empty 6.60% / 14.94%; marginal 8.34% / 15.44%.

Re-evaluations by later papers (not DiffMS's own numbers):
- MassSpecGym in the Wild (arXiv 2606.19624), Table 9: DiffMS 2.30% / MCES 13.96 / Tan 0.28 top-1, 4.25% / 11.68 / 0.39 top-10. MCES is lower than DiffMS's 18.45 / 14.73, presumably from re-running the pinned MCES; Wild does not explain the difference. Wild Table 10 recomputes metric variants on identical DiffMS predictions. Its reference row gives InChIKey-14 accuracy 0.0246 / 0.0443 and MCES (thld=15, bound=True) 16.02 / 14.39, which are internally inconsistent with Table 9. Using 1024-bit instead of 2048-bit Morgan raises Tanimoto from 0.2857 to 0.2968.
- MassSpecGym in the Wild Table 3 greys out (as invalid) "MIST vDiffMS" retrieval (46.42% hit@1) and "DiffMS (generative retrieval)" (32.29% hit@1), because they use the released DiffMS MIST checkpoint, whose batched-inference fingerprints look leaked or contaminated and cannot be reproduced from the documented recipe (Sec. 6.1.2). Wild's de novo Table 9 does not grey the DiffMS row.
- The MIST padding-mask bug (`attn += attn_mask` with a raw boolean mask) was present in the DiffMS repo. It was fixed in commit 50b692c5 on 2026-03-10, closing GitHub issue #25. The paper's results predate the fix.
- CoRe-Gen (arXiv 2605.12980, App. B, Table 7) could not reproduce the released DiffMS MassSpecGym encoder's fingerprint quality from the released code and configs. Swapping only the encoder checkpoint from an independently trained one to the released DiffMS one raises CoRe-Gen's MassSpecGym top-1 / top-10 from 1.23% / 2.67% to 20.02% / 22.45%. The released MassSpecGym encoder checkpoint is therefore suspect, and any DiffMS-encoder-based MassSpecGym numbers should be treated with caution.

## Limitations and caveats

- Conceded: exact-match accuracy on MassSpecGym is low (2.30% top-1). NPLIB1 is easier because it has no scaffold split and near-duplicate train/test molecules. Formula annotators are weaker on MassSpecGym without MS1 (Table 7).
- The decoder pretraining set includes HMDB and excludes test molecules only by (presumably) exact match. MassSpecGym in the Wild (Sec. 4.1, Fig. 2, Table 6) shows that close test analogs (Tanimoto >= 0.7) in such decoder corpora inflate MolForge decoders' accuracy, especially on the 2.5M DSSTox/HMDB/COCONUT/MOSES-type corpus.
- The released MassSpecGym MIST encoder checkpoint (vDiffMS) is flagged by two independent groups: MassSpecGym in the Wild (Sec. 6.1.2, Table 3, unreproducible and leakage-like) and CoRe-Gen (App. B). The paper's own MassSpecGym de novo result (2.30%) was not greyed by Wild.
- Hydrogen count is not constrained. Atoms outside {C, O, P, N, S, Cl, F, H} cannot be generated.
- Ranking is by sample frequency, so there is no learned scorer. Top-1 versus top-10 gaps (8.34% vs 15.44% on NPLIB1) suggest ranking leaves accuracy on the table.
- Inference is slow: about 4 minutes per 100 samples on a 2080 Ti (App. A).
- Metric implementation matters. Wild Table 10 shows MCES ranging 15.87 to 21.21 for the same predictions depending on solver settings.

## Relevance to CASMI

- Setting match: formula-known, top-k generation fits our known-formula regime. Paper numbers are not a CASMI expectation: NPLIB1 (8.34% top-1 / 15.44% top-10 with 100 samples) is GNPS-derived, outside our allowlist, and inflated by near-duplicate train/test structures. Compare only on matched formula, spectra, identities, top-k and compute, with any data advantage stated (`../../data/tmp/diffms_compare_20261024/`). On a strict MCES split DiffMS is about 2-4%. These are exact-match rates of a stand-alone generator, before any reranking by our forward/inverse scorer.
- Not adoptable as released. The decoder and end-to-end checkpoints were trained on HMDB-containing data (forbidden), and the MassSpecGym encoder checkpoint is suspect (Wild, CoRe-Gen). Reuse would require retraining the decoder using only the project allowlist (PubChem, COCONUT, LOTUS and competition data), plus our own MIST encoder with the fixed attention mask. The code is MIT, so that is legally fine.
- Cost on T4: 100 samples take about 4 min per spectrum on a 2080 Ti (similar class to a T4). That is likely too slow for many queries under the Kaggle limit unless sample counts are cut sharply. It is also not fp16-tested. We have not measured it.
- Ideas worth taking:
  - Formula-constrained graph generation (fix heavy atoms, generate bonds), which guarantees formula-consistent candidates and 100% validity.
  - Decoder pretraining on fingerprint-to-molecule pairs that scales with corpus size (Table 5).
  - Frequency-based ranking of samples as a cheap prior to feed into our reranker, rather than as a final ranking.
- DiffMS is unconditional on seeds, so it cannot directly exploit that our retrieved candidates share the truth's scaffold. FOAM (DiffMS + PubChem seeds + GA) and MADGEN (scaffold-conditioned) are closer to our analog-generation use case. DiffMS samples would just be added to the candidate pool for our reranker.
