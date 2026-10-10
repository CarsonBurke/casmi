# MS2Mol: A transformer model for illuminating dark chemical space from mass spectra

| | |
|---|---|
| Authors, venue, year | Thomas Butler, Abraham Frandsen, Rose Lightheart, Brian Bargh (equal contribution), T. Kerby, K. West, J. Davison, J. Taylor, C. Krettler, TJ Bollerman, G. Voronov, K. Moon, T. Kind, P. Dorrestein (UCSD), A. Allen, V. Colluru, D. Healey (Enveda Biosciences); ChemRxiv preprint, not peer-reviewed. v1 20 June 2023 to v4 5-6 Sept 2023 (v4 is the latest per Crossref, used here); licence CC BY-NC 4.0 |
| Links | DOI 10.26434/chemrxiv-2023-vsmpx-v4 (article page https://chemrxiv.org/engage/chemrxiv/article-details/64f76a0279853bbd7829bf27). Code, an open-data MS2Mol model and the EnvedaDark/EnvedaLight datasets were promised "at the time of publication" (Appendix A). No official release found; the GitHub repo "commons-research/MS2Mol" is unrelated |
| Full text | [full/ms2mol.md](full/ms2mol.md) (v4 PDF via pdftotext; all 6 tables transcribed from the PDF) |
| Task | de novo generation (spectrum to formula + SMILES, seq2seq), with a learned reranker and a confidence model |
| Input → output | One MS/MS spectrum (top 256 peaks by intensity, as integer and fractional m/z token pairs, precursor m/z first) → beam search (25 beams) → predicted formula then BPE/deepSMILES structure → 25 candidates reranked by an XGBoost learning-to-rank model, plus a confidence score for the top hit |

## Claim in one paragraph

MS2Mol fine-tunes a BART-base-style encoder-decoder end to end on about 1.06M experimental spectra of about 50K structures, plus CFM-ID 4.0-simulated spectra of LOTUS natural products. The output is the molecular formula followed by a byte-pair-encoded deepSMILES string. Generation uses beam search (25 beams), and an XGBoost ranker reorders the beams. The paper's main contribution is evaluation in "dark chemical space". EnvedaDark has 1,010 spectra of 226 purified natural products absent from PubChem and COCONUT. Success is defined by Tanimoto thresholds fitted to blinded chemist judgements: >0.4 is "meaningful match" and >0.675 is "close match" (RDKit topological fingerprint). On EnvedaDark, MS2Mol's top-1 is a meaningful match for 62.1% of spectra and a close match for 21.4%, versus 42.9% / 11.0% for CSI:FingerID and 31.0% / 7.2% for modified-cosine library search. Exact 2D match is 1.6% top-1. On known molecules (CASMI 2022, EnvedaLight), CSI:FingerID wins on exact match (13.4% vs 9.4% top-1 on CASMI 2022), but the two are comparable on close match (Table 1).

## Method

- Architecture (Sec. 2.1, 4.3, Appendix E Table 4): Hugging Face BART (facebook/bart-base implementation), with the hyperparameters chosen by random search:

| Setting | Value |
|---|---|
| Encoder / decoder layers | 6 / 3 |
| d_model | 768 |
| FFN dimension | 3072 |
| Encoder / decoder heads | 12 / 6 |
| Dropout | 0.2 |
| Input peaks | max 256 |
| Structure BPE vocabulary | 256 |
| Batch size | 1024 in Table 4 (Sec. 4.3 says 512) |
| Learning rate | 2.82e-4 in Table 4 (Sec. 4.3 says constant 5e-5) |
| Epochs | 20, Adam, teacher forcing |

  Sec. 4.3 and Table 4 disagree on batch size and learning rate.
- Spectrum tokenization (Sec. 2.1): peaks are sorted by descending intensity, with the precursor m/z first. Each m/z becomes two tokens, an integer part and a fractional part. Intensities enter only through the ordering. In the ablation, single tokens at 0.1 resolution were about equal (Appendix C).
- Precursor masking (Sec. 2.1, 4.3): the precursor m/z is masked with probability 0.5 during training and always given at inference. Never masking hurts, and full masking is better than never masking (Appendix C, Table 2).
- Output: molecular formula tokens, then the structure as BPE tokens over deepSMILES. Without BPE, performance collapses: meaningful-match 0.06 vs 0.64 on EnvedaDark (Table 2).
- Loss: cross-entropy weighted inversely to the number of spectra per structure (Sec. 4.3).
- Formula conditioning (Sec. 4.6, Appendix D): because the formula is emitted first, the beam can be forced to the known formula. This is not used for the main results; its effect is in Table 3.
- Inference (Sec. 4.6): beam search with 25 beams ("beyond which performance no longer improves"). Decode BPE to deepSMILES to SMILES, drop invalid outputs, rerank, and apply the confidence model to the top-1.
- Reranker (Sec. 4.4, Appendix F): XGBoost learning-to-rank (NDCG). It is trained on predictions from an MS2Mol model trained on a structure-disjoint split A and evaluated on split B: 11,602 public structures plus 667 internal structures, 95,949 spectra. Features:
  - Model outputs: sequence log-probability, beam rank, SMILES length, MW.
  - Precursor-vs-candidate mass difference and its square, and whether the difference matches a known adduct.
  - Spectral entropy and number of peaks.
  - For 11 properties (PSA, QED, SA score, BertzCT, logP, HBA, Fsp3, heteroatoms, rotatable bonds, aliphatic and aromatic rings): the difference and squared difference between the candidate's computed value and the value predicted directly from the spectrum by MS2Prop (ref. 53), plus the raw value.
- Confidence model (Sec. 2.4, 4.5): XGBoost regression of the top-1's Tanimoto to the truth, using the same features. MAE 0.13, R^2 0.4. Mass-difference features dominate permutation importance (Fig. 4c).
- Metrics (Sec. 2.2, Appendix I): Tanimoto on RDKit topological fingerprints. Close match > 0.675 (precision 0.79, recall 0.81); meaningful match > 0.4 (precision 0.92, recall 0.71) (Table 6). The thresholds were fitted to 1,288 blinded annotations by 6 chemists, including about 10% random control pairs. Exact match = first 14 characters of the InChIKey. Top-k = best of the top k (k = 1, 10, 25).

## Data

- Experimental training data (Sec. 2.1): 1,018,747 spectra of 46,972 structures merged from refs [7, 30-34], namely GNPS, MoNA, ReSpect, MassBank, **NIST (ref. 33)** and **METLIN** (commercial). They add 37,424 internal spectra of 6,821 purified natural products (AnalytiCon library; timsTOF Pro 2; positive and negative mode; CID 20/40/60 eV; 14 adduct types). Total: 1,056,171 spectra from 50,083 structures. Appendix C says the internal set is 33,634 spectra, an unexplained discrepancy.
- Weak supervision: CFM-ID 4.0-simulated spectra of natural products in the LOTUS database (refs 35, 36, 12). The count is not given.
- **Forbidden-data flags.**
  - NIST is in the training data of every MS2Mol variant. "MS2Mol PA" means "publicly *and commercially* available", so it also includes NIST and METLIN.
  - The MS2Prop property model used for reranker and confidence features was "trained solely on publicly and commercially available data" (Appendix F), so it presumably also includes NIST.
  - The CSI:FingerID baseline (SIRIUS 5.6.3) is a third-party tool.
  - LOTUS aggregates external NP databases. The paper does not list them; check whether it includes NPAtlas/NPASS before reusing LOTUS-derived structures. My expectation, unverified here, is that it includes NPAtlas.
  - No checkpoint or code is public in any case.
- Preprocessing (Sec. 4.1): keep the top 256 peaks; drop spectra with fewer than 5 peaks; remove stereochemistry, keep the largest fragment of salts, canonical tautomer (RDKit).
- Test sets:
  - EnvedaDark: 1,010 spectra from 226 AnalytiCon NPs not in PubChem or COCONUT. Three collision energies, 7 adducts ([M-H]-, [M+H]+, [M+NH4]+, [M+Na]+, [M+Cl]-, [M+K]+, [M-H2O+H]+), both ion modes.
  - EnvedaLight: 1,856 spectra from 454 in-house molecules that are in structure databases but not in spectral libraries.
  - CASMI 2022: extracted from the trial mzML files for 500 compounds, one highest-intensity spectrum per compound (Appendix G). The paper does not report how many survived filtering.
  - Train/test structure disjointness is implied for EnvedaDark (its molecules are absent from the public databases). For EnvedaLight and CASMI 2022, no explicit overlap removal against the 50K training structures is described. The reranker split is structure-disjoint.
- CSI:FingerID baseline settings (Sec. 4.2): SIRIUS 5.6.3, MS1 isotope data supplied, top 256 fragments, each spectrum evaluated separately (no merging across energies or adducts), "Bio Database" for both formulas and structure search, Q-TOF 10 ppm, no timeout. No prediction counts as a miss.

## Results

Conditioning for Table 1. **Formula not given** (MS2Mol predicts it; SIRIUS predicts formulas for CSI:FingerID). The precursor m/z is given. Each spectrum is scored separately (per-spectrum, not per-molecule). MS2Mol: 25 beams, reranked by the XGBoost ranker, top-k = best Tanimoto among the first k. Baselines are evaluated by the authors, not copied. "MS2Mol PA" excludes internal spectra but includes NIST and METLIN. Values are % of spectra (MM = Tanimoto > 0.4, CM = Tanimoto > 0.675, EM = InChIKey-14 match).

Table 1:

| Test set | Model | MM@1 | MM@10 | MM@25 | CM@1 | CM@10 | CM@25 | EM@1 | EM@10 | EM@25 |
|---|---|---|---|---|---|---|---|---|---|---|
| EnvedaDark | MS2Mol | 62.1 | 82.6 | 87.6 | 21.4 | 31.7 | 36.8 | 1.6 | 2.0 | 2.1 |
| EnvedaDark | MS2Mol PA | 51.9 | 75.4 | 80.1 | 15.2 | 26.0 | 29.6 | 0.9 | 1.2 | 1.2 |
| EnvedaDark | Cosine | 31.0 | 60.8 | 73.3 | 7.2 | 13.3 | 17.3 | 0.0 | 0.0 | 0.0 |
| EnvedaDark | CSI:FingerID | 42.9 | 68.8 | 75.1 | 11.0 | 18.8 | 21.2 | 0.0 | 0.0 | 0.0 |
| EnvedaLight | MS2Mol | 72.7 | 88.0 | 91.5 | 37.0 | 50.6 | 56.6 | 2.3 | 8.0 | 8.5 |
| EnvedaLight | MS2Mol PA | 64.0 | 83.2 | 86.9 | 27.6 | 42.8 | 47.8 | 1.8 | 4.4 | 4.5 |
| EnvedaLight | Cosine | 15.1 | 63.7 | 81.0 | 2.3 | 10.2 | 15.8 | 0.8 | 1.5 | 1.9 |
| EnvedaLight | CSI:FingerID | 55.5 | 77.2 | 81.7 | 29.7 | 41.4 | 47.2 | 10.5 | 26.1 | 31.7 |
| CASMI 2022 | MS2Mol | 63.9 | 81.0 | 85.2 | 36.1 | 47.9 | 51.7 | 9.4 | 12.0 | 12.8 |
| CASMI 2022 | MS2Mol PA | 62.5 | 79.4 | 82.8 | 29.1 | 43.3 | 48.9 | 7.2 | 10.0 | 10.4 |
| CASMI 2022 | Cosine | 44.9 | 66.1 | 73.1 | 24.2 | 36.9 | 41.3 | 6.6 | 8.0 | 8.2 |
| CASMI 2022 | CSI:FingerID | 57.9 | 71.3 | 74.9 | 35.5 | 48.1 | 52.7 | 13.4 | 28.9 | 32.3 |

EnvedaDark exact match: 1.6% top-1 is 16 spectra from 7 molecules (Sec. 2.2). The text (Sec. 2.5) gives exact-match comparisons of "13% to 9% and 11% to 2%" for CASMI and EnvedaLight, consistent with the EM@1 column. Mean Tanimoto values are given only in figures (Fig. 3c,d): accuracy falls with distance to the training set, the mean similarity is "nearly 3x" higher for the most similar bin (>= 0.94) than the least similar (0.44-0.50), and by NP class it is best for flavonoids, monoterpenoids and steroids and worst for macrolides, cyclic peptides and fatty acids.

Confidence model (Sec. 2.4, Fig. 4). The top 10% most confident EnvedaDark predictions reach 63.4% close-match and 98% meaningful-match accuracy, versus 21% and 62% overall.

Ablations (Appendix C, Table 2). Each cell gives the fraction with Tanimoto > 0.4 / > 0.675 at top-1. Ablations are un-reranked and should be compared with MS2Mol_un-reranked.

| Ablation | EnvedaDark | EnvedaLight | CASMI |
|---|---|---|---|
| MS2Mol (reranked) | 0.62 / 0.21 | 0.73 / 0.37 | 0.64 / 0.36 |
| MS2Mol_un-reranked | 0.64 / 0.19 | 0.70 / 0.35 | 0.62 / 0.32 |
| no_precursor_masking | 0.57 / 0.15 | 0.68 / 0.33 | 0.57 / 0.27 |
| full_precursor_masking | 0.58 / 0.20 | 0.69 / 0.35 | 0.59 / 0.30 |
| unweighted_loss | 0.62 / 0.17 | 0.70 / 0.34 | 0.61 / 0.31 |
| single_m/z_token | 0.62 / 0.21 | 0.71 / 0.35 | 0.61 / 0.31 |
| no_formula_prepending | 0.58 / 0.22 | 0.70 / 0.36 | 0.57 / 0.31 |
| no_bpe | 0.06 / 0.00 | 0.08 / 0.00 | 0.09 / 0.02 |
| no_internal | 0.53 / 0.15 | 0.65 / 0.26 | 0.63 / 0.30 |
| no_lotus | 0.62 / 0.17 | 0.69 / 0.35 | 0.61 / 0.31 |
| no_lotus_no_internal | 0.50 / 0.12 | 0.63 / 0.26 | 0.63 / 0.29 |

The reranker gains about +2 to +4 points at the close-match threshold but loses 2 points of meaningful match on EnvedaDark.

True-formula conditioning (Appendix D, Table 3; un-reranked; top-1 fraction > 0.4 / > 0.675):

| True formula forced | EnvedaDark | EnvedaLight | CASMI |
|---|---|---|---|
| no | 0.64 / 0.19 | 0.70 / 0.35 | 0.62 / 0.32 |
| yes | 0.70 / 0.23 | 0.75 / 0.43 | 0.68 / 0.36 |

Exact-match rates under formula conditioning are not reported.

## Limitations and caveats

- Exact identification is rare on novel NPs: 1.6% top-1 and 2.1% top-25 on EnvedaDark, from 7 of 226 molecules. The headline numbers are Tanimoto-threshold rates. A 0.4 threshold on RDKit topological fingerprints is generous, and the authors themselves say the thresholds "should not be expected to generalize perfectly".
- Per-spectrum scoring of several adducts and energies of the same 226 molecules inflates the effective sample size. There are no confidence intervals.
- In-domain advantage: MS2Mol trains on 33-37K internal AnalytiCon spectra from the same instrument and pipeline as EnvedaDark and EnvedaLight (the no_internal ablation drops EnvedaDark close match from 0.19 to 0.15). The baselines get no such adaptation.
- Baselines are handicapped on EnvedaDark: CSI:FingerID searched only the "Bio Database" and each spectrum was scored separately. On EnvedaDark, database methods cannot score an exact match by construction. Library search used MS2Mol's own training spectra as the reference library.
- NIST and METLIN are in all training variants, and leakage control for CASMI 2022 and EnvedaLight against the 50K training structures is not described.
- Reproducibility: it is a preprint, the promised code, model and datasets were not found, and Sec. 4.3 and Table 4 disagree on learning rate and batch size, as the main text and Appendix C do on internal-spectra counts.
- Unranked generation is often better at the 0.4 threshold (0.64 vs 0.62 on EnvedaDark), so the reranker is not uniformly helpful.

## Relevance to CASMI

- Mapping: the closest of these four papers to our setting. It targets natural products, evaluates on NP spectra not in PubChem or COCONUT, compares directly with CSI:FingerID, and supports hard formula conditioning, which is our situation since the formula is known.
- What it predicts for us:
  - A from-scratch spectrum-to-SMILES transformer rarely produces the exact structure for novel NPs: about 2% exact even at top 25, and the formula-known numbers are only reported at Tanimoto thresholds, not exact match. Formula forcing adds about +4 to +8 points at both thresholds (Table 3).
  - On known molecules (CASMI 2022), retrieval with CSI:FingerID beats it on exact match (13.4 vs 9.4 top-1; 32.3 vs 12.8 top-25).
  - For our MRR@25 with InChIKey first-block matching, generated candidates will mainly matter for queries where retrieval cannot contain the truth. Even there, the per-query hit rate will be low. They must be merged into the pool and reranked by our scorers, not trusted on their own.
  - Its "close-match" rate (21-37% top-1) is similar to what our retrieval already achieves through scaffold-sharing neighbours (median nearest-of-top-20 Tanimoto 0.64), so it adds little beyond our retrieval unless it lands exact hits.
- Adoptable components:
  - Integer and fractional m/z tokenization, and intensity-ordered peaks with the precursor first.
  - 50% precursor masking during training.
  - Inverse-frequency loss weighting per structure.
  - BPE over deepSMILES, which was critical in their ablation.
  - Formula-first output with forced formula prefix at inference. This is cheap and directly useful since we know the formula.
  - CFM-ID-style simulated spectra of NP structures as weak supervision (the LOTUS ablation helps). We would simulate from COCONUT or PubChem instead of LOTUS unless LOTUS is cleared.
  - An XGBoost reranker and confidence model using mass-difference and spectrum-predicted-property discrepancy features. This mirrors our reranker and suggests adding "candidate property minus spectrum-predicted property" features.
- Compute: BART-base scale (6+3 layers, d 768) with 25-beam search is feasible on a T4 in fp16 for one spectrum per query. The paper gives no timings.
- Checkpoints, licence and data: nothing public. The paper is CC BY-NC 4.0. Any reimplementation must exclude NIST and METLIN (METLIN is not on our forbidden list but is commercial) and train only on allowed spectra (GNPS, MoNA, MassBank, competition data) plus simulated spectra from allowed structures.
