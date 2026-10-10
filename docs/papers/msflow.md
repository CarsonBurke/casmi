# MSFlow: De novo molecular structure elucidation from mass spectra via flow matching

| | |
|---|---|
| Authors, venue, year | Ghaith Mqawass, Tuan Le, Fabian Theis, Djork-Arné Clevert (TUM, Pfizer R&D Berlin, Helmholtz Munich). Preprint, no venue. arXiv v1 23 Feb 2026; **v2 (12 Mar 2026) withdraws the paper**: "This preprint has been withdrawn by the authors after identifying a potential data leakage issue. Further analysis is underway" |
| Links | arXiv https://arxiv.org/abs/2602.19912 (v1 is the only content version) ; code https://github.com/ghaith-mq/MSFlow (README says MIT; the paper says "non-commercial usage"; weights on Google Drive, linked from the README) |
| Full text | [full/msflow.md](full/msflow.md) (withdrawn v1) |
| Task | de novo generation (spectrum → continuous CDDD descriptor → SAFE string) |
| Input → output | MS/MS spectrum (MIST with SIRIUS peak-formula annotations) → predicted 512-d CDDD embedding → BERT-style discrete flow matching decoder with AdaLN conditioning and classifier-free guidance → 100 SAFE samples ranked by frequency |

## Claim in one paragraph

MSFlow replaces the binary fingerprint in the "MIST then decoder" pipeline with a continuous 512-d CDDD embedding (Winter et al.), which it argues loses less information. MIST is retrained to regress CDDD from spectra. A SAFE-token discrete flow matching transformer (uniform prior, Gat et al. probability-denoiser parameterization), trained on 2.8M molecules, decodes the predicted CDDD with classifier-free guidance. The withdrawn v1 claims the following (Table 1):
- **NPLIB1:** top-1 exact match 44.70% and top-10 58.53%, versus DiffMS 8.34% / 15.44%. This is the "up to 45%" in the abstract.
- **MassSpecGym:** top-1 32.00% and top-10 42.53%, versus DiffMS 2.30%. This is the "up to fourteen-fold", 32.00 / 2.30 = 13.9x.

The authors withdrew the paper 17 days later for "a potential data leakage issue". **Treat every number below as invalid until a corrected version appears.**

## Method

- **Two stages (Sec. 3, Fig. 2).**
  - Stage 1: a MIST encoder (peak m/z and intensity plus SIRIUS peak-formula assignments, set transformer, output at the precursor/CLS token) is trained on NPLIB1 or MassSpecGym training spectra to regress the CDDD embedding of the true molecule.
  - Stage 2: a decoder learns p(SAFE | CDDD) on about 2.8M molecules, with the condition computed from the true structure.
  - At test time, the predicted CDDD conditions the decoder.
- **Decoder.**
  - BERT-like bidirectional transformer over SAFE tokens.
  - Discrete flow matching CTMC with a uniform prior over the vocabulary. Velocity u = (X_hat_{1|t} - delta_{X_t}) / (1 - t), linear interpolation path, Euler steps. Loss: per-position cross-entropy on clean tokens (Eqs. 1-3).
  - Conditioning through adaptive LayerNorm: AdaLN(H, Y) = S(Y) * LN(H) + B(Y).
  - Classifier-free guidance: the condition is randomly dropped in training and mixed with a guidance scale at inference. The drop rate, guidance scale, step count and model size are not given; they are deferred to an appendix that does not exist in v1.
- **Formula.**
  - The encoder uses SIRIUS formula annotations of the peaks: "a predicted molecular formula assignment produced by SIRIUS".
  - The decoder takes no formula input, and the paper describes no formula filtering of generated samples. Formula use at evaluation is therefore limited to the encoder's SIRIUS annotations. The paper does not say whether these used the true precursor formula. The MassSpecGym/DiffMS pipelines it follows use the ground-truth formula for peak annotation.
- **Sampling and ranking.** "We sample 100 molecules per spectrum. We rank the generated molecules based on their frequencies" (Sec. 3.7).
- **Ablations reported.**
  - MSFlow (ECFP): the same decoder conditioned on a MIST-predicted Morgan fingerprint.
  - MIST + CDDD decoder: the original CDDD RNN decoder applied to the predicted CDDD; top-1 only.
  - An oracle with ground-truth CDDD.

## Data

- **Decoder training.** DSSTox + **HMDB** + COCONUT + MOSES, plus the NPLIB1 and MassSpecGym training molecules, about 2.8M in total. Validation and test molecules of both benchmarks are excluded (Sec. 3.4). **It contains HMDB, which is forbidden for us.**
- **CDDD model.** A pretrained autoencoder by Winter et al. Its training data is not described in the MSFlow paper. Any test structures in the CDDD training corpus would be a possible leakage path; that is our speculation, not stated.
- **Evaluation.**
  - NPLIB1 (CANOPUS): about 8K spectra / 7K molecules, 2D-InChIKey-disjoint splits.
  - MassSpecGym: about 231K spectra / 27K molecules, MCES >= 10 split.
  - Both use the DiffMS train/val/test splits (Sec. 3.6). There is no NIST.

## Results

**Table 1 (withdrawn v1).** 100 samples ranked by frequency. Rows marked ‡ are copied from DiffMS, † from MS-BART, and * are the authors' runs. The CDDD/ECFP conditions are **predicted by MIST from the spectrum, not oracle**. The decoder gets no explicit formula.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| **NPLIB1** | | | | | | |
| Spec2Mol‡ | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MADGEN‡ | 2.10% | 20.56 | 0.22 | 2.39% | 12.64 | 0.27 |
| MIST + Neuraldecipher‡ | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist‡ | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| DiffMS‡ | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART† | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSFlow (ECFP)* | 12.95% | 8.84 | 0.53 | 19.42% | 6.61 | 0.61 |
| MIST + CDDD decoder* | 40.97% | 6.62 | 0.70 | – | – | – |
| MSFlow (CDDD)* | 44.70% | 3.79 | 0.72 | 58.53% | 2.46 | 0.82 |
| **MassSpecGym** | | | | | | |
| SMILES Transformer‡ | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist‡ | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer‡ | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol‡ | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher‡ | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Generation‡ | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN‡ | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS‡ | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MS-BART† | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| MSFlow (ECFP)* | 5.17% | 17.01 | 0.31 | 6.71% | 13.87 | 0.41 |
| MIST + CDDD decoder* | 24.10% | 13.40 | 0.56 | – | – | – |
| MSFlow (CDDD)* | 32.00% | 6.38 | 0.69 | 42.53% | 5.25 | 0.74 |

Other numbers from the text:
- **Oracle (ground-truth CDDD as the condition), NPLIB1:** top-1 86.55%, top-10 91.28%. For comparison, the paper cites MS-BART with gold fingerprints at 73.50% / 79.12%.
- **MassSpecGym per-unique-molecule mean accuracy:** CDDD decoder 29.1%, MSFlow-CDDD 29.6%, MSFlow-ECFP 0.9%. The paper does not say whether this is top-1 or top-10.
- **Functional-group recovery on MassSpecGym:** precision 0.868, recall 0.863, F1 0.854 ± 0.298.
- Molecular-size and flexibility breakdowns are figure-only (Fig. 4).

## Limitations and caveats

- **Withdrawn for potential data leakage.** The authors' own statement, on arXiv v2, is the overriding caveat. The specific cause is not stated.
- **Candidate leakage paths a reader should consider (our analysis, unconfirmed):**
  1. **Batched MIST inference with the pre-fix padding-mask bug.** The repo's encoder inference script (ms_scripts/condition_inference.py) imports DiffMS's `SpectraEncoderGrowing` and runs batched inference over the DiffMS test dataloader.
     - DiffMS's MIST attention code contained the `attn += attn_mask` bug until a fix commit on 2026-03-10. MSFlow was withdrawn on 2026-03-12. The timing fits, but the withdrawal does not name a cause.
     - With the bug, padded batches let spectra of the same molecule share information. FRIGID (Table 7) shows this inflating MassSpecGym MIST fingerprint Tanimoto from 0.457 to 0.812 and MIST + MolForge top-1 from 10.73% to 31.75%.
     - MassSpecGym-in-the-Wild (Sec. 6.1) documents the same bug.
  2. **The CDDD autoencoder.** It was pretrained by Winter et al. on a large public corpus. If benchmark test structures are in it, the CDDD decoder could reconstruct memorized test molecules from approximate embeddings. The very high "MIST + CDDD decoder" baseline (40.97% NPLIB1 top-1, with no MSFlow decoder at all) fits this. We do not know the corpus contents.
  3. **The decoder training set adds the benchmark training molecules.** That is legitimate on its own; the paper says validation and test molecules are excluded.
- **Implausibly large gains.** The MassSpecGym top-1 of 32.00% was about 1.75x FRIGID's later 18.29% (formula given) and 14x DiffMS. The ECFP-conditioned variant of the same decoder gets only 5.17%. A switch from fingerprint to CDDD should not plausibly add 27 points on an MCES-disjoint split without leakage.
- **No compute numbers.** No hyperparameters for guidance or steps, no appendix despite a reference to one, and no statement of the ground-truth versus predicted formula used for the SIRIUS peak annotation.

## Relevance to CASMI

- **Do not use the numbers.** They are retracted by the authors pending a leakage analysis. The "45%" is NPLIB1 top-1 exact match with MIST-predicted (not oracle) CDDD, 100 samples ranked by frequency, the DiffMS split, and no explicit formula conditioning in the decoder. It is not a credible estimate of what a CDDD-conditioned generator would achieve for us.
- **Data and license.** The decoder was trained on a set including HMDB, so the released weights are unusable for us. There is also a license inconsistency: MIT in the README versus "non-commercial" in the paper.
- **Ideas still worth noting.**
  - A continuous, information-rich intermediate condition (a learned molecular embedding) instead of a binary fingerprint. The oracle-condition upper bound (86.55% NPLIB1 top-1) shows the decoder can invert a good embedding. Any leakage in the CDDD model would inflate this too.
  - A SAFE discrete flow matching decoder with AdaLN and classifier-free guidance is a credible alternative to an MDLM decoder for seeded generation.
  - For us, retrieval-candidate embeddings could serve as conditions to generate analogs. Any such embedding model must itself be trained on clean data.
- **Watch item.** Check arXiv 2602.19912 for a corrected v3 before citing anything from this work.
