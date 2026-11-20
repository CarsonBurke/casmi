# DeniMS: De novo molecule generation from MS/MS via contrastive spectrum-graph alignment and diffusion

| | |
|---|---|
| Authors, venue, year | Harnik, Cohen, Kendler, Tzanani, Milo (Ben-Gurion University of the Negev; Israel Institute for Biological Research; Technion); ChemRxiv preprint, posted 16 Feb 2026, not peer reviewed |
| Links | https://doi.org/10.26434/chemrxiv.15000101/v1 ; code https://github.com/Milo-group/DeniMS ; FragHub-trained weights and cleaned data on Zenodo (record 18539020) |
| Full text | [full/denims.md](full/denims.md) (main text only; the SI was not read) |
| Task | de novo generation from HRMS tandem spectra, formula known |
| Input → output | all available MS/MS spectra of one molecule (multiple collision energies and adducts, embeddings averaged) + molecular formula → 25 sampled graphs ranked by frequency |

## Claim in one paragraph

DeniMS conditions a DiGress-style discrete graph diffusion model on a learned contrastive embedding instead of a predicted fingerprint. A transformer over fragment-formula-annotated peaks is aligned contrastively (trainable temperature) with a graph-transformer encoder. Atoms are fixed by the known formula, so the diffusion model only generates bonds. It is pretrained as a graph-to-graph autoencoder on frozen graph embeddings and then fine-tuned on the MS embeddings. On NIST23 with a random split (molecules ≤ 29 heavy atoms), the contrastive conditioning beats a fingerprint conditioning: pairwise matching accuracy 91.1% vs 68.0%, top-1 22.7% vs 22.2%, top-5 41.5% vs 34.1%. Under an MCES split, PMA falls to 77.7% vs 34.9% for fingerprints. A model trained on the open FragHub library (mostly MSnLib after cleaning) reaches 7.8% top-1 on a random FragHub split and 10.8% on NIST23 with overlapping molecules removed.

## Method

- **MS encoder.** A transformer over peaks tokenised with their annotated fragment formulas. Each training molecule contributes one randomly chosen spectrum per iteration. Batches mix structurally similar and dissimilar molecules.
- **Graph encoder.** A graph transformer, trained jointly with the MS encoder under a contrastive loss with trainable temperature (CLIP-style).
- **Generator.** DiGress discrete diffusion over edges, with nodes given by the formula. It is trained in three stages:
  - as a graph-to-graph autoencoder conditioned on the frozen graph embedding;
  - then fine-tuned on MS embeddings.
  - SI Section 4.2 describes the stages; it was not read.
- **Inference.**
  - The embeddings of all spectra of the query molecule are averaged.
  - 25 samples are drawn and ranked by how often each structure is generated.
  - Metrics report the best value within the top-k.
- **Fingerprint reference.** The same diffusion model conditioned on a predicted fingerprint (SI 2.2).

## Data

- **NIST23 (forbidden to us).** All headline numbers are trained and tested on it. The NIST-trained model is unusable for us, and its weights are not released.
- **FragHub (open aggregation of public libraries).** After instrument-metadata and noise filtering, mostly MSnLib.
  - Usable for us, subject to checking FragHub's constituent libraries against our rules. The paper calls them "open spectral libraries" but does not list them, and we have not verified the list.
  - The released weights are trained on FragHub.
  - MSnLib was acquired on purchasable screening libraries. Its natural-product share was not checked.
- **Size limit.** Molecules are limited to ≤ 29 heavy atoms. Our hidden natural-product truths are often larger.
- **Splits.** 80/10/10 random and MCES splits.

## Results

Pairwise matching accuracy (main text, SI Table S2; batches of 512 paired spectra and graphs, NIST23):

| Conditioning | Random split | MCES split |
|---|---|---|
| Contrastive embedding | 91.1 | 77.7 |
| Predicted fingerprint | 68.0 | 34.9 |

Figure 2B (NIST23 random split; numbers transcribed from the figure; columns are accuracy %, mean MCES, mean Tanimoto, MCES ≤ 6 %, fragment match %, decisiveness %):

| Setting | Acc | MCES | Tanimoto | MCES ≤ 6 | Fragment match | Decisiveness |
|---|---|---|---|---|---|---|
| Top-1 contrastive | 22.7 | 4.97 | 0.507 | 70.8 | 55.1 | 38.3 |
| Top-1 fingerprint | 22.2 | 5.51 | 0.500 | 65.7 | 51.4 | 47.5 |
| Top-5 contrastive | 41.5 | 3.59 | 0.639 | 78.5 | 66.1 | – |
| Top-5 fingerprint | 34.1 | 4.30 | 0.586 | 72.8 | 59.1 | – |

Figure 2C (contrastive top-1 % by heavy-atom count, NIST23 random split):

| Atoms | 6-10 | 11-15 | 16-20 | 21-25 | 26-29 |
|---|---|---|---|---|---|
| Top-1 (n) | 43.7 (169) | 25.7 (568) | 21.6 (532) | 13.4 (299) | 7.9 (164) |

Figure 2D (top-1 % by number of spectra averaged per molecule):

| Spectra | 0-6 | 7-12 | 13-18 | 19-24 | 25+ |
|---|---|---|---|---|---|
| Top-1 (n) | 21.4 (266) | 22.5 (653) | 21.2 (537) | 25.5 (188) | 30.7 (88) |

FragHub-trained model (main text and Figure 3B): top-1 is 7.8% on a random FragHub test split and 10.8% on NIST23 with overlap removed. By size:

| Atoms | 6-10 | 11-15 | 16-20 | 21-25 | 26-29 |
|---|---|---|---|---|---|
| FragHub test | 36.5 | 17.5 | 12.0 | 5.6 | 4.5 |
| NIST23 (external) | 23.0 | 13.7 | 8.7 | 2.5 | 4.1 |

The MCES-split generation numbers are only in SI Table S7, which was not read. The text says performance "decreased" there and that the contrastive model "remained superior". It also says the MCES test set is skewed toward larger molecules (SI Tables S12, S14).

## Limitations and caveats

- **Headline results are random-split and NIST23**, with up to 25+ spectra per test molecule averaged. The strict-split generation accuracy is not in the main text.
- **Comparisons.** No comparison with any published de novo method (DiffMS, MADGEN, MS-BART, FRIGID) on MassSpecGym or NPLIB1, so results are not commensurable with the rest of the cluster.
- **Contrastive vs fingerprint at top-1.** The gap is small (22.7 vs 22.2). The large PMA gap does not translate into top-1, only into top-5 (41.5 vs 34.1). The contrastive embedding spreads probability over near neighbours; the paper describes this as "less decisive".
- **Molecule size.** Limited to ≤ 29 heavy atoms, and accuracy falls steeply with size: 7.9% at 26-29 atoms, 4.5% when trained on FragHub.
- **Formula is assumed known.**
- **Not checked.** The SI and the Zenodo/GitHub artefacts were not checked.

## Relevance to CASMI

- **Hardest honest split.** The strict-split generation accuracy is not in the main text (SI Table S7). The best clean numbers come from the FragHub-trained model:
  - 10.8% top-1 on overlap-filtered NIST23 (open training, external test);
  - 4.1-4.5% top-1 at 26-29 heavy atoms, which is the small end of our hidden set.
  - MCES-split PMA of 77.7% is a retrieval-like discrimination score within batches of 512 random molecules. It says nothing about isomers.
- **Leakage and oracles.**
  - The random split leaves near analogs across train and test.
  - Averaging all spectra of a test molecule uses multi-condition information that a single hidden-set query will not have.
  - The formula is given.
  - There is no test-time verifier and no oracle.
- **Our losses.**
  - It writes structures, so in principle it reaches never-listed truths (~0.30 of hidden weight). The measured reach on molecules of our size is a few percent, and it is never measured against a DB.
  - It has nothing on near-isomer confusability at replicate noise. Batch-of-512 PMA uses random negatives, not isomers, so it cannot speak to that.
- **Reach versus verification.** The paper does not address it. Its implicit verifier is sample frequency, which is the generator's own mode.
- **Transferable idea.** Condition the writer on a learned, contrastively trained embedding instead of a fixed fingerprint. This is consistent with our E2S design, where the writer reads the same latent the judge uses. The evidence here is that a learned embedding improves top-5 diversity around the truth more than top-1. That suggests it widens reach but needs a separate verifier to pick.
