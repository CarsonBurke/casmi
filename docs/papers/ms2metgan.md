# MS2MetGAN: Latent-space adversarial training for metabolite-spectrum matching in MS/MS database search

| | |
|---|---|
| Authors, venue, year | Tsai, Dwyer, Nuckels, Wang (Univ. Tennessee at Chattanooga; Middle Georgia State Univ.); arXiv preprint 2603.13342v1, 7 Mar 2026 (cs.LG) |
| Links | arXiv https://arxiv.org/abs/2603.13342 (HTML v1 includes the Supplementary Information); web server http://bioinfo3.research.utc.edu/MS2MetGan/ ; no code repository stated; released latent vectors of MetaCyc v29.0 compounds |
| Full text | [full/ms2metgan.md](full/ms2metgan.md) |
| Task | inverse retrieval / joint spectrum-structure scoring (binary match classifier over latent pairs) |
| Input → output | [M+H]+ MS/MS spectrum (binned) + candidate structure (graph) → true-match score; candidates from a 0.02 Da precursor window |

## Claim in one paragraph

Two separately trained autoencoders map a binned spectrum (to a 1,500-D latent) and a molecular graph (to a
1,280-D latent). A classifier ("discriminator") takes the concatenated pair and predicts true match (1) vs
decoy (0). Round 0 trains it with one PubChem same-formula isomer per spectrum (MACCS Tanimoto <= 0.75) as
the negative. Rounds 1-9 alternate a GAN: a generator maps the spectrum latent to a fake structure latent
that fools the current discriminator, and the discriminator is retrained against these generated latents.
The round-9 discriminator is MS2MetGAN. On nine public [M+H]+ benchmarks it reports mean top-1 76.33%
against MetaCyc and 79.35% against up-to-10 PubChem isomer decoys, versus 69.21% (MIDAS) and 68.72%
(SF-Matching) for the best of eight baselines (Tables 1-2). Its value for us is mostly the third-party
re-run of eight tools on the same candidate sets (Tables 1-2, S1-S18), including CASMI 2022, where
MS2MetGAN itself is among the weakest tools.

## Method

**Spectrum representation (SI 1.1.1).**
- Bins of 0.1 m/z over m/z <= 1500 (15,000 bins). Peaks above 1500 dropped. Intensities of peaks in a bin are
  summed; the vector is normalised to [0, 1] (presumably by its max; not stated). Linear intensity: no sqrt
  or log transform.
- The encoder input first sums adjacent bins, giving 7,500 bins of 0.2 m/z (Sec. 4.1).
- Every peak is read: no peak cap and no intensity threshold.
- Training spectra of the same metabolite are merged by **concatenating peak lists** (no merging, no
  summing) before binning: 51,934 MoNA spectra become 10,566 merged spectra. Test spectra are **not**
  merged. So training inputs are multi-CE, multi-instrument composites; test inputs are single spectra.
- No precursor m/z, adduct, collision energy or instrument input. The precursor is used only to select
  candidates within 0.02 Da.

**Spectrum autoencoder (Sec. 4.1).** MLP. Encoder: three fully connected layers ("shared") from 7,500 to a
1,500-D latent. Decoder: seven linear layers back to 7,500, tanh on the first six, ReLU on the last.
Dropout 1e-4 on all layers. Reconstruction loss not stated (presumably MSE).

**Structure autoencoder (Sec. 4.1).** MassFormer (Graphormer) encoder over node, edge and spatial
features, then a norm layer and a "10 x 10 fully connected layer" to a 1,280-D latent (dimensions as
written; they do not obviously multiply out). Decoder: 12-layer transformer, norm layer, "10 x 3 linear
layer" reconstructing node features. No fingerprint, formula or fragment information beyond what the
graph autoencoder retains.

**Two-stage autoencoder training with per-sample encoders (Sec. 4.1).** This is the unusual part.
- Stage 1: train encoder and decoder on all training data until no improvement (CA1, MA1).
- Stage 2: freeze the decoder. For **each** training sample, fine-tune a private copy of the encoder
  (initialised from CA1/MA1) to reconstruct that one sample.
- At test time every query spectrum and every candidate structure gets the same treatment: an encoder copy
  fine-tuned on that item alone, decoder frozen. The latent is the output of that fine-tuned encoder.
- In effect each latent is a per-item optimisation (auto-decoder style) anchored by the shared frozen
  decoder. The authors call the cost the main limitation (Sec. 3); they pre-encoded MetaCyc v29.0.

**Discriminator (Sec. 4.2).** Input: concat(spectrum latent 1,500, structure latent 1,280). A 16-layer
transformer, a norm layer, a shared fully connected layer and a final linear layer **with ReLU**. Target 1
for true pairs, 0 for decoys. The loss is not named (BCE or MSE). How a single 2,780-D vector is tokenised
for a transformer is not described. A ReLU output for a 0/1 target can emit exact zeros for many decoys,
so ties are possible; tie handling in ranking is not stated.

**Generator (Sec. 4.2).** Three linear layers with ReLU, spectrum latent → structure latent. No noise input
is mentioned, so it is a deterministic map: one fake structure latent per spectrum per round. Its
objective is to make the frozen previous-round discriminator output "true" (exact loss not stated).

**Negatives and adversarial schedule (Sec. 4.2, SI 1.1.1).**
- Round 0: negatives are one PubChem isomer per training spectrum, same formula, MACCS Tanimoto <= 0.75 to
  the truth. So positives:negatives is 1:1 and the negative is a deliberately dissimilar isomer.
- Train D until 99% accuracy → GAN-0.
- Rounds k = 1..9: train G until 99% of its outputs fool D_(k-1) (98.75% in the final round); then train D_k
  to 99% accuracy against G_k's latents (whether round-0 PubChem decoys stay in the negative set is not
  stated). GAN-9 is MS2MetGAN.
- Stopping rules are accuracy thresholds; on which data (training or held-out) is not stated. Why 9
  rounds, and why GAN-9 rather than GAN-7, is not stated; Table 4/5 show GAN-7 and GAN-9 within 0.3 points
  of each other, and earlier rounds swing by 30 points per dataset.
- Generated latents are not constrained to decode to a valid molecule, let alone one with the query's
  formula. The negatives are off-manifold points chosen to be hard for the current discriminator.

**Scoring.** D's output ranks candidates in the 0.02 Da window. No fusion with other scores.

## Data

- **Training:** 51,934 [M+H]+ spectra from MoNA (MassBank of North America), merged by metabolite to 10,566
  composite spectra. The MoNA export (experimental-only or including in-silico libraries such as
  LipidBlast) is not specified. MoNA does not distribute NIST; no NIST or closed vendor library stated.
  Decoys from PubChem. MoNA and PubChem are allowed for us.
- **Test (SI 1.1.2):** nine positive-mode [M+H]+ sets:

  | Set | n spectra | Source |
  |---|---|---|
  | CASMI2016SP | 122 | SF-Matching subset of CASMI 2016 |
  | CASMI2017SP | 42 | SF-Matching subset of CASMI 2017 |
  | CASMI2016FP | 381 | all CASMI 2016 [M+H]+ |
  | CASMI2017FP | 146 | all CASMI 2017 [M+H]+ |
  | CASMI2022P | 161 | CASMI 2022 positive set used by CSU-MS2, minus 16 spectra whose compounds are in training |
  | GNPS-S | 193 | GNPS set used by SF-Matching |
  | GNPS-M | 194 | GNPS set used by MolDiscovery |
  | EMBL-MCF | 311 | EMBL-MCF used by SF-Matching |
  | MoNA | 342 | MoNA set used by MolDiscovery |

  Counts from the "total" rows of Tables S1-S18. The authors state no spectrum or compound overlap with
  their training set; the check is described only for CASMI2022P (16 removed). The SP sets are subsets of
  the FP sets, so the nine sets are not independent and the "mean over nine" double-counts CASMI 2016/2017.
- **Candidate databases (SI 1.1.2):**
  - "MetaCyc": all MetaCyc v29.0 compounds plus the benchmark's true compounds, filtered to 0.02 Da of the
    precursor mass. Candidate counts per query are not reported. Truth is injected, so coverage is 100%.
  - "Isomer decoys": the truth plus up to 10 PubChem same-formula isomers with MACCS Tanimoto <= 0.75 to the
    truth, also within 0.02 Da. At most 11 candidates. Uniform-random ranking would give top-1 of at least
    1/11 = 9.1% and MRR about H(11)/11 = 0.27 when the full 10 decoys exist. The same MACCS <= 0.75 filter
    defines the training decoys, so MS2MetGAN's round-0 training negatives are drawn from the same
    distribution as these test decoys; the baselines were not trained on it.

## Results

All numbers are top-1 accuracy (the paper's "accuracy"). Baselines were run by the MS2MetGAN authors with
default parameters and released models (SI 1.1.3); their training-set overlap with the test sets was not
controlled. MolDiscovery was excluded (no batch mode).

**Table 1: top-1 against MetaCyc (truth injected, 0.02 Da window).**

| Set | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID | CFM-ID | MetFrag | CMSSP | CSU-MS2 | MS2MetGAN |
|---|---|---|---|---|---|---|---|---|---|
| CASMI2016SP | 90.98 | **99.18** | 54.92 | 59.84 | 69.67 | 42.62 | 88.52 | 26.23 | 81.97 |
| CASMI2017SP | 88.10 | 83.33 | 59.52 | 64.29 | 61.90 | 26.19 | **92.86** | 54.76 | 88.10 |
| CASMI2016FP | 85.04 | **98.16** | 57.22 | 86.88 | 66.40 | 33.86 | 85.04 | 24.41 | 85.56 |
| CASMI2017FP | 67.12 | 61.64 | 51.37 | 30.82 | 42.47 | 17.81 | 75.34 | 30.14 | **82.19** |
| CASMI2022P | 68.94 | 58.39 | 54.04 | **77.64** | 65.84 | 65.22 | 44.72 | 41.61 | 37.89 |
| GNPS-S | 54.92 | 44.04 | 30.57 | 34.72 | 8.29 | 6.74 | 18.65 | 43.01 | **73.06** |
| GNPS-M | 73.20 | **92.27** | 53.61 | 22.68 | 29.90 | 17.01 | 85.57 | 44.33 | 72.16 |
| EMBL-MCF | 53.38 | 20.90 | 20.90 | 50.16 | 8.36 | 2.57 | 11.25 | 22.19 | **93.25** |
| MoNA | 41.23 | 34.21 | 32.46 | 19.88 | 6.73 | 3.80 | 6.73 | 57.02 | **72.81** |
| Mean | 69.21 | 65.79 | 46.07 | 49.66 | 39.95 | 23.98 | 56.52 | 38.19 | **76.33** |

**Table 2: top-1 against isomer decoys (truth + up to 10 PubChem same-formula isomers, MACCS <= 0.75).**

| Set | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID | CFM-ID | MetFrag | CMSSP | CSU-MS2 | MS2MetGAN |
|---|---|---|---|---|---|---|---|---|---|
| CASMI2016SP | 54.92 | **98.36** | 32.79 | 58.20 | 61.48 | 51.64 | 89.34 | 7.38 | 86.07 |
| CASMI2017SP | 57.14 | 80.95 | 30.95 | 69.05 | 45.24 | 30.95 | 59.52 | 16.67 | **90.48** |
| CASMI2016FP | 54.59 | **95.28** | 33.07 | 83.99 | 57.48 | 50.92 | 89.76 | 7.61 | 87.40 |
| CASMI2017FP | 39.73 | 60.27 | 27.40 | 31.51 | 42.47 | 48.63 | 80.14 | 20.55 | **86.30** |
| CASMI2022P | **42.86** | 34.16 | 29.81 | 29.19 | 34.78 | 38.51 | 24.22 | 11.80 | 37.89 |
| GNPS-S | 40.42 | 64.77 | 16.58 | 34.72 | 72.02 | 21.24 | 23.83 | 29.02 | **75.65** |
| GNPS-M | 47.94 | **93.81** | 30.41 | 21.65 | 38.14 | 44.85 | 79.38 | 28.87 | 79.90 |
| EMBL-MCF | 43.41 | 40.84 | 13.18 | 65.60 | 54.02 | 21.54 | 25.08 | 22.19 | **93.25** |
| MoNA | 26.02 | 50.00 | 22.22 | 18.13 | 62.57 | 26.02 | 8.48 | 57.31 | **77.19** |
| Mean | 45.23 | 68.72 | 26.27 | 45.78 | 52.02 | 37.14 | 53.31 | 22.38 | **79.35** |

**Table 3: fraction of the nine sets where MS2MetGAN beats each baseline (top-1).**

| | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID | CFM-ID | MetFrag | CMSSP | CSU-MS2 |
|---|---|---|---|---|---|---|---|---|
| MetaCyc | 66.67 | 55.56 | 88.89 | 77.78 | 88.89 | 88.89 | 55.56 | 88.89 |
| Isomer decoys | 88.89 | 66.67 | 100.00 | 100.00 | 100.00 | 88.89 | 77.78 | 100.00 |

**Top-2 and top-5 (Tables S1-S18; these give the shape of each rank distribution).** Format top-1 / top-2 /
top-5, %.

MetaCyc (S1-S9):

| Tool | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P | GNPS-S | GNPS-M | EMBL-MCF | MoNA |
|---|---|---|---|---|---|---|---|---|---|
| MIDAS | 90.98/95.08/97.54 | 88.10/90.48/95.24 | 85.04/92.13/96.85 | 67.12/71.92/88.36 | 68.94/83.85/93.79 | 54.92/70.47/83.42 | 73.20/86.08/90.72 | 53.38/65.92/78.78 | 41.23/49.71/54.39 |
| SF-Matching | 99.18/99.18/99.18 | 83.33/92.86/100.00 | 98.16/98.43/99.48 | 61.64/75.34/88.36 | 58.39/77.02/93.79 | 44.04/48.19/57.51 | 92.27/93.81/96.39 | 20.90/21.54/24.12 | 34.21/37.72/45.91 |
| MAGMa+ | 54.92/63.11/66.39 | 59.52/71.43/76.19 | 57.22/67.72/74.80 | 51.37/63.01/72.60 | 54.04/69.57/85.09 | 30.57/43.52/55.44 | 53.61/72.68/89.69 | 20.90/30.87/46.95 | 32.46/40.35/50.58 |
| CSI:FingerID | 59.84/59.84/59.84 | 64.29/69.05/76.19 | 86.88/95.28/97.11 | 30.82/40.41/58.22 | 77.64/84.47/89.44 | 34.72/39.38/42.49 | 22.68/34.02/37.63 | 50.16/54.66/58.20 | 19.88/44.74/57.60 |
| CFM-ID | 69.67/81.15/94.26 | 61.90/73.81/88.10 | 66.40/80.31/93.96 | 42.47/61.64/82.88 | 65.84/83.23/93.79 | 8.29/18.13/26.42 | 29.90/38.66/48.97 | 8.36/14.15/23.15 | 6.73/8.48/13.74 |
| MetFrag | 42.62/54.10/64.75 | 26.19/30.95/57.14 | 33.86/45.41/56.17 | 17.81/22.60/37.67 | 65.22/80.75/93.17 | 6.74/7.25/11.40 | 17.01/24.23/37.63 | 2.57/6.43/10.93 | 3.80/5.85/8.48 |
| CMSSP | 88.52/96.72/97.54 | 92.86/92.86/97.62 | 85.04/92.65/97.11 | 75.34/82.19/86.99 | 44.72/60.25/73.29 | 18.65/22.80/27.46 | 85.57/90.21/91.24 | 11.25/21.86/33.76 | 6.73/8.48/10.53 |
| CSU-MS2 | 26.23/42.62/63.11 | 54.76/71.43/88.10 | 24.41/39.11/65.88 | 30.14/51.37/76.71 | 41.61/58.39/81.37 | 43.01/56.99/76.17 | 44.33/62.89/84.02 | 22.19/31.19/55.63 | 57.02/69.01/82.75 |
| MS2MetGAN | 81.97/81.97/81.97 | 88.10/88.10/88.10 | 85.56/85.56/85.56 | 82.19/82.88/82.88 | 37.89/50.93/78.88 | 73.06/73.06/73.06 | 72.16/72.68/74.23 | 93.25/93.25/93.25 | 72.81/73.68/78.07 |

Isomer decoys (S10-S18):

| Tool | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P | GNPS-S | GNPS-M | EMBL-MCF | MoNA |
|---|---|---|---|---|---|---|---|---|---|
| MIDAS | 54.92/68.03/81.97 | 57.14/66.67/80.95 | 54.59/64.83/81.63 | 39.73/51.37/70.55 | 42.86/50.31/67.08 | 40.41/53.37/75.65 | 47.94/58.76/71.65 | 43.41/63.02/84.89 | 26.02/33.04/39.18 |
| SF-Matching | 98.36/98.36/99.18 | 80.95/90.48/97.62 | 95.28/97.64/99.21 | 60.27/68.49/78.77 | 34.16/43.48/58.39 | 64.77/66.32/70.98 | 93.81/95.36/96.39 | 40.84/41.80/44.37 | 50.00/53.22/59.94 |
| MAGMa+ | 32.79/44.26/54.92 | 30.95/40.48/54.76 | 33.07/45.14/61.15 | 27.40/35.62/54.79 | 29.81/37.27/53.42 | 16.58/22.28/34.72 | 30.41/41.75/54.12 | 13.18/20.90/36.01 | 22.22/26.61/32.16 |
| CSI:FingerID | 58.20/59.02/59.02 | 69.05/69.05/69.05 | 83.99/87.40/88.98 | 31.51/34.25/36.99 | 29.19/36.65/45.34 | 34.72/35.75/39.38 | 21.65/22.68/23.71 | 65.59/69.45/72.35 | 18.13/31.87/39.47 |
| CFM-ID | 61.48/69.67/85.25 | 45.24/61.90/69.05 | 57.48/66.14/80.05 | 42.47/56.16/66.44 | 34.78/43.48/54.04 | 72.02/84.97/95.34 | 38.14/48.45/69.07 | 54.02/71.70/91.96 | 62.57/68.42/80.41 |
| MetFrag | 51.64/62.30/73.77 | 30.95/30.95/42.86 | 50.92/63.78/80.84 | 48.63/59.59/79.45 | 38.51/51.55/69.57 | 21.24/24.35/26.94 | 44.85/56.70/76.29 | 21.54/25.08/34.08 | 26.02/33.33/42.69 |
| CMSSP | 89.34/95.08/96.72 | 59.52/95.24/100.00 | 89.76/94.49/97.38 | 80.14/84.25/92.47 | 24.22/40.99/54.66 | 23.83/37.31/55.96 | 79.38/84.54/85.57 | 25.08/37.62/64.31 | 8.48/11.11/12.87 |
| CSU-MS2 | 7.38/18.03/31.97 | 16.67/21.43/50.00 | 7.61/13.12/29.13 | 20.55/25.34/43.84 | 11.80/16.15/36.02 | 29.02/47.15/78.24 | 28.87/37.11/53.61 | 22.19/38.91/66.88 | 57.31/68.42/78.95 |
| MS2MetGAN | 86.07/86.89/90.16 | 90.48/92.86/92.86 | 87.40/87.66/89.76 | 86.30/87.67/87.67 | 37.89/45.96/59.01 | 75.65/79.79/84.97 | 79.90/80.93/87.11 | 93.25/94.21/94.86 | 77.19/79.82/86.84 |

**MRR bounds on CASMI2022P (derived by us from the S-table rank counts).** The tables give counts at ranks
1-5 and a pooled "rank >= 6" count, so MRR is bounded: lower bound counts ranks >= 6 as 0, upper bound as
1/6. CASMI2022P is the set nearest to ours (recent, mixed NP-like compounds).

| Tool | MetaCyc MRR | Isomer-decoy MRR (<= 11 candidates) |
|---|---|---|
| CSI:FingerID | 0.825-0.842 | 0.352-0.443 |
| MIDAS | 0.793-0.804 | 0.509-0.564 |
| CFM-ID | 0.773-0.784 | 0.419-0.496 |
| MetFrag | 0.766-0.778 | 0.501-0.551 |
| SF-Matching | 0.727-0.737 | 0.430-0.499 |
| MAGMa+ | 0.663-0.688 | 0.379-0.456 |
| CMSSP | 0.560-0.605 | 0.365-0.441 |
| CSU-MS2 | 0.562-0.593 | 0.193-0.300 |
| MS2MetGAN | 0.522-0.558 | 0.455-0.524 |

Reading: on CASMI2022P every tool loses a lot moving from the mass window over MetaCyc to <= 10 dissimilar
same-formula isomers. CSI:FingerID goes 77.64 → 29.19 top-1. The fragmentation-explanation tools (MIDAS,
MetFrag) hold up best on isomers. CSU-MS2 on isomers is near the uniform-random MRR of about 0.27.

**Tables 4-5: top-1 per adversarial round (GAN-0 = PubChem-isomer negatives only; GAN-9 = MS2MetGAN).**

MetaCyc (Table 4):

| Set | GAN-0 | GAN-1 | GAN-2 | GAN-3 | GAN-4 | GAN-5 | GAN-6 | GAN-7 | GAN-8 | GAN-9 |
|---|---|---|---|---|---|---|---|---|---|---|
| CASMI2016SP | 80.33 | 49.18 | 65.57 | 61.48 | 67.21 | 74.59 | 74.59 | 81.15 | 74.59 | 81.97 |
| CASMI2017SP | 52.38 | 33.33 | 61.90 | 61.90 | 57.14 | 83.33 | 69.05 | 88.10 | 80.95 | 88.10 |
| CASMI2016FP | 91.08 | 43.04 | 72.97 | 65.35 | 72.44 | 80.84 | 82.15 | 85.83 | 81.89 | 85.56 |
| CASMI2017FP | 100.00 | 52.74 | 72.60 | 69.18 | 67.12 | 73.29 | 76.03 | 81.51 | 80.14 | 82.19 |
| CASMI2022P | 33.54 | 47.83 | 33.54 | 35.40 | 34.78 | 42.24 | 34.78 | 37.27 | 36.02 | 37.89 |
| GNPS-S | 98.96 | 43.01 | 67.36 | 55.44 | 62.18 | 61.66 | 63.73 | 72.02 | 65.80 | 73.06 |
| GNPS-M | 96.91 | 62.37 | 74.23 | 34.54 | 69.59 | 65.98 | 75.26 | 74.74 | 75.26 | 72.16 |
| EMBL-MCF | 7.07 | 4.82 | 35.37 | 35.37 | 64.63 | 86.17 | 89.39 | 89.39 | 88.42 | 93.25 |
| MoNA | 64.91 | 39.47 | 48.25 | 18.42 | 57.89 | 68.42 | 71.05 | 74.56 | 66.67 | 72.81 |
| Mean | 69.46 | 41.75 | 59.09 | 48.56 | 61.44 | 70.72 | 70.67 | 76.06 | 72.19 | 76.33 |
| SD | 0.3286 | 0.1613 | 0.1603 | 0.1786 | 0.1121 | 0.1343 | 0.1536 | 0.1581 | 0.1538 | 0.1618 |

Isomer decoys (Table 5):

| Set | GAN-0 | GAN-1 | GAN-2 | GAN-3 | GAN-4 | GAN-5 | GAN-6 | GAN-7 | GAN-8 | GAN-9 |
|---|---|---|---|---|---|---|---|---|---|---|
| CASMI2016SP | 89.34 | 55.74 | 57.38 | 68.85 | 77.05 | 78.69 | 93.44 | 86.07 | 84.43 | 86.07 |
| CASMI2017SP | 76.19 | 16.67 | 19.05 | 64.29 | 59.52 | 83.33 | 95.24 | 92.86 | 85.71 | 90.48 |
| CASMI2016FP | 92.91 | 60.10 | 62.99 | 67.19 | 78.74 | 81.89 | 82.15 | 88.19 | 87.40 | 87.40 |
| CASMI2017FP | 100.00 | 45.21 | 45.89 | 72.60 | 76.71 | 78.08 | 92.47 | 85.62 | 88.36 | 86.30 |
| CASMI2022P | 19.88 | 34.16 | 22.36 | 27.33 | 32.30 | 31.06 | 36.02 | 39.13 | 37.27 | 37.89 |
| GNPS-S | 82.90 | 37.82 | 39.90 | 52.85 | 63.73 | 61.14 | 74.09 | 73.58 | 77.20 | 75.65 |
| GNPS-M | 91.75 | 65.46 | 64.43 | 73.71 | 82.47 | 75.77 | 89.18 | 83.51 | 85.57 | 79.90 |
| EMBL-MCF | 17.04 | 7.40 | 9.00 | 17.36 | 47.27 | 58.52 | 55.31 | 86.50 | 90.03 | 93.25 |
| MoNA | 66.67 | 45.61 | 42.98 | 50.88 | 64.04 | 71.05 | 71.05 | 78.07 | 75.44 | 77.19 |
| Mean | 70.74 | 40.91 | 40.44 | 55.01 | 64.65 | 68.84 | 76.55 | 79.28 | 79.05 | 79.35 |
| SD | 0.3122 | 0.1936 | 0.1994 | 0.2028 | 0.1655 | 0.1662 | 0.2003 | 0.1607 | 0.1641 | 0.1663 |

Full rank distributions for GAN-0..GAN-8 are Tables S19-S36 in the full text.

**MassSpecGym / inverse SOTA comparability.** None. No MassSpecGym, no MCES split, no comparison with
MIST, JESTR, MVP, FLARE, ICEBERG or GLACIER. The protocol (truth-injected MetaCyc mass window; <= 10
dissimilar isomers; top-1) does not map onto MassSpecGym's 256-candidate retrieval.

**Inference cost.** Not quantified. Every query spectrum and every candidate needs its own encoder
fine-tuning pass (Sec. 3 calls this the main limitation); MetaCyc latents are released precomputed.

## Limitations and caveats

Author concessions:
- Per-item encoder fine-tuning is expensive (Sec. 3).
- CASMI2022P is poor (37.89% under both databases), attributed to fragmentation patterns unlike the
  training data (Sec. 3).
- GAN-0 is unbalanced: 100% on CASMI2017FP but 7.07% (MetaCyc) / 17.04% (isomers) on EMBL-MCF.

Our doubts:
1. **Rank distribution signature.** MS2MetGAN's truth is almost always either rank 1 or rank >= 6
   (e.g. EMBL-MCF MetaCyc: 290 at rank 1, 0 at ranks 2-5, 21 at >= 6; CASMI2016SP top-1 = top-5 = 81.97).
   No other tool shows this. Plausible causes: score saturation from a 99%-accuracy classifier with a ReLU
   output (many candidates at exactly 0, ties broken in some unstated way), or near-memorisation of
   training compounds. Either way the scores are not graded likelihoods; MRR and top-k beyond 1 add
   little, and calibration for fusion would be poor.
2. **Overlap control is thin.** Only CASMI2022P reports removed overlap (16 spectra). MoNA aggregates
   GNPS and MassBank records (and, to our knowledge, CASMI challenge spectra; not checked against this
   paper's export); the "MoNA" and GNPS test sets come from libraries that overlap MoNA's contents. The statement "no spectra and compounds overlap" is not backed by a described procedure
   (InChIKey-14? full InChIKey? SMILES?). The pattern "very high on old public sets, 38% on the newest
   set (CASMI2022P), which was the only one explicitly deduplicated" is consistent with leakage, though not
   proof of it.
3. **Train/test decoy distribution matched for MS2MetGAN only.** Its round-0 negatives use the same PubChem
   + MACCS <= 0.75 rule as the isomer-decoy test set. Baselines never saw that distribution.
4. **Baselines are not reproduced faithfully.** Default parameters, uncontrolled training overlap in both
   directions (SF-Matching's 99% on CASMI2016SP, CMSSP's 93% on CASMI2017SP, CSI:FingerID's training set
   containing many public library compounds). CSU-MS2 is run with released checkpoints whose CE-band
   blending needs a CE input that these benchmarks may not supply in the expected form; its near-chance
   isomer results may partly reflect misuse. CSI:FingerID is run on [M+H]+ with a single database and no
   formula pre-filter control described.
5. **Model selection.** The number of rounds and the choice of GAN-9 have no stated validation criterion.
   Round-to-round swings of 20-50 points on single sets (EMBL-MCF, CASMI2017SP) are much larger than the
   final margin over baselines on several sets.
6. **Small and correlated tests.** 42-381 spectra per set; SP subsets of FP; no confidence intervals; one
   run.
7. **Off-manifold negatives.** Generated latents need not correspond to any molecule with the query's
   formula. The discriminator can separate them by encoder-vs-generator artefacts rather than by
   spectrum-structure compatibility. The paper has no analysis of what the generated decoys decode to.
8. **Several architecture details are missing or garbled** (latent projection dims, discriminator
   tokenisation, losses, normalisation), so the method is not reproducible from the text.

## Relevance to CASMI

Answers to the brief's questions:
- **Loss and negatives:** binary true/decoy classification (loss unnamed) on concatenated latents.
  Negatives: one PubChem same-formula isomer with MACCS <= 0.75 per spectrum (round 0), then generator-made
  latents (rounds 1-9). No near-isomers (MACCS > 0.75) are ever used as negatives; they are explicitly
  excluded.
- **What part of the spectrum is read:** all peaks to m/z 1500, linear intensity, 0.2 Da bins after
  pairwise summing; no cap, no transform. Training spectra merge all CEs/instruments by peak-list
  concatenation; test spectra are single.
- **Instrument/CE conditioning:** none. Precursor only gates the candidate window.
- **Protocol vs MIST/JESTR/MVP/FLARE on MassSpecGym:** not comparable; no MassSpecGym numbers.

What it bears on for us:
- **Third-party evidence that mass-window results overstate same-formula discrimination.** On CASMI2022P
  every tool loses 20-50 top-1 points going from MetaCyc to <= 10 MACCS-dissimilar same-formula isomers
  (CSI:FingerID 77.64 → 29.19; CMSSP 44.72 → 24.22). These isomers are easier than our generated
  near-isomers (MACCS <= 0.75 by construction). This supports our framing that the scorer must be trained
  and evaluated on the rival distribution it meets at serving, and that a fingerprint-only inverse score is
  weak against isomers.
- **Fragment-explanation scoring is the most robust on isomers here.** MIDAS (bond-disconnection tree,
  no ML) and MetFrag have the best isomer MRR on CASMI2022P (0.51-0.56 and 0.50-0.55). This is consistent
  with our forward model F carrying the isomer signal. It does not show that learned forward models are
  worse; CFM-ID 4 sits at 0.42-0.50. Extrapolation: a forward likelihood that reads all peaks should stay
  ahead of contrastive embeddings on same-formula lists.
- **CSU-MS2's independent isomer result is near chance** (CASMI sets 7-21% top-1 on <= 11 candidates).
  Caveats in doubt 4 apply, but this lowers our prior that contrastive spectrum-structure embeddings
  trained on mass-matched negatives separate isomers. Already recorded in csu-ms2.md.
- **Adversarial negatives: the idea worth keeping, not the implementation.** Their gain (GAN-0 → GAN-9,
  roughly +7-9 mean points, with large per-set swings and unclear selection) is weak evidence that harder
  negatives help a binary pair classifier. For us the better version is concrete, on-manifold hard
  negatives: real or generated same-formula near-isomers (our structural edits), mined by the current
  scorer's own confusions, scored through the same forward/inverse path used at serving. That is the
  serving rival distribution, which latent-space fakes are not. Our gap "no scorer is trained against the
  rivals it meets at serving" is exactly what this paper tries to fix, but with fakes in a latent space no
  candidate occupies.
- **Do not adopt:** per-item encoder fine-tuning (cost scales with candidates, and it gives no grounding
  in fragments); linear-intensity coarse binning; merging multi-CE spectra by concatenation for training
  but not test.
- **What we could do better:** graded scores (likelihood or listwise softmax over the same-formula list)
  instead of a saturating binary classifier, so MRR@25 benefits from ranks 2-25; candidate-conditioned
  hard negatives at MACCS/Tanimoto > 0.75, which this paper excludes and which are where our .54 loss
  sits.
