# MSNovelist: de novo structure generation from mass spectra

| | |
|---|---|
| Authors, venue, year | Michael A. Stravs, Kai Dührkop, Sebastian Böcker, Nicola Zamboni (ETH Zürich; FSU Jena); Nature Methods 19(7):865-870, 2022 (published 30 May 2022); open access CC BY 4.0 |
| Links | DOI 10.1038/s41592-022-01486-3; PMC9262714; code https://github.com/meowcat/MSNovelist (AGPL-3.0; Docker image stravsm/msnovelist); data/scripts Zenodo 10.5281/zenodo.5705830 |
| Full text | [full/msnovelist.md](full/msnovelist.md) (main text plus Supplementary Tables 1-4 transcribed from the SI spreadsheet) |
| Task | de novo generation (fingerprint-to-structure, generate-then-rerank) |
| Input → output | MS/MS spectrum → SIRIUS molecular formula + CSI:FingerID predicted fingerprint (3,609 bits) → formula-constrained LSTM beam search (k=128) → candidates reranked by modified Platt score against the predicted fingerprint |

## Claim in one paragraph

MSNovelist swaps CSI:FingerID's database lookup for a generator. SIRIUS predicts the formula and CSI:FingerID predicts a probabilistic fingerprint. An encoder-decoder LSTM, trained only on structures (fingerprints simulated with realistic noise, no spectra needed), then writes SMILES for that fingerprint under the formula constraint. The 128 beam-search outputs are deduplicated and reranked by the CSI:FingerID modified Platt (ModPlatt) score. On 3,863 GNPS spectra it ranks the correct structure first for 25% and retrieves it anywhere for 45%. CSI:FingerID searching PubChem ranks it first for 39%, which is effectively MSNovelist's ceiling because both use the same fingerprint. On CASMI 2016 (127 positive spectra) the figures are 26% top-1 and 57% retrieved. A "naive" generator that sees only the formula, reranked by ModPlatt, already gets 17% top-1 on GNPS. Much of the performance therefore comes from formula-constrained isomer sampling plus a good scorer (main text; Supplementary Tables 1-4).

## Method

- Two stages (Overview, Methods). (1) SIRIUS 4.4.29 predicts the formula x^M, which the user may override with a known formula, and CSI:FingerID predicts the fingerprint x^F (3,609 bits, values 0-1). (2) An RNN generates SMILES conditioned on (x^F, x^M).
- Encoder: BatchNorm, then Dense 512 ReLU, then Dense 256 ReLU on concat(x^F, x^M), giving latent z. A linear layer maps z to the initial states of a 3-layer LSTM decoder with 256 units per layer. Input fingerprints are rounded to 0/1 for both training and inference, because this retrieved better than probabilistic input (Methods "Input processing").
- Formula/grammar hinting (the key trick, Methods "Data augmentation"). At every step the decoder input gets a vector v_i: the remaining atom count per element (C, F, I, Cl, N, O, P, Br, S, H), starting from x^M and decremented by a fixed token-to-element matrix M, plus the number of open parentheses. So v_i = v_{i-1} - M x_i and v_0 = concat(x^M, 0). Termination coincides with |v| = 0 in training. Hydrogens are implicit in SMILES. A separate 2-layer, 32-unit LSTM ("Hcount") predicts per-token "hydrogen equivalents". It is trained only so that their sum matches the molecule's total H (loss (sum yhat^H - y^H_tot)^2) and gets no gradient from the main model. Decoder input = BatchNorm(concat(token, v_i, z)).
- Tokenization: aromatic canonical CDK SMILES without stereo. Br and Cl become single characters, bracket atoms are single tokens, and the 36 tokens seen more than 100 times are kept. Maximum length 128.
- Training data: structures only. Fingerprints are simulated on the fly from true structural fingerprints by sampling, per bit, from real cross-validated CSI:FingerID predictions (CV-spec-FP) of other molecules with the same true bit value, plus uniform jitter (Supplementary Algorithm 1). Teacher forcing, categorical cross-entropy, Adam lr 1e-3, 30 epochs, weights from epoch 20 used. About 45 min per epoch on one GTX 1080 / 1080 Ti.
- Decoding: beam search with k=128 (Supplementary Algorithm 2). Outputs are validated with RDKit, deduplicated and reranked by ModPlatt. ModPlatt sums over the 3,609 bits: 0.75 log x_i (+0.25 log(1-a_i) if x_i >= 0.5 and the candidate bit = 1); 0.75 log(1-x_i) (+0.25 log(1-b_i) if x_i < 0.5 and the candidate bit = 0). Here a_i and b_i are per-bit CSI:FingerID sensitivity and specificity (Methods). The "RNN score" (sum of token log-probabilities) is the alternative ranking.
- Naive baseline: the same model without the fingerprint input (formula only), also reranked by ModPlatt.
- Regularized variants (KL-VAE, MMD-VAE, and an auxiliary task reconstructing the true fingerprint) all did worse than the plain model (Methods).
- Runtime (Code availability): under 5 min per spectrum including SIRIUS. The 550-spectrum bryophyte set took 1 h on a 10-core workstation.

## Data

- Generator training set: 1,232,184 molecules (1,048,512 distinct InChIKey2D) from **HMDB 4.0**, COCONUT and DSSTox. Filters: RDKit-parsable, SMILES <= 127 characters, no dots, MW <= 1,000, uncharged, <= 7 rings, elements C H N O P S Br Cl I F only. Ten structure-disjoint folds (Methods).
- **Forbidden-data flag: HMDB is in the generator training set.** The published weights and the SIRIUS 6-integrated retrained model are unusable for us as-is. The repo README (checked 2026-10-09) says the repo now mirrors the SIRIUS 6 backend, was retrained on SIRIUS 6 fingerprint data, and "cannot [be used] directly" without the matching fingerprint predictor.
- Fingerprint-simulation and evaluation data: 14,047 CV-spec-FP covering the openly available CANOPUS evaluation data, the GNPS set and the CASMI set. These are cross-validated (tenfold, structure-disjoint) CSI:FingerID predictions. Every structure in the CV-spec-FP set was removed from the generator training set. All CASMI structures sit in a single fold, so the corresponding model never saw them.
- The paper does not state CSI:FingerID's own training libraries. The Spec2Mol paper (Sec. "Comparative evaluation") reports that CSI:FingerID was trained on NIST v17. In the bryophyte case study the authors also searched the NIST 20 library by hand (Methods). NIST is not used to train the generator.
- Test sets: GNPS (3,863 spectra, as in Dührkop et al.); GNPS-OK (1,507 spectra where CSI:FingerID database search ranks the truth first); CASMI 2016 positive mode (127 spectra); CASMI-OK (47 spectra correctly identified by database search). Supplementary Fig. 3 calls this set "CASMI-top1" with n = 43, an unexplained inconsistency.
- Application: MetaboLights MTBLS709 bryophytes. Of 576 spectra with m/z < 500, 224 had a high-confidence SIRIUS/ZODIAC formula.

## Results

Conditioning. Top-128 beam search, invalid and duplicate outputs removed, then ranked by ModPlatt unless noted. The paper does not say explicitly whether the true or SIRIUS-predicted formula was fed in the GNPS/CASMI benchmarks. The inputs are cross-validated CSI:FingerID fingerprints computed for the correct structure's formula, and "% correct MF" is measured against the true formula, so read these as effectively formula-known (my inference). "Database search" = CSI:FingerID/SIRIUS on PubChem. It always contains the truth ("% found" = 100%) and is not structure-disjoint in the way the generator is. Similarity = Tanimoto, on the 8,925-bit CDK/SIRIUS fingerprint, between the top-ranked *incorrect* candidate and the truth. Values below are percentages and medians from Supplementary Tables 1-4.

GNPS, n = 3,863 (Supplementary Table 1; main text: 25% top-1, 45% retrieved, DB 39% top-1):

| Method | % found | top-1 | top-5 | top-10 | ModPlatt median | similarity median |
|---|---|---|---|---|---|---|
| Database search (CSI:FingerID, PubChem) | 100 | 39.06 | 66.92 | 73.85 | -5883 | 0.8369 |
| MSNovelist top-128, ModPlatt rank | 44.73 | 24.85 | 38.18 | 40.82 | -5886 | 0.7965 |
| MSNovelist top-128, RNN-score rank | 44.73 | 18.74 | 30.31 | 34.58 | -5909 | 0.7368 |
| MSNovelist, no Hcount (ModPlatt) | 44.08 | 25.39 | 38.67 | 41.13 | -5886 | 0.7996 |
| MSNovelist, no MF/Hcount hinting (ModPlatt) | 42.69 | 25.42 | 38.57 | 40.87 | -5889 | 0.7913 |
| MSNovelist top-16 beam (ModPlatt) | 33.42 | 23.12 | 32.41 | 33.32 | -5893 | 0.7776 |
| Naive (formula only) top-128 (ModPlatt) | 31.35 | 17.09 | 25.60 | 27.91 | -5923 | 0.6958 |
| Naive top-128, RNN-score rank | 31.35 | 5.13 | 11.91 | 16.13 | -6066 | 0.464 |
| Best from training set | 0 | - | - | - | -5931 | 0.7397 |
| Random from training set | 0 | - | - | - | -6081 | 0.4548 |

"% found" comes from the raw-score rows, because retrieval does not depend on ranking. The main text reports the best-incorrect similarities as 0.80 (MSNovelist), 0.84 (DB) and 0.76 (best training set), while the table gives 0.7397 for the training set. The 99.5% figure for instances "with valid structures with the correct molecular formula" corresponds to "correct MF # >0" = 0.9943 (Supplementary Table 1). Mean valid SMILES per instance is 75.2%. Mean correct-MF share of the 128 outputs is 57.2%.

CASMI 2016 positive, n = 127 (Supplementary Table 3; main text: 57% retrieved, 26% top-1; naive 52% / 24%):

| Method | % found | top-1 | top-5 | top-10 | similarity median |
|---|---|---|---|---|---|
| Database search | 100 | 37.01 | 65.35 | 77.95 | 0.8132 |
| MSNovelist top-128 (ModPlatt) | 57.48 | 25.98 | 44.88 | 50.39 | 0.7681 |
| MSNovelist top-128 (RNN score) | 57.48 | 22.05 | 38.58 | 45.67 | 0.6944 |
| MSNovelist top-16 (ModPlatt) | 43.31 | 25.98 | 40.94 | 42.52 | 0.726 |
| Naive top-128 (ModPlatt) | 49.61 | 24.41 | 40.16 | 41.73 | 0.6884 |
| Naive, no Hcount (ModPlatt) | 51.97 | 26.77 | 42.52 | 46.46 | 0.6794 |

The main-text "52%" naive retrieval matches the no-Hcount naive row rather than the default naive row (49.61%).

Subsets where database search ranks the truth first (Supplementary Tables 2 and 4). These are an upper-bound setting: the fingerprint is good enough to identify the molecule.

| Subset | Method | % found | top-1 | top-5 | top-10 |
|---|---|---|---|---|---|
| GNPS-OK (n = 1,507) | MSNovelist (ModPlatt) | 68.46 | 61.10 | 66.93 | 67.66 |
| GNPS-OK | MSNovelist (RNN score) | 68.46 | 39.17 | 54.34 | 59.18 |
| GNPS-OK | Naive (ModPlatt) | 37.38 | 35.39 | 37.24 | 37.38 |
| CASMI-OK (n = 47) | MSNovelist (ModPlatt) | 74.47 | 63.83 | 72.34 | 74.47 |
| CASMI-OK | Naive (ModPlatt) | 55.32 | 51.06 | 55.32 | 55.32 |

Other findings:
- ModPlatt of the best generated candidate (median -5,886) roughly equals the best database compound (-5,883) and beats the best training-set compound (-5,928) (GNPS, Sec. "Extrapolation"). The generator finds structures that fit the fingerprint as well as anything in PubChem, so scoring, not generation, is the bottleneck.
- Hinting ablation (Supplementary Tables 1-4, Supplementary Figs. 4-5). Formula hinting plus Hcount raises the share of outputs with the correct formula from 20.0% to 57.2% (GNPS, raw rows) and lowers validity from 85.3% to 75.2%. After ModPlatt reranking, top-1 is essentially unchanged (24.85 vs 25.42). Without any hinting, the naive model produces about 0% correct-formula outputs.
- A 16-wide beam already beats the 128-wide naive generator on every metric except CASMI overall retrieval (Sec. "Extrapolation").
- Bryophytes (Fig. 3; Supplementary Table 5). For 169 of 224 spectra (75%) the best de novo candidate had a higher ModPlatt score than the best database candidate. In 27 cases both approaches gave the same structure. Of the seven spectra with the largest margin (ModPlatt difference > 50), manual interpretation judged MSNovelist better in four and equal in one. There is no ground truth.

Reported by other papers in this library (labelled, not MSNovelist's own numbers): DiffMS reports a re-implemented MIST + MSNovelist at 5.40% top-1 / 11.04% top-10 on NPLIB1 and 0.00% on MassSpecGym, with a true formula and beam 100 (see [diffms.md](diffms.md)).

## Limitations and caveats

- Ceiling set by CSI:FingerID: MSNovelist cannot beat database search on known molecules with the same fingerprint (39% vs 25% top-1 on GNPS). Its value is for molecules absent from the databases, and the paper has no ground-truth evaluation on such molecules. The bryophyte study is judged only by score margins and manual spectrum interpretation.
- The naive formula-only generator recovers much of the performance (17% vs 25% top-1 on GNPS; 24% vs 26% on CASMI). The authors concede that the CASMI structures are "likely very similar to training set data" and that the chemical space covered by the model is "comparably well confined". Expect weak extrapolation to truly novel scaffolds.
- The generator training set contains HMDB, which is forbidden for us. Training structures are removed only by exact InChIKey2D match to the evaluation set, so near-duplicates remain.
- Formula provenance in the benchmarks is not stated explicitly. SIRIUS formula error is under 10% below m/z 300 but over 50% up to m/z 800 for single spectra (Discussion).
- Positive mode only. At least three fragment peaks are needed.
- The released code depends on an old SIRIUS 4.4.29 web service that "is not running anymore" (README). The current model lives inside SIRIUS 6, which requires an online CSI:FingerID backend.
- Small text and table inconsistencies (CASMI-OK n = 47 vs 43; training-set similarity 0.76 vs 0.7397; naive CASMI retrieval 52% vs 49.61%) suggest the main-text numbers were taken from slightly different runs. Prefer the supplementary tables.

## Relevance to CASMI

- Mapping: this is almost exactly our setting. The formula is known, we already have a fingerprint-style inverse model and a reranker, and we want extra candidates to merge into the pool. MSNovelist's own pipeline is "generate isomers of the known formula, then rescore with the inverse-model fingerprint likelihood", which is what our forward and inverse scorers would do with generated candidates.
- What it predicts for us. Formula-constrained generation plus fingerprint rescoring recovers the truth in roughly 45-57% of cases within 128 beams, with about 25% top-1. That is below database search when the truth is in the database (39% top-1, 74-78% top-10). For our NP queries most truths are probably in PubChem/COCONUT, so generated candidates mainly help on queries where retrieval misses. They must be reranked by the same scorer as retrieved candidates, and naive merging would dilute MRR. The GNPS-OK numbers (61% top-1 when the fingerprint is good) suggest generation helps most where our fingerprint is confident but the truth is missing from our database.
- Adoptable components:
  - The formula/grammar countdown vector and Hcount LSTM. Note that after reranking they mainly improve validity and correct-formula yield, not top-1.
  - Fingerprint-noise simulation from cross-validated predictions, which lets you train on millions of structures without spectra. We can do this with our own inverse model's out-of-fold predictions and an allowed corpus (COCONUT, PubChem, DSSTox; no HMDB).
  - ModPlatt-style per-bit calibrated log-likelihood scoring. We likely already have an equivalent.
- The "naive generation + strong scorer" result is a cheap baseline worth trying first. Sample many formula-matched isomers near retrieved candidates and let our scorer pick. Seed or scaffold conditioning around our top-20 retrieved candidates (median nearest Tanimoto 0.64) is a natural upgrade MSNovelist does not have.
- Compute: the 3x256 LSTM is tiny. Beam 128 per spectrum is cheap on a T4 in fp16, and decoding batches across queries (Methods "Prediction"). The paper's under-5-min-per-spectrum figure is dominated by SIRIUS fragmentation trees, which we would not run.
- Checkpoints and licence: AGPL-3.0 code. The weights are HMDB-trained and tied to SIRIUS fingerprints, so they are unusable. We would need to retrain the architecture on allowed data with our own fingerprint definition. The repo's *mist* branch has partial work on Morgan-4096 inputs.
