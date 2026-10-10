# MassGenie: A Transformer-Based Deep Learning Method for Identifying Small Molecules from Their Mass Spectra

| | |
|---|---|
| Authors, venue, year | Aditya Divyakant Shrivastava, Neil Swainston, Soumitra Samanta, Ivayla Roberts, Marina Wright Muelas, Douglas B. Kell (University of Liverpool); Biomolecules 11(12):1793, 2021 (published 30 Nov 2021); open access CC BY. Preprint bioRxiv 10.1101/2021.06.25.449969 (26 June 2021) |
| Links | DOI 10.3390/biom11121793; PMC8699281; FragGenie in silico fragmenter https://github.com/neilswainston/FragGenie (MIT). MassGenie model code: "will be made available in due course" (Results). No public repository found (GitHub search, 2026-10-09) |
| Full text | [full/massgenie.md](full/massgenie.md) |
| Task | de novo generation (peak list to SMILES translation), trained almost entirely on simulated spectra |
| Input → output | List of up to 100 high-resolution peak m/z values (no intensities; positive ESI, m/z <= 500, protonated molecular ion included) → repeated sampled SMILES (100-300 runs), filtered to the known formula and deduplicated. Optional VAE-Sim local search around the top hit |

## Claim in one paragraph

MassGenie treats spectrum-to-structure as translation. A standard 12+12-layer transformer (d_model 1024, 16 heads, FFN 4096, about 400M parameters) maps a sorted list of binned fragment m/z values (0.01 resolution, no intensities) to SMILES. It is trained on about 21M (peak list, SMILES) pairs, where the peaks are generated in silico by FragGenie, a tuned MetFrag-style bond-breaking fragmenter, for about 7.9M drug-like, natural-product and ZINC molecules. On a single-blind test of 1,350 *FragGenie-simulated* spectra, 82.7% of molecules are recovered exactly (best of the prediction set). On 93 filtered CASMI 2017 category-2 challenges, the formula-filtered, unranked prediction set contains the exact structure for 49 (53%). The authors call it a "Las Vegas" algorithm: it either finds the answer or offers nothing useful.

## Method

- Training data generation (Sec. 2.2). FragGenie (CDK-based) breaks single, non-aromatic bonds recursively to depth 3 and applies only the protonated adduct, giving theoretical fragment m/z lists with no intensities. Each molecule yields three samples, one per fragmentation depth (1, 2, 3). This is an augmentation intended to mimic intensity ordering, since the first-step peaks are treated as the most intense. Samples with more than 100 peaks are dropped, leaving about 21M samples.
- Input representation (Sec. 2.2). Peaks are capped at m/z 500, multiplied by 100 and used as integer bin indices (0-50,000; 0.01 resolution), sorted ascending, with at most 100 peaks. The authors assume a precision of at least 5 ppm and at least 10 peaks. The protonated molecular ion is assumed present. There are no intensities.
- Output: atom-level SMILES tokens (vocabulary 69 including 4 special tokens). Canonical SMILES, so no stereochemistry. Training used SMILES augmented "in triplicate" (Sec. 2.1).
- Model (Sec. 2.3): vanilla transformer encoder-decoder in PyTorch. 12 encoder and 12 decoder layers, d = 1024, 16 heads, FFN 4096, dropout 0.2, about 400M parameters.
- Training (Sec. 2.4): Adam (beta1 0.9, beta2 0.98, eps 1e-9), 8,000 warmup steps, batch 896. About 19 h on an 8x A100 DGX. 100,000 samples held out for validation.
- Fine-tuning on GNPS (Sec. 2.1): 201,858 positive-mode GNPS library molecules after filtering (m/z <= 500, SMILES <= 99 characters, <= 100 peaks), with 10,000 held out. The paper describes this data "for fine tuning", and the Fig. 3 caption says the model was "trained and fine-tuned". The results section never says which reported numbers use the fine-tuned model.
- Inference, "transformer search" (Sec. 2.5):
  - Simulated spectra: run the model 100 times, deduplicate, optionally filter to the known formula, and optionally "round-trip" each candidate through FragGenie and rank by peak-list similarity to the query.
  - Experimental spectra: for k = 1 .. n (n = number of peaks), take the top-k most intense peaks, sort by m/z, sample 300 times, and keep outputs with the correct formula, which is known from the molecular ion. The candidate set is the union over all k.
  - CASMI: the same top-K loop with 100 samples per K.
  - Experimental top candidates are the most frequently proposed canonical structure (Sec. 3, Table 2).
- VAE-Sim local search (Sec. 2.5): sample 10,000 points in an annulus around the top-1 prediction's position in a 100-dimensional VAE latent space, over 50 radii (step 1e-2), giving 500,000 samples. About 0.1% are valid, which takes about 4 min. Keep molecules with the correct mass. This is used when predictions have the wrong mass, or to add candidates.
- Similarity (Sec. 3): "TYPICAL" similarity, the maximum Jaccard over six RDKit fingerprints (RDKit, atom pair, topological torsion, MACCS, Morgan, Pattern), "almost invariably" Pattern. For CASMI they used RDKit `RDKFingerprint` Tanimoto (Sec. 2.6).

## Data

- Structures (Sec. 2.1, Table 1). "ZINC 6M" mixes 1,381 marketed drugs, 158,809 natural products (cited to O'Hagan & Kell, ref. 86; the underlying NP database is not named in this paper), 1,112 Recon2 human metabolites, 150 fluorophores and two ZINC15 subsets. After canonicalization this gives about 4.77M unique SMILES. "ZINC 56M" contributes about 3.2M sampled from ZINC15 "2D-clean-druglike-annotated". Combined: about 7.9M SMILES with protonated m/z <= 500.
- Table 1 (counts as printed): original SMILES 1,112 / 158,809 / 1,381 / 143 / 249,455 / 6,202,415, total 6,613,315; canonical 1,056 / 148,971 / 1,357 / 115 / 247,804 / 4,425,891, total 4,825,194 (4,774,258 unique). The text says 2,494,455 for ZINC15-subset1 and 150 fluorophores, while the table says 249,455 and 143. These are internal inconsistencies.
- Experimental: the GNPS library for fine-tuning (above); in-house Orbitrap spectra of 16 standards and serum metabolites (Table 2); CASMI 2017 category 2.
- Forbidden-data check: NIST, HMDB, NPAtlas and NPASS are not named as training sources. **Unverified:** the source of the 158,809 natural products (ref. 86) is not stated here and should be checked against NPAtlas/NPASS before any reuse of these structures. FragGenie's tuning used MoNA spectra (allowed).
- No deduplication of CASMI 2017 or experimental-test structures against the training structures or the GNPS fine-tuning data is described.

## Results

1. Simulated test (Sec. 3, Fig. 3; single-blind). 1,350 molecules from ZINC 56M not in training or validation, peak lists generated by FragGenie, which is the same simulator used for training. Each was run 100 times at about 2.6 s per run on an A100 (about 4 min per molecule, 98 h total). The best candidate is chosen by similarity to the revealed truth, an oracle choice.
   - 1,117 / 1,350 (82.7%) precisely correct.
   - 1,338 (99.1%) with TYPICAL Tanimoto > 0.9.
   - 2 (0.15%) below 0.8.
   - 233 molecules contained S, and 203 of them (91%) were correct.
   - VAE-Sim on 10 molecules with TS 0.9-0.95 raised their average TS from 0.92 to 0.96 (Fig. 4). This was run on 50 molecules in total.
2. Experimental standards and serum (Table 2; single-blind; 16 compounds, CHON only, formula known from the molecular ion; top candidate = most frequent canonical structure). The caption says "11 of the 16 molecules could be predicted". The per-compound outcomes as printed:

| Compound | Matrix | # peaks | Result | Comment |
|---|---|---|---|---|
| Lauryl-l-carnitine | STD | 11 | Part of options | 3 out of 28 in ChemSpider |
| Stearoyl-l-carnitine | STD | 7 | Part of options | 2 out of 2 in ChemSpider |
| Nicotinamide | Serum | 8 | Matched (single option) | |
| Glutamine | Serum | 6 | Part of options | 3 out of 15 |
| 3-Nitro-L-Tyrosine | STD | 13 | No prediction | |
| Asparagine | STD | 5 | Part of options | proposed ureidopropionic acid; no asparagine |
| Glycylglycine | STD | 3 | Part of options | among 10 options |
| Lactose | STD | 9 | 41/54 | identified it is a sugar |
| Cortisol | STD | 14 | 2 out of 4 | most common is correct |
| Corticosterone | STD | 10 | 3 out of 8 | most common is correct |
| Cortisone | STD | 16 | 2 out of 3 | most common is correct |
| Protirelin | STD | 10 | No prediction with the correct formula | |
| Cortisol-21-acetate | STD | 12 | (blank) | |
| Rosmarinate | STD | 11 | (blank) | |
| Deoxycorticosterone acetate | STD | 15 | (blank) | |
| Cytosine | Serum | 5 | Part of options | 1 out of 17; non-blind (cytosine was in the validation set) |

   The result cells were colour-coded in the original, and the colours are lost in the XML. Three rows have empty result cells. The meaning of "41/54" is not explained.
3. CASMI 2017 category 2 (Sec. 2.6 and Sec. 3). Of 243 challenges, 93 were kept: positive mode, all peak m/z < 500, fewer than 100 peaks, SMILES shorter than 100 characters. For each challenge they looped over the top-K peaks for K = 1..n, ran 100 samples per K, filtered to the correct formula and deduplicated. Results:
   - 49 / 93 (53%): the prediction *set* contains the exact structure. The set is unranked ("there is in effect no ranking"), and the best member is chosen by Tanimoto to the truth.
   - 14 / 93: correct-formula candidates, but best Tanimoto "well below 0.8".
   - 30 / 93: no candidate with the correct formula.
   - The authors compare this with the best CASMI 2017 category-2 entry, "seemingly 77/243 correct (32%)", and say MassGenie "would have 'won'". That comparison uses a post hoc subset, unranked set membership versus ranked top-1, and the true formula.

## Limitations and caveats

- The headline 82.7% is on spectra from the same simulator used for training. That measures inversion of FragGenie, not of real MS/MS. The authors concede that real spectra have noise peaks, fewer fragments and rearrangements FragGenie cannot produce (Sec. 3, Discussion).
- The CASMI 53% is set membership with an oracle (best by Tanimoto to the truth). It comes with formula filtering, up to 100 x n samples, a hand-picked subset of 93/243 (positive mode, < 500 Da, < 100 peaks), and no ranking. It is not a top-1 or top-k accuracy, and it is not comparable with contest scores.
- There is no leakage control. CASMI 2017 category-2 compounds are natural products. The training set contains 158,809 NPs plus GNPS library molecules, and no deduplication against CASMI is described. Cytosine was in the validation set.
- The input discards intensities and uses only m/z bins, with an m/z 500 ceiling and CHON restriction for experimental tests. Larger NPs are excluded.
- It is unclear which results use the GNPS-fine-tuned model.
- The experimental evaluation is 16 compounds with qualitative outcomes.
- Code for MassGenie was promised but not found. FragGenie (MIT) is available.
- Compute is heavy: 400M parameters, and 100-300 autoregressive samples per peak-subset over all K means thousands of decodes per spectrum. About 4 min per molecule on an A100 for 100 runs.

## Relevance to CASMI

- Mapping: the "translation trained on simulated spectra of generated molecules" idea is relevant in spirit, because a forward model lets us create unlimited training pairs from allowed structure corpora (COCONUT, PubChem). MassGenie's fragmenter, however, is a crude bond-breaking rule set without intensities. We have better forward models (our own forward scorer, or ICEBERG/CFM-ID-style simulators) and could use them as the simulator instead.
- What it predicts for us: little that is quantitative. The only real-spectrum benchmark is an unranked, oracle-selected set metric on a filtered CASMI 2017 subset, with likely structure leakage. Expect much lower top-1 or MRR on real NP spectra. The 30/93 "no correct formula" cases show that unconstrained SMILES sampling often misses the formula. Hard formula conditioning (MSNovelist hinting, DiffMS-style fixed atoms) is the better design when the formula is known, as it is for us.
- Adoptable tricks:
  - Formula filtering of samples. We would enforce this anyway.
  - Using sample frequency as a confidence signal ("Las Vegas" behaviour: many distinct outputs means low confidence). This could feed our reranker or confidence features.
  - Local latent-space search around the top hit to fix near-misses. VAE-Sim is analogous to seed or scaffold-conditioned analog generation around our retrieved candidates, but at about 0.1% validity it is inefficient.
- Compute: a 400M-parameter model sampled thousands of times per spectrum would not fit a Kaggle T4 time budget. No checkpoint is available anyway.
