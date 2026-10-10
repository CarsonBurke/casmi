# DarkNPS: A deep generative model enables automated structure elucidation of novel psychoactive substances

| | |
|---|---|
| Authors, venue, year | Michael A. Skinnider, Fei Wang, Daniel Pasin, Russell Greiner, Leonard J. Foster, Petur W. Dalsgaard, David S. Wishart. Nature Machine Intelligence 3, 973-984, 2021 (ChemRxiv preprint May 2021) |
| Links | DOI 10.1038/s42256-021-00407-x; preprint doi 10.26434/chemrxiv.14644854.v1; OSTI copy https://www.osti.gov/pages/biblio/2998802; code http://github.com/skinnider/NPS-generation (Zenodo 10.5281/zenodo.5136669) |
| Full text | [full/nps-skinnider.md](full/nps-skinnider.md) (the ChemRxiv v1 preprint text via OSTI; the published NMI version is paywalled, so only its abstract and data/code statements are included. Published numbers may differ: the abstract's top-10 is 86% published vs 78% in the preprint) |
| Task | de novo generation (unconditional chemical language model used as a structure prior) + MS/MS reranking |
| Input → output | accurate mass (± 10 ppm), optionally + MS/MS → generated structures ranked by sampling frequency, or by frequency-weighted CFM-ID spectral similarity |

## Claim in one paragraph

A small LSTM SMILES model trained on only 1,753 known designer drugs (novel psychoactive substances, NPS), sampled 1 billion times, anticipates 90.7% (176/194) of NPS that appeared later. Restricting the samples to an exact-mass window and ranking by sampling frequency (the "structural prior") puts the true structure first 35.2% of the time and in the top 10 75.0% of the time. Weighting CFM-ID spectral similarity by the prior gives 51% top-1 on the 79 held-out NPS with MS/MS, versus 38% for the prior alone and 1% for CFM-ID alone. This is the precursor of DeepMet.

## Method

- Model (Methods "Generative models"): 3-layer LSTM, hidden 512, embedding 128, no dropout; Adam (lr 0.001), batch 128, teacher forcing, early stopping with patience 50,000 minibatches on a 10% validation split. Architecture and augmentation were chosen by a PCA consensus of five distribution metrics over GRU/LSTM and 1 to 500 enumerated SMILES per molecule; final choice LSTM with 100x non-canonical SMILES enumeration (Fig. 1d-f).
- No pretraining (trained only on the 1,753 NPS).
- Structural prior (Methods "Structural prior", "Model validation in a held-out set"): sample 1 billion SMILES, remove invalid and known NPS, giving 8,928,701 unique novel molecules sampled between 1 and 323,299 times. For a query, take all generated molecules within ± 10 ppm of the exact mass and sort by sampling frequency.
- MS/MS integration (Methods "Integration with MS/MS"): CFM-ID 4.0.8 predicts spectra for all ~8.9 million molecules at 20 eV. About 400,000 could not be predicted and get score 0. Similarity = dot product between predicted and observed spectra. The combined score weights the CFM-ID score by the molecule's relative sampling frequency among the mass-matched candidates (described in words; no explicit formula in the preprint).

## Data

- Training: 1,753 canonical SMILES of NPS, their metabolites and common drugs of abuse from HighResNPS (crowdsourced forensic database, snapshot June 2020). Stereochemistry removed; 8 molecules with rare tokens (P, ring-closure 5) removed from 1,761.
- Held-out: 194 structures added to HighResNPS between October 2020 and April 2021 (189 after removing non-NPS entries such as clozapine). MS/MS evaluation on the 79 of these with spectra deposited in HighResNPS. Temporal split, not scaffold-based.
- Forbidden-data check: no NIST, NPAtlas, NPASS or HMDB used for training the language model. CFM-ID 4.0.8 is used as a pretrained tool; the paper does not state its training library. (CFM-ID 4 is generally distributed with models trained on METLIN and/or NIST-derived spectra; that is not stated here and was not verified, so treat its provenance as unknown before reusing it.)
- Data restricted: HighResNPS-derived generated databases are available only on request via the NPS Data Hub; the public repo has a 2,000-molecule ChEMBL demo set.

## Results

All numbers are from the preprint text (ChemRxiv v1). The published NMI version reports 86% top-10 in its abstract, versus 78% in the preprint abstract; the published body could not be read. Numbers are the authors' own runs. No formula is given explicitly, but a ± 10 ppm window on these small molecules works roughly as a formula filter. Candidates per query are all generated structures in the window (examples: 11,479 for DXME, 2,599 for the JWH-122 analog). No sample-count limit beyond the 1 billion-SMILES library.

| Setting | Metric | Value | Source |
|---|---|---|---|
| Held-out NPS ever generated in 1 billion samples | fraction | 176/194 (90.7%); 176/189 (93.1%) after curation | Results, Fig. 4a |
| Structural prior (mass only, ± 10 ppm, rank by frequency), held-out set | top-1 / top-3 / top-10 | 35.2% / 54.0% / 75.0% | Results, Fig. 4d |
| Prior x CFM-ID (combined), 79 held-out NPS with MS/MS | top-1 | 40/79 (51%) | Results, Fig. 6a |
| Structural prior alone, same 79 | top-1 | 30/79 (38%) | Fig. 6a |
| CFM-ID alone, same 79 | top-1 | 1/79 (1%) | Fig. 6a |
| Combined / prior / CFM-ID, same 79 | top-3 | 68% / 57% / 8% | Fig. 6b |
| Preprint abstract | top-1 / top-10 | 51% / 78% | Abstract (presumably the combined method; top-10 is given only in the abstract and Fig. 6b) |
| Published abstract | top-1 / top-10 | 51% / 86% | NMI abstract |

Examples: DXME (first seen late 2020) ranked first among 11,479 mass-matched candidates, sampled 62,074 times; the second (41,256 samples) is a ring-methyl regioisomer. The JWH-122 5-hydroxyindole analog was ranked first only after MS/MS integration; the prior's top pick (methoxy misplaced) had Tc 0.41.

Baselines for Tanimoto similarity of the top pick (least-frequent generated molecule; random isobaric PubChem molecule) appear only in Fig. 4e-f; the structural prior's top picks are "dramatically more similar" (p ≤ 1.9 x 10^-55). Values are figure-only.

## Limitations and caveats

- Authors: the model can only generate structures similar to known NPS (the 18 never-generated held-out molecules have lower similarity to the training set); accurate mass alone cannot separate isomers.
- The domain is extremely narrow and repetitive (synthetic cannabinoids, cathinones and similar series with systematic substitutions), which is why a 1,753-molecule model works. Expect much weaker transfer to diverse chemistry.
- CFM-ID alone at 1% top-1 is a very weak spectrum scorer, which inflates the relative gain of the prior. With a stronger spectrum scorer, the prior's added value is likely smaller (not tested).
- 79 MS/MS test cases is a small sample: 51% has a wide confidence interval (roughly ±11 points at 95%).
- The preprint and published numbers differ (top-10 78% vs 86%); the published body was not read.

## Relevance to CASMI

- The key finding for us: a generative model's sampling frequency, used as a prior and multiplied with a spectrum-similarity score, beats either alone by a wide margin (51% vs 38% vs 1%). The same pattern recurs in DeepMet (29% prior-only top-1, 52% combined). Our reranker has only spectrum-based scores plus retrieval features; a domain-trained structure prior (log-likelihood or sampling frequency under a CLM trained on allowed NP structures: COCONUT, LOTUS, PubChem subsets) is a cheap additional feature for the combiner.
- How it maps: CASMI queries are natural products, which are far more diverse than NPS series, and the formula is known. The useful analogue of the "structural prior" is a CLM conditioned on (or fine-tuned toward) our retrieved neighbourhood, because the nearest retrieved candidate typically shares much of the truth's structure (median Tanimoto 0.64). An unconditional NP model would spread its samples too thinly across an NP formula's isomers (our expectation; not tested here).
- Compute: a 3-layer, 512-hidden LSTM is tiny. Scoring likelihoods of 25 candidates on a T4 is negligible; generation of large libraries happens offline.
- Caveat for adoption: sampling frequency sums over SMILES spellings, but a canonical-SMILES log-likelihood does not. Average over a handful of randomised SMILES per candidate if using likelihood instead of sampling counts.
- No forbidden data in the language model itself; CFM-ID training-data provenance is unknown (see Data).
