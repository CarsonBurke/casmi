# DeepMet: Language model-guided anticipation and discovery of mammalian metabolites

| | |
|---|---|
| Authors, venue, year | Hantao Qiang, Fei Wang, ..., David S. Wishart, Joshua D. Rabinowitz, Michael A. Skinnider. Nature, 2026 (received 13 Nov 2024, published online 14 Jan 2026), open access CC BY-NC-ND 4.0 |
| Links | DOI 10.1038/s41586-025-09969-x; preprint bioRxiv 10.1101/2024.11.13.623458; code https://github.com/skinniderlab/clm (Zenodo 10.5281/zenodo.14917571); generated structures + predicted spectra Zenodo 10.5281/zenodo.16813151; web app http://deepmet.org |
| Full text | [full/deepmet.md](full/deepmet.md) (Nature HTML; two equations transcribed from the PDF; figures are captions only) |
| Task | de novo generation (unconditional chemical language model used as a structure prior) + database-style annotation |
| Input → output | accurate precursor mass (optionally + MS/MS) → candidates from a 1-billion-sample generated library, ranked by sampling frequency (optionally x predicted-spectrum cosine) |

## Claim in one paragraph

An LSTM SMILES language model, pretrained on ChEMBL and fine-tuned on 2,046 experimentally detected non-lipid HMDB metabolites, is sampled 1 billion times. How often a structure is sampled is a strong "metabolite-likeness" prior: held-out metabolites are among the most frequently generated molecules (AUC 0.98), and filtering the samples by exact mass (±10 ppm) and ranking by frequency puts the withheld metabolite first in 29% of cases (Fig. 3b). Multiplying the normalised frequency by the dot product with a CFM-ID-predicted spectrum gives 52% / 49% exact top-1 in positive / negative mode (Fig. 4b). The authors use it to discover and confirm with standards 16 previously unrecognised mouse metabolites and 17 DeepMet-predicted metabolites in human biofluids.

## Method

- Model (Methods, "Language model architecture and training"): 3-layer LSTM, hidden 1,024, embedding 128, linear decoder, code adapted from REINVENT; character-level SMILES tokens (Br, Cl and bracket atoms as single tokens). Pretrained to convergence on ChEMBL 28 (one SMILES enumeration), then fully fine-tuned on the HMDB training fold. Valid SMILES 98.9 ± 0.19%; novel w.r.t. HMDB training 34.3 ± 7.7%.
- Training data processing: stereochemistry removed, salts stripped, neutralised, atoms limited to Br C Cl F H I N O P S, rare tokens (≤10 structures) removed. 10 folds with 10% withheld each, 30 non-canonical SMILES per molecule.
- Sampling frequency: 100 million SMILES per fold model, 1 billion total. Canonicalise and count how many times each unique structure appears (Methods "Sampling frequency"). Training-set structures removed from candidates.
- Mass-only ranking: keep generated structures within ±10 ppm of the query exact mass, rank by frequency. The confidence is C_DeepMet(m) = Frequency(m) / sum over i in Candidates of Frequency(i).
- With MS/MS: CFM-ID predicts spectra for the 2.4 million structures generated ≥5 times (threshold chosen because removing structures sampled <5 times barely changed mass-only prioritisation). CFM-ID retrained per fold on ESI-QTOF spectra from the Agilent MassHunter METLIN Metabolite library, with an 11th model on the full library. Predicted spectra at several collision energies are merged. Combined score S_comb(m) = C_DeepMet(m) x CosineSimilarity(m) (the text calls it the dot product). FraGNNet and NEIMS (modified for high-res output and adduct/CE conditioning) are also tried as the spectrum predictor, with 5 folds.
- Meta-learning (mouse tissue): a random forest over DeepMet confidence, frequency rank, CFM-ID cosine, number of matched fragments, ppm error, MS1 isotope-pattern cosine and retention-time discrepancy (from a GNN RT model).
- No MS/MS conditioning of generation: generation and prioritisation are decoupled from spectrum matching (Discussion).

## Data

- Training structures: HMDB 4.0 'detected' or 'quantified' metabolites, lipids removed → 2,046 molecules. Pretraining: ChEMBL 28.
- Prospective test: 313 metabolites newly added (detected) in HMDB 5.0, with a lipid filter not applied and exogenous compounds removed by text mining.
- MS/MS evaluation: Agilent MassHunter METLIN Metabolite library (ESI-QTOF; held-out spectra per fold; n = 558 held-out metabolites with positive-mode spectra, Fig. 4d caption) and an HMDB MS/MS library as a second dataset (ED Fig. 4i–l).
- Discovery data: LC–MS/MS of 23 mouse tissues and biofluids (4,814 peaks after NetID; 250 identified by in-house standards); a reanalysis of 4,510 public human-blood runs (29.1 million MS/MS spectra).
- FORBIDDEN-DATA FLAG: the language model is trained on HMDB (both 4.0 and evaluation on 5.0), and an HMDB MS/MS library is used for evaluation. The released DeepMet checkpoints and the generated library are therefore off-limits for us, even as a pretraining source or candidate pool. The method (Skinnider's CLM pipeline) is reusable if retrained on allowed data. CFM-ID here is trained on the commercial Agilent METLIN library, not NIST.

## Results

All numbers are on structure-disjoint 10-fold cross-validation over the 2,046 HMDB structures unless noted. Mass only = exact mass within ±10 ppm (no formula is given explicitly, but a ±10 ppm window on small metabolites is close to formula-level). Candidates = all generated structures in the window (often thousands; serotonin example: 27,509 sampled SMILES, 2,818 unique structures), ranked by sampling frequency. Stereochemistry ignored. Numbers are the authors' own; all baselines are re-run by the authors.

| Setting | Metric | Value | Source |
|---|---|---|---|
| Frequency alone, withheld vs other generated molecules | AUC | 0.98 | main text, ED Fig. 2f |
| HMDB 5.0 prospective set, ever generated | fraction | 252/313 (81%) | Fig. 2h |
| HMDB 5.0 vs other generated molecules, frequency alone | AUC | 0.97 | Fig. 2j |
| HMDB 5.0 metabolites in top-10,000 most frequent molecules | count | 105 of 252 (~1,500-fold enrichment) | Fig. 2k, Supp. Table 1 |
| BioTransformer one-step transformations recapitulated | fraction | 77.5% | main text |
| Mass only, held-out HMDB 4.0 | top-1 | 29% | Fig. 3b |
| Mass only, held-out HMDB 4.0 | never generated | 10% | main text, Fig. 3f |
| Mass only, held-out | top-3 / top-10 | 51% / 72% | bioRxiv preprint only (Fig. 3d); the Nature text says only "often found among a short list" |
| Mass only, HMDB 5.0 prospective | top-1 / top-10 | 22.9% / 61.7% | bioRxiv preprint only (Supp. Fig. 4m–p) |
| Mass + CFM-ID (S_comb), Agilent library, held out from both models | exact top-1, positive / negative mode | 52% / 49% | Fig. 4b, ED Fig. 4d |
| Mass + CFM-ID, mouse tissue known peaks (held out from both models) | top-1 | 50% | Supp. Fig. 5 |
| Annotated known metabolites checked with purchased standards | validated | 58/97 (60%) | Supp. Table 3 |
| Meta-learning random forest, mouse tissue | accuracy | 70% | Fig. 5a |
| Prospective discovery campaign | matched MS/MS + RT | 25/67 (37%); 21/67 (31%) excluding four standards that matched a different peak | Methods |

Baselines (mass search in the training set, which is 0% top-1 by construction; AddCarbon enumeration of the training set, random ordering) appear only in figures (Fig. 3b, e); their values are not in the text. Top-3/top-10 with MS/MS, Tanimoto distributions, the FraGNNet/NEIMS and HMDB-library variants (ED Fig. 4i–n, "similar performance") are figure-only. Ablation without ChEMBL pretraining: essentially identical performance (Supp. Fig. 9, figure-only). "Performance is not contingent on the use of the sampling frequency, but benefits from it" (Supp. Fig. 2b,c, figure-only).

Discovery: 17 DeepMet-predicted metabolites found in human biofluids out of 80 standards for top-10,000 structures (a subset turned out to be known but missing from HMDB); 16 previously unrecognised mammalian metabolites confirmed in mouse tissues with standards.

## Limitations and caveats

- Authors: human oversight chose structures to synthesise; stereo- and many regio-isomers cannot be resolved by MS; the model only anticipates metabolites reachable from known biosynthetic patterns; plant or bacterial chemistry would need bespoke models.
- The training set is tiny (2,046 structures) and the evaluation is on the same narrow distribution (small polar human metabolites, lipids removed). The 29% / 52% numbers are for small molecules where a ±10 ppm window holds a manageable number of plausible isomers. They do not transfer to larger natural products, where the isomer space explodes.
- The "held-out" metabolites are drawn from the same curated distribution as training (random 10% folds, not scaffold- or MCES-disjoint), so close analogs are in the training set. The HMDB 5.0 set is a fairer test and gives lower top-1 (22.9%, preprint).
- Frequency estimates come from 1 billion samples. Rare-but-correct structures (sampled <5 times) are never scored with MS/MS.
- CFM-ID retrained on METLIN per fold. This is a more careful held-out setup than usual, but CFM-ID itself is weak; the paper reports no CFM-ID-only top-1 in the text.

## Relevance to CASMI

- Core transferable idea: a generative model's sampling frequency, restricted to the known formula/mass, is a strong prior, and prior x spectrum-similarity beats either alone. We already have a retrieval + forward/inverse reranker; the DeepMet result argues for adding a learned "chemical plausibility" prior term to our combiner, for both retrieved and generated candidates. NPS-Skinnider shows the same pattern (prior 38% vs CFM-ID 1% vs combined 51% top-1).
- What to train it on: for CASMI the prior should be trained on allowed natural-product structures (COCONUT, LOTUS or PubChem, which AGENTS.md allows; never NPAtlas/NPASS/HMDB/NIST) and ideally conditioned on our retrieved neighbours (the truth's nearest top-20 neighbour has median Tanimoto 0.64), rather than unconditional. Our expectation (not tested in the paper): an unconditional CLM would cover the much larger isomer space of NP-sized formulas far more sparsely than 1 billion samples cover small metabolites.
- Expected effect: limited for exact hits on large NPs. DeepMet works because small-metabolite formulas have few plausible isomers. For our queries the useful part is the scoring recipe (log-prior + spectrum score), not the library.
- T4 budget: a 3-layer LSTM with hidden 1,024 is small. Scoring the likelihood of 25 candidates per query is trivial. Sampling 1 billion SMILES offline is feasible but irrelevant at inference: we would precompute or just score candidate likelihoods directly. Note: SMILES likelihood of a canonical string is not the same as the structure's sampling frequency (which sums over all SMILES spellings); enumerate a few randomised SMILES per candidate or sample conditional on formula.
- Do not use the released checkpoints or deepmet.org library: HMDB-trained.
