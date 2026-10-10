# CSI:FingerID / SIRIUS 4 / COSMIC: fingerprint-prediction structure search and its confidence score

| | |
|---|---|
| Authors, venue, year | (1) Dührkop, Shen, Meusel, Rousu, Böcker. "Searching molecular structure databases with tandem mass spectra using CSI:FingerID", PNAS 112(41):12580–12585, 2015. (2) Dührkop, Fleischauer, Ludwig, Aksenov, Melnik, Meusel, Dorrestein, Rousu, Böcker. "SIRIUS 4: a rapid tool for turning tandem mass spectra into metabolite structure information", Nature Methods 16:299–302, 2019. (3) Hoffmann, Nothias, Ludwig, Fleischauer, Gentry, Witting, Dorrestein, Dührkop, Böcker. "High-confidence structural annotation of metabolites absent from spectral libraries", Nature Biotechnology 40(3), 2022 (online Oct 2021) |
| Links | DOI 10.1073/pnas.1509788112 (PMC4611636) / DOI 10.1038/s41592-019-0344-8 (paywalled; author preprint on bio.informatik.uni-jena.de) / DOI 10.1038/s41587-021-01045-9 (PMC8926923) / software https://bio.informatik.uni-jena.de/software/sirius/ |
| Full text | [full/csi-fingerid.md](full/csi-fingerid.md) (PNAS, incl. SI methods and Tables S1–S3); [full/sirius4.md](full/sirius4.md) (author preprint, main text + selected Online Methods; supplement not fetched); [full/cosmic.md](full/cosmic.md) (Europe PMC JATS; supplement not fetched) |
| Task | inverse retrieval (spectrum → predicted fingerprint → rank database candidates) + confidence estimation of the top hit (COSMIC) |
| Input → output | MS/MS (+ MS1 isotope pattern) → molecular formula via fragmentation tree → predicted probabilistic fingerprint → candidates of that formula from a structure database ranked by fingerprint score; COSMIC adds a [0,1] confidence for the top hit |

## Claim in one paragraph

CSI:FingerID (2015) first computes a fragmentation tree for the query spectrum. It then uses multiple kernel
learning over spectrum and tree kernels to predict about 1.4k binary molecular properties with one SVM per
property. Database candidates with the query's molecular formula are ranked by a probabilistic fingerprint
match score. Searching PubChem with structure-disjoint 10-fold cross-validation on 5,923 GNPS + Agilent
compounds, it ranked the true structure first for 34.4%, against 13.8% for FingerID and 13.2% for CFM-ID.
On biocompounds searched in a 268k-structure "biodatabase" it reached 68.5% (Results; Fig. 2).

SIRIUS 4 (2019) packages this as CSI:FingerID 1.1. It adds NIST 2017 training data, ECFP properties, new
kernels and a Bayesian-network (tree-structured) candidate score. On CASMI 2016 positive mode with
structure-disjoint training it reports 39.4% top-1, or 74.0% when searching a 0.5M-structure biomolecule
database.

COSMIC (2022) does not re-rank candidates. It attaches a confidence score to CSI:FingerID's top hit:
E-value calibration against PubChem "proxy decoys", followed by a direction-constrained linear SVM and Platt
scaling. On CASMI 2016 this raises hit-vs-miss ROC AUC from 0.40–0.55 (other tools) to 0.82.

## Method

**CSI:FingerID (PNAS 2015; full/csi-fingerid.md, Results and SI Materials and Methods).**
- Formula and tree:
  - The query's molecular formula is assumed known: "We assume that we are able to identify up front the
    molecular formula of the unknown compound".
  - An optimal fragmentation tree is computed by ILP with maximum-a-posteriori scoring. Mass deviation is
    10 ppm / 0.002 Da, and the tree size is tuned so that at least 90% of the intensity is explained.
- Kernels:
  - Spectrum kernels, e.g. PPK, a probability-product kernel over 2D Gaussian peaks.
  - Fragmentation-tree kernels, e.g. loss-binary and common-subtree counting.
  - Fragmentation-tree-alignment pseudokernels (ALIGN, ALIGND).
  - Kernels are combined by multiple kernel learning.
- Property predictors:
  - One SVM per molecular property, with Platt probabilities.
  - Properties come from the CDK substructure, PubChem/CACTVS (881), Klekota–Roth (4,860) and MACCS (166)
    fingerprints, among others.
  - Properties with cross-validated F1 below 0.5 are dropped, leaving n = 1,415 of 2,765 learnable
    properties ("Fingerprint Scores").
- Candidate scoring (Eq. S21):
  - delta(F', F) = sum over i in F'∩F of a_i + sum over i in F'\F of b_i + sum over i in F\F' of c_i
    + sum over i not in F'∪F of d_i.
  - The default "modified Platt" score (Eq. S22) uses:
    - a_i = 3/4 log platt_i + 1/4 log(1 − sens_i)
    - b_i = 3/4 log(1 − platt_i)
    - c_i = 3/4 log platt_i
    - d_i = 3/4 log(1 − platt_i) + 1/4 log(1 − spec_i)
  - Here platt_i is the predicted probability, and sens_i and spec_i are the cross-validated sensitivity and
    specificity of predictor i.
  - Candidates are the database structures with the query formula. Unconnected and charged structures are
    filtered out.

**SIRIUS 4 / CSI:FingerID 1.1 (full/sirius4.md, main text and Online Methods).**
- Formula:
  - Fragmentation trees use Maximum A Posteriori estimation. By default the top k = 20 trees are computed
    exactly.
  - A new isotope-pattern scoring model is added, plus DNN-based element detection.
- Fingerprint prediction:
  - Ten new kernels, weighted by ALIGNF / ALIGNF+ multiple kernel learning.
  - ECFP6 properties are added. 7,593 properties are available; 2,937 (positive) and 1,996 (negative) are
    "learned sufficiently well".
  - Positive and negative mode are trained separately.
  - An outlier-removal two-step training discards 757 structures.
- Candidate scoring: the tree-structured posterior ("Bayesian network scoring", ref. 15) models dependencies
  between properties. It replaces the 2015 scores.
- Candidate retrieval:
  - Soft threshold: all formula candidates scoring above 0.75 of the optimal formula score are searched.
  - Optional adducts and in-source fragments are supported.

**COSMIC (full/cosmic.md, Results and Methods "Score calibration", "Confidence score computation").**
- Only CSI:FingerID's top-ranked candidate per spectrum is scored. Annotations are neither re-ranked nor
  discarded.
- Calibration:
  - The scores of the query's PubChem candidates (minus the hit) serve as a proxy decoy distribution.
  - A Gaussian kernel density is fitted on log-scores, with Silverman bandwidth
    h = 1.059223841 × sigma × n^(−1/5).
  - E = (m/n) × sum over i of [1/2 − 1/2 erf((y − y_i)/(sqrt(2) h))], where m is the number of candidates
    in the searched database.
- Classifier:
  - A linear SVM (LIBLINEAR, squared hinge, L2, C chosen by nested CV) on standardized features.
  - Features include the calibrated score, the score difference to the runner-up and other candidates,
    explained intensity, fingerprint cardinality and candidate count (Supplementary Table 1, not fetched).
  - Feature signs are forced to a hand-chosen direction, because the unconstrained SVM learned
    counter-intuitive weights.
  - Separate SVMs are trained per collision energy (10/20/40 eV and merged), plus a single-candidate SVM.
  - Feature values are capped at the training-set range.
  - Platt scaling maps SVM outputs to probabilities.
- Evaluation tools:
  - "Hop plots" show correct hits versus exact FDR.
  - FDR is also estimated (Extended Data Fig. 5).

## Data

- **CSI:FingerID 2015.**
  - Training data: 4,138 GNPS compounds plus 2,120 Agilent MassHunter Forensics/Toxicology PCDL compounds
    (commercial), 6,258 in total. Evaluation uses 3,868 GNPS and 2,055 Agilent compounds after filtering.
  - Independent test: 625 MassBank Q-TOF compounds, of which 267 structures are in training and 358 are
    "novel".
  - Databases:
    - PubChem (Sept 2014): 40,805,940 structures.
    - "Biodatabase": 268,633 structures. It is built from PubChem with MeSH/PubMed links, KNApSAcK,
      **HMDB (39,810 structures, Table S3)** and ChEBI.
  - **No NIST in this paper.**
- **SIRIUS 4.** Training: MassBank, GNPS and **16,858 compounds from NIST 2017 (forbidden for us)**.
  - Totals: 16,083 structures, 19,118 positive and 10,823 negative measurements.
  - PubChem (Aug 2017): 73,444,774 structures.
  - Biomolecule DB: 492,921 structures, from Supplementary Table 2 (not fetched). It is presumably similar
    to COSMIC's DB, but the composition is unverified here.
- **COSMIC.** CSI:FingerID training: MassBank, GNPS and **NIST 2017** (16,703 structures, 23,965 MS/MS).
  - Cross-validation is on this set; the text calls it "NIST, Orbitrap MS/MS".
  - Independent set: Agilent PCDL QTOF. The Methods say 3,243 structures and 3,462 MS/MS; the Results say
    3,291 compounds; the figures use N = 3,013. These counts are inconsistent in the source.
  - Biomolecule DB: 391,855 structures from **HMDB**, ChEBI, KEGG, UNPD and others.
  - Other datasets:
    - CASMI 2016: 127 positive-mode queries, or 123 in the biomolecule DB.
    - A Sciex QTOF set: 314 standards, N = 301 queries.
    - Human and repository-scale (17,414 runs) applications.
- **Forbidden-data flags:**
  - NIST 2017 is in the SIRIUS 4 and COSMIC training sets.
  - HMDB is in all three biodatabases (search space, not training).
  - The CASMI 2016 contest entry by this group was not NIST-free either; see casmi-challenges.md.

## Results

CSI:FingerID 2015. Formula known; candidates are all database structures with that formula;
structure-disjoint 10-fold CV unless noted (Results, Fig. 2, Fig. S1, Fig. S6, Fig. 4).

| Setting | CSI:FingerID | Baselines |
|---|---|---|
| PubChem, combined N=5,923, top-1 | 34.4% | FingerID 13.8%, CFM-ID 13.2% |
| PubChem, top-5 | 63.5% | FingerID 36.1%, CFM-ID 36.0% |
| Biodatabase, biocompounds N=4,773, top-1 | 68.5% | MAGMa 59.5%, CFM-ID 57.4%; random same-formula ordering 30.7% |
| Biodatabase, biocompounds, top-5 | 92.3% | FingerID 86.1%, CFM-ID 84.2%; random 64.3% |
| Biodatabase, all 5,923 (incl. absent ones) | 55.2% | |
| PubChem, Agilent only / GNPS only | 39.3% / 31.8% | Agilent: FingerID 19.6%, MAGMa 15.3%; GNPS: CFM-ID 12.1%, MAGMa 11.8% |
| MassBank independent, PubChem, all 625 | 39.5% | FingerID 19.0%, MIDAS 5.77% |
| MassBank, 267 structures seen in training / 358 novel | 68.8% / 17.7% | |
| PubChem, CV split by measurement, not structure (leaky) | 58.5% | (vs 34.4% structure-disjoint) |

- Modified Platt vs the original "accuracy" score: +4.99 percentage points (17.0% relative) more correct
  identifications (Fig. 4).
- Learning curve: about +1 percentage point per 400 additional training compounds, roughly linear between 40%
  and 90% of the data (Fig. 5 text).
- Runtime: 7 min 39 s per instance on average, against CFM-ID 7 h 30 min and FingerID 2 s (Table S2).

SIRIUS 4 / CSI:FingerID 1.1 (main text; numbers from the unseen Supplementary Results):
- CASMI 2016, positive mode, contest entry: 55.1% top-1 searching ChemSpider. With structure-disjoint
  training this falls to 27.6%.
- CASMI 2016 re-analysis with SIRIUS 4, structure-disjoint:
  - Correct formula top-1: 93.8% (96.2% top-2).
  - Structure top-1: 39.4% positive (74.8% top-10) and 28.4% negative (60.5% top-10).
  - In the 0.5M-structure biomolecule DB: 74.0% top-1 (84.3% top-3), positive mode.
- Structure-disjoint CV on GNPS: 40.4% top-1, against the 31.8% reported in 2015.
- CASMI 2017 category 4: "more than six times the number of correct identifications" of the best
  non-CSI:FingerID method.
- Isotope-only formula identification: +26.6 percentage points (74.3% relative) over SIRIUS 3. With MS1 + MS/MS
  it is +6.3 points, and wrong formulas drop from 792 to 541 (3,965 compounds).

COSMIC (Results; Fig. 2, 4, 5; Extended Data Figs. 6, 9). Structure-disjoint unless noted:
- CASMI 2016, positive mode:
  - Candidates are retrieved by molecular formula (Fig. 2 caption).
  - Hit-vs-miss ROC AUC: MetFrag, MAGMa+, CFM-ID and CSI:FingerID score 0.40–0.55; COSMIC 0.82.
  - Biomolecule DB (123 queries): 57 correct hits at exact FDR below 10%.
  - ChemSpider (127 queries): 16 hits at FDR 0%. MetFrag, MAGMa+ and CFM-ID annotated none at FDR 70%.
  - "COSMIC improved the average rank of correct annotations from 56.5 to 33.9" (biomolecule DB). Our
    reading: since COSMIC never re-ranks candidates, this is the rank within the confidence-ordered hit list
    across queries, not candidate ranking.
- Large-scale evaluation (added noise, single-energy spectra, true answer sometimes absent):
  - The true structure is missing from the DB for 22.70% (CV) and 17.29% (independent) of queries.
  - CSI:FingerID top-1: 34.91–49.15% (CV) and 41.80–59.98% (independent).
- Most important COSMIC features: the (calibrated) score, the score gap to the runner-up, and the number of
  candidates. Tree score and fingerprint quality get weights near zero.
- Highest-confidence errors (Fig. 4): of the 151 hits with confidence above 0.8862, 142 were correct.
  - In all 9 wrong ones the true structure was "highly similar"; 7 of 9 true structures were not in the DB.
  - "In seven cases, molecular graphs of the incorrect hit and true structure differ by the theoretical
    minimum of two edge deletions."
  - Spectra of such pairs have cosine 0.85–1.00 (Extended Data Fig. 4).
- Thresholds 0.94 / 0.64 / 0.34 / 0.14 give roughly 5 / 10 / 20 / 30% exact FDR on independent 20 eV data
  (Extended Data Fig. 9). On CASMI 2016, a threshold of 0.53 gave 10% FDR.
- Versus spectral library search (not structure-disjoint, but spectrum-disjoint), at FDR 5%: 1,415 vs 52 hits
  (20 eV) and 1,701 vs 1 hit (merged) (Fig. 5).
- Sciex QTOF set (Extended Data Fig. 6):
  - CSI:FingerID top-1: 226/301 (75.1%).
  - The raw and calibrated scores separate hits worse than random.
  - COSMIC: 23 hits at FDR below 5% and 166 below 15%.

**SIRIUS 5/6 status (secondary source only: English Wikipedia "SIRIUS (software)", fetched 2026-10-09; no
release paper fetched):**
- COSMIC was added to SIRIUS 4 in 2022.
- MSNovelist de novo generation arrived with SIRIUS 6 in 2024.
- Fingerprints are now predicted with "deep kernel learning" (Dührkop, Bioinformatics 2022, not fetched).
- Client licence AGPL-3.0. The web services are free for non-commercial use, with commercial subscriptions
  via Bright Giant GmbH.
- No newer top-1 numbers were obtained.

## Limitations and caveats

- **Leakage dominates the reported numbers.**
  - Splitting by measurement instead of structure raises PubChem top-1 from 34.4% to 58.5%.
  - The CASMI 2016 contest entry fell from 55.1% to 27.6% once training was structure-disjoint.
  - MassBank compounds seen in training scored 68.8%; novel ones scored 17.7%.
  - Any CSI:FingerID number not marked structure-disjoint should be discounted.
- Database restriction does much of the work.
  - Random ordering of same-formula candidates already gives 30.7% top-1 in the 2015 biodatabase.
  - The 74.0% SIRIUS 4 CASMI figure is in a 0.5M biomolecule DB that includes HMDB-type compound lists, so
    the candidate list is small and prior-weighted.
- The SIRIUS 4 numbers come from supplementary results that were not fetched. The CASMI 2016 negative-mode
  and CASMI 2017 details cannot be checked here.
- COSMIC:
  - It calibrates confidence but does not improve ranking. "Average rank 56.5 to 33.9" refers to ordering
    hits across queries.
  - The FDR thresholds are dataset-dependent: 0.64 vs 0.53 on CASMI.
  - The independent-set size is reported three different ways.
- Training sets after 2015 include NIST 2017, and the main independent test set is commercial (Agilent).
  Neither is reproducible for us.

## Relevance to CASMI

- **Same problem setup.** CSI:FingerID's core assumption, formula known and rank all same-formula database
  structures, is exactly the CASMI 2026 setting. Its numbers are the classic reference for
  formula-restricted retrieval:
  - about 34–40% top-1 in PubChem-scale same-formula lists;
  - about 70% top-1 in a curated biodatabase (structure-disjoint).
  - Our candidate lists are given, not database-derived. The useful lesson is the size of the gap between
    random same-formula ordering (30.7% in a small DB) and a trained model.
- **The structure-disjoint lesson applies directly to our validation.**
  - The 58.5 vs 34.4 gap is a measurement of how much same-structure leakage inflates retrieval.
  - Our CV must be at least structure-disjoint (InChIKey first block). Given CASMI's scaffold-sharing
    candidates, it should arguably be scaffold-disjoint too.
- **COSMIC's error analysis predicts our hard cases.**
  - The most confident errors are near-isomers two edge deletions from the truth, with near-identical spectra
    (cosine 0.85–1.00).
  - That is the "same-formula, same-scaffold decoy" regime our v3_frag cross head trains against with 15
    decoys. It suggests a ceiling: some of these pairs may not be separable from MS/MS alone.
- **Calibration features for our combiner/MRR.** The features COSMIC found informative are:
  - the hit score;
  - the score gap to the runner-up;
  - the number of candidates.
  These are cheap per-query features. They could gate how much weight a second scorer gets, or decide when
  to trust the retrieval head over a forward-model rescoring. The direction-constrained linear SVM is a
  sensible, low-overfit template for a small learned combiner.
- **Modified Platt / Bayesian fingerprint scoring is a cheap extra scorer.**
  - If we predict a probabilistic fingerprint (we have a fingerprint tower), scoring candidates by the
    modified Platt log-likelihood is a classical, training-free complement to learned cosine retrieval.
  - Per-bit sens/spec from our own CV would be needed.
  - Expect modest gains. The 2015 gain over a naive score was +4.99 percentage points top-1.
- **Data.** None of the SIRIUS 4/COSMIC models can be reproduced from NIST-free public data at the reported
  quality.
  - We should not use SIRIUS/CSI:FingerID web-service predictions as features: the models were trained on
    NIST 2017, and the default DB includes HMDB.
  - Our 2.18M-spectrum, NIST-free training set is far larger than CSI's 16–17k structures.
    MassSpecGym-style comparisons are more relevant than these numbers.
