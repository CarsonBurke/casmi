# LSM-MS2: A Foundation Model Bridging Spectral Identification and Biological Interpretation

| | |
|---|---|
| Authors, venue, year | Gabriel Asher, Devesh Shah (equal), Amy A. Caudy, Luke Ferro, Léa Amar, Ana S. H. Costa, Thomas Patton, Niall O'Connor, Jennifer M. Campbell, Jack Geremia (Matterworks, Inc.; all authors are employees and shareholders). arXiv preprint 2510.26715v1, 30 Oct 2025; no venue stated |
| Links | [arXiv 2510.26715](https://arxiv.org/abs/2510.26715) (HTML v1). No code, no weights. The model is described as "patented" (PCT/US2024/038722). Predecessor: LSM1-MS2, ChemRxiv 10.26434/chemrxiv-2024-k06gb-v3 (not read here) |
| Full text | [full/lsm-ms2.md](full/lsm-ms2.md) |
| Task | pretraining / spectrum embedding; evaluated by spectrum-to-library retrieval (spectral library search) and sample-level phenotype prediction |
| Input → output | MS/MS spectrum → embedding; cosine between embeddings ranks library spectra |

## Claim in one paragraph

LSM-MS2 is a commercial transformer "foundation model trained on millions of MS/MS spectra" whose "training
objective is designed to maximize separation in spectral space" (Sec. 3). The paper does not disclose the
architecture, tokenisation, objective, training data or size. It evaluates the model only as a
spectrum-to-spectrum library-search embedding, against matchms modified cosine and the released DreaMS
fine-tuned `embedding_model.ckpt`. All three methods search the same in-house reference library of 1.8 M spectra
(99 k 2D InChIKeys), which includes NIST23. On MassSpecGym spectra used as queries, top-1 is 0.739 vs 0.726
(DreaMS) vs 0.725 (cosine), against a library-coverage ceiling of 0.785 (Table 1). On an in-house set of 61
constitutional isomers, LSM-MS2 has the best top-1 on 42 analytes vs 31 each (Fig. 1a). On a NIST SRM 1950 plasma
dilution series it finds 42 % more true positives than MZmine cosine at each method's F1-optimal threshold
(Table 2). The second half of the paper shows that file-level aggregated embeddings separate disease and
toxicology cohorts.

## Method

What the paper states:
- "Transformer-based foundation model trained on millions of MS/MS spectra." The objective "is designed to
  maximize separation in spectral space, producing a chemically meaningful embedding" (Sec. 3). The isomer
  section adds: "despite using no explicit isomer-focused contrastive supervision during training" (Sec. 4.2).
- Retrieval scores each test spectrum against all reference embeddings in the library by similarity, then ranks
  (Sec. 3.1). For MassSpecGym the score appears to be cosine, since an embedding-cosine score threshold is used in
  the NIST dilution analysis (LSM-MS2 optimal threshold 0.89).
- Hyperparameters that the MZmine baseline was matched to (App. D.4): "all scans were used for
  identification, a 10 ppm precursor tolerance, no precursor removal, a minimum of one matched signal".
  This implies LSM-MS2 search uses a 10 ppm precursor-mass prefilter and keeps the precursor peak.
- Biological interpretation (Sec. 3.2): every spectrum in a file is embedded, then aggregated into one
  sample embedding. The aggregation function is not disclosed. Conventional ML or UMAP runs on top.

Not disclosed, which answers the brief's questions (a)–(c) negatively:
- (a) Pretraining objective and data: not stated. A third-party census (Iona App. B, Table 5) lists the
  predecessor LSM1-MS2 as 137–205 M parameters, "small molecules; >100M spectra (commercial)", with size
  computed from configuration. Iona's related work says LSM1-MS2 "add[s] contrastive learning to masked peak
  modeling". The current LSM-MS2 is listed as "undisclosed". Web summaries saying it is "trained on the 1.8 M
  reference library" are not supported by the paper text: the 1.8 M library is the search library.
- (b) Peak tokenisation, m/z encoding, intensity transform, peak cap, precursor token: not stated.
- (c) Instrument / collision-energy / adduct conditioning: not stated. No cross-instrument experiment. All
  in-house evaluation data are Thermo Orbitrap: Exploris 120/240 and Astral, stepped NCE 20/50/100 (App. A).

## Data

- **Reference library (search target for all methods; App. A.6):** about 1.8 M spectra, more than 99 k
  analytes, merged from NIST23, MSnLib, GNPS, MoNA, MassBank and internal Matterworks spectra acquired with the
  App. A LC/MS methods. Analytes are keyed by the first 14 characters of the InChIKey; stereoisomers are merged
  to the lowest PubChem CID. **NIST23 is in the library** (forbidden for us). Whether NIST23 was also in
  training is not stated. Assume it may have been.
- **Training data:** not disclosed.
- **Evaluation sets:**
  - MassSpecGym: all 231 k spectra used as queries. 5,272 duplicates were removed, leaving 225,832 spectra and
    28,923 2D InChIKeys; 272 InChIKeys were recalculated. The whole dataset is a query set here, not the
    MassSpecGym test fold.
  - MWX-Isomers (internal): 61 constitutional isomers in 22 groups. Orbitrap Exploris 240 and Astral, stepped
    CE 20/50/100. Single-well injections and multi-analyte mixtures.
  - NIST SRM 1950 plasma dilution series (in-house acquisition of the NIST reference material; this is not
    NIST library data): 84 files, RP and HILIC × positive and negative × 7 dilutions, plus AcquireX. The truth
    is 443 analytes from a published SRM 1950 list that are present in the reference library.
  - Biological studies: public cohorts. Bai et al. mouse plasma, 80 samples; Hong et al. septic shock;
    cystic fibrosis plasma, 24 vs 26.

## Results

**MassSpecGym spectrum-to-library retrieval** (Table 1; same library and pipeline for all methods). The
library-coverage ceiling is 0.785 per spectrum and 0.823 per analyte.

| Method | Per-spectrum top-1 | top-5 | top-1 MCES | Per-analyte top-1 | top-5 | top-1 MCES |
|---|---|---|---|---|---|---|
| Cosine (matchms modified cosine) | 0.725 | 0.768 | 3.47 | 0.795 | 0.815 | 2.69 |
| DreaMS (`embedding_model.ckpt`) | 0.726 | 0.770 | 3.52 | 0.794 | 0.817 | 2.67 |
| LSM-MS2 | 0.739 | 0.774 | 3.31 | 0.804 | 0.820 | 2.47 |

- ROC AUC for separating true from false top hits (App. B, Fig. 8a): cosine 0.950, DreaMS 0.965, LSM-MS2 0.972.
  This is computed on spectra that have a precursor-matched library candidate.
- More than 95 % of true positives score above 0.95 (above 0.90 in the Fig. 10 caption) for all three methods.
  Cosine false positives are bimodal near 0 and 1; more than 25 % of them score above 0.9.

**MWX-Isomers** (Fig. 1–2, figures read directly):
- Fig. 1a, analytes for which a method has the highest top-1 (ties count for each tied method): cosine 31,
  DreaMS 31, LSM-MS2 42 of 61. This is the "30 % more" headline.
- Fig. 1b, median per-group mean top-1 over 22 groups: 0.77 / 0.81 / 0.91.
- Fig. 2 pairs (cosine / DreaMS / LSM-MS2):
  - methylmalonic vs succinic acid: 1.00 / 1.00 / 1.00 and 0.40 / 0.30 / 1.00
  - leucine vs isoleucine: 0.02 / 0.19 / 0.59 and 0.40 / 0.67 / 0.36
  - threonine vs homoserine: 0.61 / 0.65 / 1.00 and 1.00 / 1.00 / 1.00
- App. C Table 3 lists every analyte, with MassSpecGym numbers where those exist.

**NIST SRM 1950 dilution series** (Table 2; each method at its F1-optimal threshold, cosine 0.90, LSM-MS2 0.89).

| | TP | Spurious | Precision % | True hit rate % | F1 % |
|---|---|---|---|---|---|
| MZmine cosine | 125 | 390 | 24.3 | 28.2 | 26.1 |
| LSM-MS2 | 178 | 372 | 32.4 | 40.2 | 35.9 |

- Per file (App. D.2, n = 84): LSM-MS2 has higher F1 and more TP in all 84 files and higher precision in 76.
- Its mean spurious-hit count is 4.2 % higher. The authors attribute this to files where the optimal
  threshold is near zero.
- The cosine baseline uses min 1 matched signal and sqrt-weighted cosine. An ablation over 1–5 minimum
  matched signals (Fig. 15–16) does not change the ordering.

**Biological interpretation** (Sec. 5):
- UMAP separates CPZ/PER and OLA/CLO overdose groups, where a precursor-m/z histogram baseline does not
  (Fig. 5).
- Septic shock macro F1 0.80 vs 0.84 for the original study's curated-metabolite model (5 random 70/30
  splits).
- Cystic fibrosis vs control separates in UMAP for all four LC/polarity modes.

**Scaling (e):** no scaling results.

**Comparisons (d):**
- The only learned baseline is DreaMS, using the off-the-shelf similarity checkpoint; the classic baseline is
  modified cosine.
- No spectral entropy, no MS2DeepScore, no MIST.
- No MassSpecGym molecule-retrieval (structure-candidate) protocol. Spectrum retrieval against a library is a
  different task from ICEBERG / GLACIER / MIST candidate ranking, so no comparison to those exists.

## Limitations and caveats

- **Nothing reproducible.** Architecture, objective, training data and size are all undisclosed, and there are
  no code or weights. The paper cannot inform an architecture choice; it can only bound what an unknown
  embedding achieves.
- **Possible train/query overlap.** MassSpecGym spectra derive from MoNA, GNPS and MassBank, which are also
  library sources. If training used those libraries (likely, but unstated), the MassSpecGym queries are
  in-distribution or even seen. The paper does not say that MassSpecGym spectra were excluded from training or
  from the library (presumably each query's own copy is excluded, but this is not stated).
- **Small margins.**
  - On MassSpecGym the gain over cosine is +0.014 top-1 per spectrum and +0.009 per analyte, single run, no
    intervals. DreaMS equals cosine here.
  - The "22 % of remaining possible annotations" framing magnifies a small absolute gap.
- **Isomer benchmark.**
  - It is internal: 61 analytes, acquired on the same Orbitrap platform as Matterworks' internal library
    spectra, which are in the reference library and plausibly in training.
  - LSM-MS2 is effectively evaluated in-domain, while DreaMS (trained on GNPS positive mode, Orbitrap-heavy, plus
    MoNA fine-tuning) is out of domain on instrument settings.
  - "Count of analytes with highest top-1 including ties" is an unusual metric.
- **Dilution series.** Truth is "443 published analytes present in the library"; anything else counts as
  spurious, which the authors concede is imperfect. Optimal thresholds are chosen per method on the test data.
- **Biological section.** Small cohorts, UMAP visual separation, no held-out validation beyond 5 random
  splits for sepsis.
- **NIST.** NIST23 is in the search library for all methods. Any reuse of the setup, and plausibly the model,
  touches NIST.

## Relevance to CASMI

- **Direct use: none.** There are no weights, and the task differs. Our hidden problem ranks candidate
  structures without reference spectra, and the hidden set (timsTOF Enveda-180 natural products) is mostly
  absent from libraries. Library search covers only the fraction of queries whose structure has a library
  spectrum.
- **What it does tell us.**
  - Learned spectrum embeddings beat modified cosine for same-instrument library search only marginally on
    MassSpecGym (+1.4 points top-1), even with a commercial model and NIST-scale data.
  - The bigger claimed gains are on in-house, same-platform isomers.
  - This is consistent with our analog-scorer experience: the spectrum-spectrum channel saturates near
    cosine for exact matches, and the leverage lies in analogs and non-library structures, which this paper
    does not test.
- **Isomer discrimination evidence.** Even a supervised in-domain model reaches only 0.59 / 0.36 on
  leucine / isoleucine (Fig. 2). This matches our measured fact that some near-isomers are not separable from
  spectra and need a prior.
- **Nothing to adopt architecturally.** The one reusable evaluation habit: report per-analyte as well as
  per-spectrum metrics, and score isomer groups by balanced accuracy across group members, not by best member.
  For our near-isomer rival sets, a group-balanced metric is a sharper diagnostic than mean RR.
