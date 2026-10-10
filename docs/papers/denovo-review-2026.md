# De novo review 2026: De Novo Structure Prediction from Tandem Mass Spectra: Algorithms, Benchmarks, and Limitations

| | |
|---|---|
| Authors, venue, year | Mark Yu Schneider, Daniil D. Kholmanskikh, Kirill Ya Romanov, Elena A. Perekina, Sergei A. Nikolenko, Ruslan Yu Lukin, Ivan V. Golov. Molecules 31(5): 769, 2026 (MDPI review, open access CC BY 4.0) |
| Links | DOI 10.3390/molecules31050769; PMC12985711; PMID 41828754. No code (review) |
| Full text | [full/denovo-review-2026.md](full/denovo-review-2026.md) (Europe PMC JATS XML; figures are captions only) |
| Task | review (de novo generation from MS/MS; datasets, splits, metrics) |
| Input → output | n/a (survey) |

## Claim in one paragraph

A survey of de novo MS/MS → structure models from 2021 to 2025, organised into three eras: decoupled fingerprint-to-SMILES pipelines, end-to-end sequence translation, and formula-conditioned graph diffusion. Its main message is that early high accuracies (about 45% for MSNovelist on GNPS) came from leaky splits, and that on the MCES-split MassSpecGym the best model (DiffMS) reaches only about 4.1% top-10. It argues that formula-conditioned generation (for true unknowns) and scaffold-conditioned generation (for hypothesis-driven work) are different tasks: scaffold models look strong with oracle scaffolds (MADGEN 12.4% top-10) but collapse with predicted ones (1.54%). It proposes a standard evaluation protocol. It runs no experiments; every number is a secondary citation.

## Method

Not applicable (review). Structure and content:

- Sec. 2: spectrum representations (binning, peak sets, sinusoidal m/z encodings as in DreaMS, learned embeddings) and molecular representations (SMILES, SELFIES, graphs, fingerprints).
- Sec. 3, taxonomy:
  - 3.2 Decoupled pipelines: MSNovelist (CSI:FingerID fingerprint + SIRIUS formula → LSTM decoder trained on ~1.2 M structures), MS2SMILES (hydrogen-implicit, grammar-constrained decoding), OMG (REINVENT4 fine-tuned on PubChem molecules with the target formula, RL guided by rankers such as JESTR).
  - 3.3 End-to-end sequence models: MassGenie (Transformer pretrained on millions of in-silico spectrum-SMILES pairs), MS2Mol (high-res m/z tokens, precursor mass, BPE SMILES, optional oracle formula), Mass2SMILES, Spec2Mol, MASSISTANT (SELFIES, EI-MS), SpecTUS (EI-MS, ~19 M synthetic spectra from NEIMS/RASSP then NIST20 fine-tune), TeFT (low-res ESI, fragment-tree re-ranking).
  - 3.4 Graph diffusion: MADGEN (contrastive scaffold retrieval + Markov-bridge scaffold decoration), DiffMS (formula-fixed heavy atoms, discrete adjacency diffusion, encoder pretrained on fingerprints, decoder pretrained on 2.8 M fingerprint-structure pairs).
- Sec. 4: datasets, synthetic data, splitting (Murcko scaffold, Murcko histograms, Butina, Spectral Split, LoHi, DataSAIL, MCES), and proposed instrument-aware splits (cross-instrument, collision-energy extrapolation, precursor-dominated stratification).
- Sec. 5: metrics (formula accuracy, validity/novelty/uniqueness/diversity, top-k exact match, top-k max Tanimoto, Fraggle, MCES).
- Sec. 5.7 and 6.2: recommended protocol.
  - Report top-k formula accuracy, top-k SMILES exact match, top-k max Tanimoto (stating the fingerprint), and, where feasible, top-k max Fraggle and min MCES, at k = 1, 5, 10.
  - Use MCES or scaffold splits.
  - Always state whether the formula is oracle or predicted and which tool predicted it, plus instrument, adducts and CE.
  - Minimum preprocessing: ion-mode/adduct filtering, noise removal and top-N peaks, m/z recalibration, intensity normalisation, optional deisotoping.

## Data

The review's dataset inventory (Table 2 and Sec. 4.1; secondary):

| Name | Purpose | MS/MS spectra | Molecules | Type |
|---|---|---|---|---|
| NIST23 | library | ~2.4 M | ~52 k | commercial |
| GNPS Spectral Library | library | ~2.6 M | ~50 k | free |
| MassSpecGym | library / benchmark | ~230 k | ~29 k | free (MIT) |
| NPLIB1 | benchmark | ~8 k | ~7 k | free |

The text also cites mzCloud (~1.7 M spectra, 32 k molecules) and METLIN (~3 M spectra, 935 k molecules), and GeMS (~700 M unannotated spectra; GeMS-A10 ~24 M).

Forbidden-data flags relevant to us, from the review's own descriptions:
- NPLIB1 (used as "CANOPUS" by DiffMS, MADGEN, MSAnchor, OMG and others) contains NIST2020 spectra (Sec. 4.1: "8030 positive-mode MS/MS spectra representing 7131 molecules sourced from NIST2020, GNPS, and MoNA"). AGENTS.md forbids NIST even for priors or validation, so models trained on NPLIB1 must not be used, and NPLIB1 numbers are only a reference.
- The GNPS library "consolidates ... HMDB" spectra (Sec. 4.1), so GNPS-wide training sets may contain HMDB-derived spectra. Check provenance before training on all of GNPS.
- Table 1 lists NIST20 (Spec2Mol, Mass2SMILES, SpecTUS), NIST08 (MASSISTANT), NIST23 (MADGEN) and HMDB 5.0 (TeFT) as benchmarks or training sources.

## Results

No original results. The review's Table 1 lists model, year, output, architecture, conditioning and benchmark, with no accuracy numbers:

| Model | Year | Output | Architecture | Conditioning | Benchmark |
|---|---|---|---|---|---|
| MassGenie | 2021 | SMILES | Transformer | None | GNPS, CASMI 2017 |
| MSNovelist | 2022 | SMILES | CSI:FingerID + LSTM | Formula | GNPS, CASMI 2016 |
| MS2SMILES | 2023 | SMILES | LSTM | Formula | GNPS, CASMI 2016 |
| Spec2Mol | 2023 | SMILES | CNN encoder + GRU decoder | MW (re-ranking) | NIST20 |
| MS2Mol | 2023 | SMILES | Transformer (BART-style) | Optional formula | CASMI 2022 |
| Mass2SMILES | 2023 | SMILES | Transformer + TCN | None | GNPS, NIST20, CASMI 2022 |
| TeFT | 2024 | SMILES | Transformer + fragment-tree re-ranking | Fragment tree (re-ranking) | GNPS, HMDB 5.0, MoNA, CASMI 2017 |
| SpecTUS | 2025 | SMILES | Transformer (BART) | None (EI-MS) | NIST20, SWGDRUG, Cayman, MoNA |
| MASSISTANT | 2025 | SELFIES | MLP | None (EI-MS) | NIST08 |
| MADGEN | 2025 | Graph | Contrastive encoder + GNN + graph Transformer | Scaffold, formula | NIST23, CANOPUS, MassSpecGym |
| DiffMS | 2025 | Graph | Transformer + graph diffusion | Formula | CANOPUS, MassSpecGym |
| OMG | 2025 | SMILES | RNN | Formula | CANOPUS, MassSpecGym |

Secondary numbers quoted in the text, checked against the primary papers where we have them:

| Claim in review (section) | Conditioning | Primary-source check |
|---|---|---|
| DiffMS ~4.1% top-10 on MassSpecGym (Abstract, 3.4, 6.1, 7) | MIST-CF predicted formula, 100 samples ranked by frequency, MCES split | Matches DiffMS Table 3 (4.10% with MIST-CF formula). With the true formula it is 4.25% (DiffMS Table 1/3), which the review also cites in 6.7 ("4.25% to 4.1%") |
| DiffMS top-1 2.30% MassSpecGym, 8.34% NPLIB1 (4.2) | true formula | Matches DiffMS Table 1 |
| MADGEN top-10 12.4% with oracle scaffold vs 1.54% predicted, MassSpecGym (3.4, 6.1, 6.7) | oracle vs predictive scaffold retriever, formula given | Matches MADGEN Table 2 (oracle 10.5% top-1 / 12.4% top-10; predictive 1.31% / 1.54%) |
| MSNovelist ~45% top-k (3.2, 6.1, 7) | CSI:FingerID fingerprints + SIRIUS formula, GNPS/CASMI-style evaluation | MSNovelist abstract: correct structure retrieved for 45% and ranked first for 25% (full/msnovelist.md). The review calls this leakage-inflated; that is the review's interpretation |
| MS2SMILES 45.1% top-10 (3.2) | formula given, GNPS splits | not checked (MS2SMILES not in our library) |
| Forward models on NIST20 retrieval top-1: FraGNNet 30.3%, ICEBERG 27.9%, MassFormer 20.4%, NEIMS 19.9% (4.2) | NIST20 retrieval benchmark (FraGNNet paper's setup, presumably) | not checked here; see fragnnet.md and iceberg.md |

The abstract says "We demonstrate that explicitly conditioning ... on a molecular formula significantly improves exact-match accuracy". That demonstration consists of the citations above (MS2Mol, DiffMS); there is no new experiment.

## Limitations and caveats

- No experiments, no re-evaluation: "critical analysis" here means comparing published numbers. The leakage claim about MSNovelist and MS2SMILES is plausible but not tested by the authors.
- Literature coverage stops around 2025. It does not mention MSAnchor, MS-BART, MS-GPT, FlowMS, MSFlow, FOAM, MARLIN, test-time tuning, MassSpecGym-in-the-Wild, or other 2025-2026 work, so its "state of the art" (DiffMS 4.1% top-10) is outdated.
- Mixes paradigms in places: it compares MADGEN's oracle-scaffold numbers with DiffMS's predicted-formula numbers, while noting itself that such cross-paradigm comparisons are "meaningless".
- Some descriptions are loose or unverifiable from the review alone. Example: Sec. 4.2 says OMG approximates a candidate's spectrum "as a weighted sum of two learned predictors" via ESP. Our omg.md describes OMG as ranking with JESTR or ESP and does not confirm this; check the primary sources before relying on it.
- Table 1 has no accuracy column, so it cannot be used for a quantitative comparison.

## Relevance to CASMI

- Useful as a map of the field and as an evaluation checklist, not as a source of methods. Its protocol (report oracle vs predicted formula, k = 1/5/10, max Tanimoto, MCES) matches what we should report for any generator we add: our formula is effectively known (98-100% top-1), so "formula given" numbers are the relevant ones.
- The core tension it identifies applies directly to us. Scaffold-conditioned generation is strong with a correct scaffold (MADGEN oracle 12.4% top-10 on MassSpecGym) and weak without it (1.54%). Our retrieval top-20 is a plausible scaffold source: the nearest retrieved candidate has median Tanimoto 0.64 to the truth, which is far closer than what MADGEN's contrastive retriever achieves (13.2-40.3% scaffold accuracy). That favours "decorate or edit retrieved candidates under the known formula" over pure formula-conditioned generation, which tops out around 4% top-10 on MassSpecGym.
- Absolute de novo numbers are tiny relative to our MRR@25 scale. A generator is worth adding only as a source of extra candidates that our forward/inverse reranker then scores, not as a ranker.
- Data warnings matter for us: NPLIB1 contains NIST2020 spectra, and GNPS includes HMDB-sourced spectra. Do not train or validate on them.
