# DreaMS: Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS

| | |
|---|---|
| Authors, venue, year | Roman Bushuiev, Anton Bushuiev, Raman Samusevich, Corinna Brungs, Josef Sivic, Tomáš Pluskal (IOCB Prague / CIIRC CTU). Nature Biotechnology, published online 23 May 2025 (print 44, 630–640, 2026, per a later citation); preprint ChemRxiv 2023 (10.26434/chemrxiv-2023-kss3r) |
| Links | [DOI 10.1038/s41587-025-02663-3](https://doi.org/10.1038/s41587-025-02663-3) (open access) / [code](https://github.com/pluskal-lab/DreaMS) (MIT) / [weights, Zenodo 10997887](https://zenodo.org/records/10997887) (CC-BY-4.0: `ssl_model.ckpt`, `embedding_model.ckpt`) / [GeMS on Hugging Face](https://huggingface.co/datasets/roman-bushuiev/GeMS) (card license: MIT) |
| Full text | [full/dreams.md](full/dreams.md) |
| Task | pretraining (self-supervised spectrum encoder), plus fine-tuned spectral similarity, fingerprint prediction (retrieval), property prediction and fluorine detection |
| Input → output | MS/MS peaks (top 60 for pretraining, top 100 for fine-tuning) + precursor m/z → 1,024-D spectrum embedding (precursor token) → task heads |

## Claim in one paragraph

The authors mined GeMS from the GNPS part of MassIVE: up to 714 M unannotated positive-mode MS/MS spectra,
quality-filtered and LSH-deduplicated into nested subsets. They pretrained a 116 M-parameter transformer on the
24 M-spectrum GeMS-A10 subset with two BERT-style objectives: masked peak m/z prediction, framed as
classification over 20,000 bins, and pairwise retention-order prediction. Linear probes show molecular
substructure information (MACCS bits) emerging during pretraining. The zero-shot embedding beats MS2DeepScore
on correlation with Tanimoto. Fine-tuned end to end with small heads, the model reports state of the art on
spectral similarity and library retrieval, on par with or slightly above MIST on NPLIB1 fingerprint retrieval
(top-1 32.7 vs 29.4/30.7), and better molecular-property and fluorine prediction. It is used to embed 201 M
spectra into a 3-NN graph, the "DreaMS Atlas". The paper reports no MassSpecGym retrieval and no
pretrained-vs-scratch fine-tuning comparison.

## Method

- **Peak tokens** (Methods, PeakEncoder, Eqs. 2–5):
  - Each peak is (m/z, relative intensity). A precursor token (precursor m/z, artificial intensity 1.1) is
    prepended, is never masked, and serves as the spectrum embedding.
  - m/z is encoded with fixed "mass-tolerant" Fourier features: 1,000 low frequencies (1/m for integer masses
    up to m_max = 1,000) plus 5,000 high frequencies (down to m_min = 1e-4) for the decimal part, so B = 6,000.
    These pass through FFN_F (d_m = 980). A shallow FFN_P on the raw (m/z, intensity) is concatenated
    (d_p = 44 in Methods; Supplementary Table 3 bolds 24), giving d = 1,024.
  - No positional encoding is used, because the peaks form a set.
- **Encoder** (SpectrumEncoder, Eq. 6):
  - 7 pre-norm transformer layers, 8 heads, no linear biases, ReLU, 116 M parameters in total (Main text).
  - Graphormer-style attention bias: a term summing the element-wise differences of the two peaks'
    Fourier features is added to q_i·k_j. This lets the model attend to neutral losses without extra tokens.
- **Pretraining objective** (Eqs. 7, 10–13):
  - Loss: L = 0.8 L_mass + 0.2 L_order.
  - L_mass: 30 % of peaks are sampled in proportion to intensity, their m/z is set to −1 while intensity is
    kept, and the masked m/z is predicted as a 20,000-way classification over 0–1,000 Da (0.05 Da bins).
    The ablation caption mentions focal loss γ = 5.
  - L_order: two spectra from the same LC–MS/MS run are paired, and binary cross-entropy predicts which elutes
    first from the concatenated precursor embeddings.
  - Augmentation: with probability 0.2, a random shift in (0, 50) is added to all m/z values of a spectrum, to
    force relational rather than absolute-mass reasoning (helps with adducts).
  - Selected hyperparameters (Supplementary Table 3, bold): lr 1e-4, 5,000 warmup steps, batch 4,096,
    dropout 0.1, no weight decay, deterministic mask sampling, fp32.
  - Compute: 48 h of pretraining on 8 A100 or 4 MI250X GPUs (Methods).
- **Fine-tuning**: the whole network is fine-tuned end to end with linear heads on the precursor token. The
  exception is fingerprints, which use a DeepSets head over all peak states (4,096 bits; Eq. 9) and a
  cosine-similarity loss (Eq. 16).
  - Spectral similarity: triplet margin loss with margin Δ = 0.1 (Eq. 14). The negative is a different
    molecule within 0.05 Da of the anchor; the positive is the same 14-character InChIKey.
  - Properties: MSE on 11 min-max-scaled properties (Eq. 17).
  - Fluorine: focal BCE with α = 0.8, γ = 0.5 (Eqs. 18–19).
- **Validation split for fine-tuning: "Murcko histograms"** (Algorithms 3–4). Each molecule's Murcko scaffold
  becomes a histogram over rings, keyed by the number of neighboring rings and linkers. Validation molecules
  are moved to training if the ring-only histogram distance is below 5. This applies only when both molecules
  have at least 4 rings; otherwise the histograms must be identical. The split roughly halves mean
  train–validation Tanimoto relative to InChIKey-disjoint splits (Extended Data Fig. 4b; figure).
- **Inference cost**: about 1 h per 1 M spectra on one A100, about 7 h on an M1 MacBook (Results). The Methods
  separately gives 1.2 M embeddings/h on 8 A100s.

## Data

- **GeMS (pretraining, unlabelled)**: MassIVE datasets with the "GNPS" prefix, snapshot as of November 2022.
  - Raw scale: 4,467 datasets, 338,649 files, 249,422 of them with MS/MS, 814 M spectra; 714 M remain after
    removing invalid spectra.
  - Quality filters (Supplementary Table 1):
    - estimated instrument accuracy (Algorithm 1)
    - positive polarity only
    - charge 1
    - precursor and maximum m/z ≤ 1,000 Da for A (1,500 for B and C)
    - centroided spectra only (Algorithm 2)
    - at least 3 peaks above 10 % intensity
    - intensity amplitude ≥ 20
  - Subset sizes before LSH clustering: GeMS-A 43.1 M, GeMS-B 101.1 M, GeMS-C 202.4 M spectra. The text rounds
    these to 42 M / 100 M / 201 M.
  - Instruments: 97 % of GeMS-A is Orbitrap; GeMS-C is 52 % Orbitrap and 41 % QTOF.
  - Deduplication: LSH random projections over 1-Da bins. The text says 64 hyperplanes in one place and 30 in
    the benchmarking section. Clusters are capped at 1, 10 or 1,000 spectra.
  - The training set GeMS-A10 is 24 M spectra (Methods, Hyperparameters). GeMS-C1 is 79 M cluster
    representatives (Fig. 2c caption; 76 M in the Atlas section).
  - Unlabelled, with no structures. There is no NIST content, but provenance is raw user uploads to MassIVE
    under the dataset terms; the Hugging Face card says MIT.
- **Labelled fine-tuning and evaluation data:**
  - Spectral similarity: trained on MoNA only (Murcko-histogram split; [M+H]+, 60 eV, A-quality; about 25,000
    spectra, 5,500 InChI connectivity blocks). Evaluated on NIST20 (A-quality, with InChIKey blocks seen in
    MoNA removed): about 82,000 pairs for the Tanimoto/MCES correlation and about 750,000 pairs for the 10-ppm
    retrieval AUROC.
  - Fingerprint: MIST's CANOPUS/NPLIB1 benchmark (about 8,000 spectra, 7,000 molecules; PubChem same-formula
    candidates). **NPLIB1 contains NIST20-derived spectra** (per JESTR/MIST).
  - Properties: MoNA + NIST20 Murcko-histogram splits (439,927 / 43,040 train/val spectra, 25,476 / 2,454
    molecules).
  - Fluorine: trained on MoNA + NIST. Tested on an in-house set of 17,052 [M+H]+ Orbitrap spectra (3,900
    spectra / 1,175 fluorinated molecules; 13,152 / 4,055 non-fluorinated), MassIVE MSV000094528.
  - Pretraining diagnostics:
    - Linear probing used 6,000 examples from the NIST20 + MoNA Murcko split.
    - The pretraining ablations and hyperparameter selection (Extended Data Fig. 3) were scored on 5,000
      NIST20 spectrum pairs.
  - DreaMS Atlas: includes NIST20 and MoNA nodes (79,000 merged spectra from 819,000 library entries).
- **NIST verdict for us.** The released self-supervised weights were trained on GeMS only, so no NIST spectra
  were in the gradient. However:
  - Their architecture and hyperparameters, and plausibly their checkpoint, were selected by NIST20-based
    metrics (Extended Data Fig. 3: "maximum values ... through the course of pre-training" on NIST20 pairs).
  - The fine-tuned `embedding_model.ckpt` was trained on MoNA, with NIST20 as its evaluation set. The paper says
    fine-tuning halts on validation spectra but does not state which set drives early stopping for this task.
  - Under AGENTS.md ("never ... even for features, priors or validation"), even the SSL checkpoint is a
    gray-area artifact whose selection touched NIST. The user must decide before we use it. The fingerprint,
    property and fluorine heads are out regardless (NPLIB1 / NIST20 training).

## Results

Most comparisons in Fig. 4 are plots without numbers in the text. Only text-stated or tabulated numbers are
given here.

**Fingerprint retrieval on NPLIB1** (Extended Data Table 1, MIST CANOPUS benchmark). Top-k accuracy in %;
candidates are PubChem molecules with the same formula; 14-character InChIKey matches count as positive. A
single run.

| Method | Top 1 | Top 5 | Top 10 | Top 20 | Top 50 | Top 100 | Top 200 | Cos. sim. |
|---|---|---|---|---|---|---|---|---|
| FFN fingerprint | 17.309 | 37.121 | 45.611 | 54.634 | 63.946 | 71.329 | 77.359 | 0.537 |
| FFN contrastive | 20.632 | 44.996 | 54.389 | 63.536 | 75.062 | 80.558 | 86.095 | - |
| MIST fingerprint | 29.368 | 55.332 | 63.536 | 72.231 | 80.476 | 85.726 | 89.418 | 0.695 |
| MIST contrastive | 28.384 | 55.373 | 65.217 | 72.970 | 81.255 | 85.480 | 89.377 | - |
| MIST contrastive + fingerprint | 30.703 | 58.120 | 68.927 | 75.709 | 84.094 | 87.916 | 92.355 | - |
| DreaMS fingerprint | 32.731 | 59.352 | 67.719 | 75.390 | 82.404 | 87.121 | 90.771 | 0.646 |

The authors call this "a proof of concept ... rather than a production-ready fingerprint predictor" (Methods),
citing NPLIB1's small size.

**Other text-stated numbers**

- **Fluorine** (Fig. 4h–i, text): DreaMS reaches precision 0.91 at recall 0.57. SIRIUS 5.6.3 does not exceed
  precision 0.51. With thresholds 0.46 and 0.75 giving 90 % precision for each class, 95 % of test spectra get
  confident predictions.
- **Embedding linearity** (Extended Data Fig. 1d, text): k-NN majority-vote accuracy for 2D InChIKey on 100,000
  NIST20 spectra, in the 1,023-D affine PCA subspace of the self-supervised embeddings, is 0.865 for k = 3 and
  0.999 for k = 1.
- **Linear probe** (Methods): MACCS-bit precision rose from 0.81 to 0.84 during pretraining while recall
  increased. The recall values are figure-only (Fig. 3c).
- **Spectral similarity** (Fig. 4a–c, Extended Data Fig. 5): zero-shot DreaMS cosine beats MS2DeepScore on
  Pearson correlation with Morgan Tanimoto and with MCES. Fine-tuned DreaMS beats MS2DeepScore and 44 classic
  similarity measures on 10-ppm library retrieval AUROC and on analog search. All values are figure-only.
- **Properties** (Fig. 4f–g): better than MS2Prop (reimplemented) and XGBoost on Bertz complexity and 10 other
  properties. Figure-only.
- **DreaMS Atlas**:
  - 201 M GeMS-C spectra are represented by 34 M nodes after LSH plus 0.9-similarity BFS merging. About 33 %
    of nodes are multi-spectrum clusters, and the largest cluster has 393,000 spectra from 23,000 runs.
  - 67 % of edges have similarity above 0.8, and 99.7 % of nodes are in one connected component.
  - The median shortest path to a library node is 6 edges, against 7 for a random node set of the same size.
    The median minimum similarity along those paths is 0.65 vs 0.74 (Mann–Whitney P < 0.05).

**Data-scaling and pretraining ablations** (Extended Data Fig. 3; bar charts only, no numbers in the text).

- **Metric**: Pearson correlation of embedding cosine or Euclidean similarity with Morgan Tanimoto on 5,000
  NIST20 pairs. Each bar is the maximum over pretraining.
- **(a) Data.** "Performance of pre-training consistently increases with the amount of high-quality clustered
  spectra from GeMS-A10" (subsets of GeMS-A10 of increasing size; the bracketed sizes are in the figure only).
  It "deteriorates when including more loosely clustered spectra (GeMS-A1000 and GeMS-A) or lower-quality
  spectra (GeMS-B)". Methods: the 24 M GeMS-A10 beats GeMS-A1000 and GeMS-B, which hold up to 100 M spectra.
  The authors conclude that "data quality appears to be more critical than data scale".
- **(b) Peaks.** Keeping 60 peaks beats 30.
- **(c) Architecture.**
  - Mass-tolerant Fourier features followed by a deep FFN matter. Binned or tokenized m/z, random Fourier
    features, sinusoidal embeddings and a 2-layer FFN are all worse.
  - 1,024-D embeddings and m/z-shift augmentation help.
- **(d) Loss.** Classification instead of regression for masked m/z has "a critical impact". Mask fraction,
  retention order and intensity-proportional masking help less.

There is **no reported ablation of downstream fine-tuned performance with vs without pretraining, nor vs
pretraining-set size**. All scaling evidence is on the zero-shot Tanimoto-correlation proxy, evaluated on NIST20.

**MassSpecGym retrieval** is not reported in the paper; the Methods only promise future MassSpecGym reporting.
The official leaderboard CSV (pluskal-lab/MassSpecGym `results/retrieval*.csv`, checked 2026-10) has no DreaMS
entry. Third-party numbers:

- **MassSpecGym in the Wild audit** (arXiv 2606.19624, Table 3, formula-known track, 99.9 % CIs omitted).
  Setup: DreaMS encoder with only its last 2 layers trained, an 8-block MLP adapter, a frozen ChemBERTa-2
  molecule encoder, and bidirectional InfoNCE. Results are hit@1 / @5 / @20 / MCES@1:
  - Original candidates: **82.41 / 92.57 / 97.41 / 2.86**. This is inflated: the model exploits the
    non-canonical SMILES of the true molecule.
  - Corrected, with uniform RDKit canonicalization: **6.70 / 19.82 / 40.62 / 13.13**.

  For comparison, on the same track JESTR scores 11.82 / 33.48 / 61.46 and MIST 9.57 / 22.11 / 41.12. This is
  a weak test of DreaMS as an initializer, because the molecule side is frozen ChemBERTa.
- **SpecBridge** (Hassoun lab, arXiv 2601.17204), a fine-tuned DreaMS aligned to ChemBERTa, reported 84.7 %
  Recall@1. It was **withdrawn** ("problem in the preprocessing/evaluation pipeline"), consistent with the
  canonicalization shortcut above. Its pretrained-vs-random-init ablation should not be relied on either.

## Limitations and caveats

- Scaling claims rest on a zero-shot NIST20 Tanimoto-correlation proxy, read from bar charts. No downstream
  retrieval curve vs pretraining-data size is reported, and no from-scratch fine-tuning baseline either. The
  benefit of pretraining for a supervised retrieval model with millions of labels is therefore unmeasured.
- The NPLIB1 fingerprint result is a single small benchmark. The authors themselves caveat it, citing the
  MIST reusability report. The DreaMS gain over MIST contrastive + fingerprint is +2.0 points at top-1 and
  +1.2 at top-5, but reversed at every k from 10 to 200 (for example 75.390 vs 75.709 at top-20).
- Positive mode only, singly charged, ≤1,000 Da m/z for GeMS-A. Larger natural products (above 1,000 Da) and
  negative mode are outside the pretraining distribution. The authors list negative mode and MS1/isotope
  information as gaps.
- Only 60 peaks in pretraining (100 in fine-tuning). Peak intensities are given as raw relative values to
  FFN_P; no sqrt or log transform is described.
- GeMS is uncurated user uploads; its quality is estimated, not verified. The suggested Atlas biology
  (psoriasis and azoxystrobin) is hypothesis generation, not validation.
- There are small internal inconsistencies: d_p 44 vs 24, LSH 64 vs 30 hyperplanes, GeMS-C1 76 M vs 79 M, and
  the throughput figures.
- Possible overlap with CASMI: GeMS (MassIVE GNPS, Nov 2022 snapshot) could contain raw spectra of compounds
  or studies later used in CASMI. CASMI 2026 data acquired after 2022 would not be included. This is
  unverified.

## Relevance to CASMI

- **Architecture is already close to ours.** v3_frag's spectrum tower also uses Fourier m/z features and
  neutral-loss information. The difference is that we use explicit neutral-loss features, while DreaMS uses a
  Graphormer pairwise Fourier-difference attention bias. DreaMS's ablations (Extended Data Fig. 3c) support
  two choices that are cheap to test in our tower:
  - fixed integer-plus-decimal Fourier frequencies down to 1e-4 Da, followed by a deep FFN, instead of
    learned or log-spaced frequencies
  - a pairwise m/z-difference attention bias

  Their m/z-shift augmentation (+U(0, 50) Da, p = 0.2) is another untried idea for adduct robustness. Note that
  ours keeps 128 peaks with sqrt intensity, against their 60/100 with raw intensity.
- **DreaMS as an initializer for our spectrum tower.**
  - Size and cost: DreaMS is 7×1,024 with 116 M parameters, against our 6×384. Swapping it in means a much
    bigger tower; T4 inference cost is fine for CASMI-scale queries. The CC-BY weights are usable
    license-wise.
  - Expected value: our supervised set (2.18 M spectra, 270 k molecules, with 15 same-formula decoys) dwarfs
    the 25 k-spectrum MoNA fine-tune where DreaMS showed its advantage. Self-supervised pretraining typically
    matters most when labels are scarce, and the paper has no evidence about the high-label regime. The only
    MassSpecGym-style retrieval test (audit, corrected) is weak at 6.70 % formula-track hit@1, though that
    setup froze most of the encoder and used ChemBERTa.
  - Prediction: a modest gain at best on scaffold-novel CASMI natural products, possibly zero after our
    forward rerank. LeJEPA molecule-tower pretraining and the mined hard decoys behaved this way in
    ABLATIONS.md.
- **The provenance blocker comes before any experiment.** NIST20 drove DreaMS's hyperparameter and checkpoint
  selection, and the fine-tuned embedding checkpoint is evaluated on NIST20. AGENTS.md also lists only
  PubChem, COCONUT, LOTUS and the competition data as allowed, and GeMS/MassIVE is not on that list. Using the
  DreaMS weights, or pretraining on GeMS ourselves, needs an explicit user ruling.
- **If GeMS is allowed**, the cleaner route is our own masked-peak pretraining of our tower on GeMS-A10 (24 M
  spectra), with no NIST in the loop and our own validation. The paper's strongest transferable lessons are:
  - quality-filtered, LSH-deduplicated data at about 10 spectra per cluster beats 4x more loosely clustered
    data
  - masked m/z works far better as a classification target than as regression
- **Murcko-histogram split.** This is a stricter scaffold-family split than InChIKey-disjoint. It may be a
  better proxy for "candidates share the truth's scaffold but the truth is novel" validation than random
  splits.
- **Retention order.** Retention order as an auxiliary signal is irrelevant for us unless CASMI provides RT.
