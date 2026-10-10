# Test-time tuning (TTT-MSMS): Test-Time Tuned Language Models Enable End-to-end De Novo Molecular Structure Generation from MS/MS Spectra

| | |
|---|---|
| Authors, venue, year | Laura Mismetti, Marvin Alberts, Andreas Krause, Mara Graziani (IBM Research Zurich, ETH Zurich, NCCR Catalysis, Univ. Zurich). arXiv v1 27 Oct 2025, v2 16 Jan 2026. This entry follows v2. Venue: the arXiv page states none. OpenReview lists the paper as a poster at two ICLR 2026 workshops: AI4Mat (forum jRkxzpU1Ux, the PDF 435aacca... named in the brief) and FM4Science (forum iUNLJK9oSj). It is not an ICLR 2026 main-conference paper. |
| Links | arXiv https://arxiv.org/abs/2510.23746 ; code https://github.com/rxn4chemistry/MultimodalAnalytical/tree/ttt-msms (MIT) ; checkpoints https://huggingface.co/laura-mismetti/ttt-msms and Zenodo 22961942 (OpenMDW-1.0, uploaded 2026-09-28) ; pretraining data https://rxn4chemistry.github.io/multimodal-spectroscopic-dataset/ (Zenodo 14770232) |
| Full text | [full/testtime-tuning.md](full/testtime-tuning.md) (v2) |
| Task | de novo generation (end-to-end spectrum + formula to SMILES), with transductive test-time tuning |
| Input → output | Peak list as text ("m/z intensity" pairs) + molecular formula → SMILES; beam/rejection-sampled top-10 |

## Claim in one paragraph

The model is a roughly 150M-parameter text-to-text transformer encoder-decoder. Its input is the MS/MS peak list written as text plus the molecular formula, and it outputs a SMILES string. An auxiliary MLP head on the encoder predicts a 128-bit Morgan fingerprint. The model is pretrained on about 4M simulated spectra (CFM-ID 4.0, ICEBERG and SCARF) of about 790k USPTO molecules. It is then adapted to experimental data in one of two ways: ordinary fine-tuning, or "test-time tuning" (TTT). TTT predicts fingerprints for the unlabelled test spectra, clusters them, retrieves the nearest labelled training spectra in predicted-fingerprint space, and takes gradient steps only on those retrieved neighbours. The v2 headline is top-1 exact match of 3.16% on full MassSpecGym (TTT) and 12.88% on the authors' own NPLIB1 split (TTT starting from the fine-tuned model). On the DiffMS-filtered splits, TTT reaches 13.95% (NPLIB1-DiffMS) and 2.93% (MassSpecGym-DiffMS), against DiffMS's reported 8.34% and 2.30% (Table 1). TTT beats plain fine-tuning on MassSpecGym (3.16% vs 1.13% top-1), where fine-tuning falls below zero-shot (1.89%). On NPLIB1, TTT and fine-tuning are roughly equal (Table 2).

## Method

- **Representation (Sec. 5.2, App. B, Fig. 6).** Spectra are normalised to a base peak of 100, and peaks with intensity below 1 are dropped. Each peak becomes a "m/z intensity" text pair (e.g. "198.0 31.3 241.9 56.0 ..."). The formula string is appended. The decoder emits canonical SMILES.
- **Architecture (App. B).** About 150M parameters: 6 encoder and 6 decoder layers, d_model 1024, 8 heads, FFN 2048, gated linear units, post-layer norm and "multimodal normalisation" (IBM's MultimodalAnalytical framework). v1 described it as "based on the facebook/bart-base backbone" (v1 Sec. 4.2). The output vocabulary/tokenisation of SMILES is not detailed.
- **Fingerprint alignment (Sec. 5.3, Eq. 1).** An MLP on the encoder outputs predicts a 128-bit Morgan fingerprint (App. A: RDKit, size 128). Loss L = L_CE(SMILES) + lambda * L_BCE(fingerprint), with lambda = 0.1 for pretraining and 1 for fine-tuning (Table 5). The fingerprint logits are used only to select data for TTT. They are not used to rank candidates.
- **Formula use.** The formula is a model input. Sec. 5.4 says decoding is formula-constrained: at each step, tokens that would violate the formula are removed. Sec. 5.5 says rejection sampling generates 50 SMILES and keeps the first 10 that pass validity checks. The released code (commit "fix: rejection sampling modes and guided formula constraint", 2026-09-28) and the HF model card differ from this. They default to `guided_generation=False` ("as in the paper") with `rejection_sampling=formula`, i.e. beam search followed by keeping only valid candidates whose formula matches. So in the evaluated pipeline the formula appears to act as a filter, not as a hard decoding constraint. The paper and code disagree, and the summary cannot tell which variant produced the tables. Ranking is the decoder's own beam/sample order. There is no reranker.
- **Optimisation (App. B).** AdamW (0.9, 0.999), no weight decay, exponential LR decay. LR 1e-4 for pretraining and 5e-5 for FT and TTT. Gamma is 0.95 for PT/FT and 0.995 for TTT. Batch size is 16 for PT and 32 for FT. Pretraining runs up to 200 epochs with early stopping on validation token accuracy, typically about 60 epochs (v1 said about 80). Fine-tuning runs 20-30 epochs.
- **Test-time tuning, v2 procedure (Sec. 2, 5.6, 5.7, App. C.2, App. D, Table 8).**
  1. Starting point: the pretrained model (PT), or the fine-tuned model (FT) for the "TTT-FT" rows.
  2. Predict fingerprint logits for all **unlabelled test spectra** (spectrum + formula only). Run k-means over the test-set fingerprints.
  3. For each cluster in turn, take the test point closest to the centroid. Retrieve a batch of labelled training points from the candidate pool by cosine similarity in fingerprint-logit space.
  4. Take one gradient step (SMILES CE + fingerprint BCE) on that batch, updating the encoder-decoder and the fingerprint head.
  5. Refresh the pool embeddings/fingerprints periodically. The number of iterations equals the number of clusters.
  6. Final hyperparameters (Table 8):

     | Setting | Cluster count | Batch (points retrieved per test representative) | Embedding-update period ("# epochs") |
     |---|---|---|---|
     | NPLIB1-Full | 1000 | 128 | 20 |
     | MassSpecGym | 500 | 64 | 50 |
     | Extended NPLIB1 | 1000 | 256 | 100 |

  The candidate pool is the benchmark's training set. In "Extended" TTT on NPLIB1 it is the NPLIB1 training set plus MassSpecGym spectra (Sec. 3.5). The selected set grows to about 15,000 points (nearly the whole NPLIB1 pool) and keeps growing on MassSpecGym (App. C.2, Fig. 7).
- **What TTT does and does not use.** Test **labels** are never used. Test **inputs** (spectra and formulas of the whole test set) are used, transductively, to choose which training examples to train on. One model is adapted once for the whole test set; it is not adapted per spectrum. The adapted model therefore depends on the composition of the test set. Hyperparameters (cluster count, batch size, update period) were chosen from ablations "performed on the full versions of the datasets" (App. D, Fig. 8). Fig. 8 is captioned "Performances of the test-time tuned models on NPLIB1-Full, MassSpecGym and extended NPLIB1-Full". The paper does not say whether these are validation or test numbers, so test-set tuning of the TTT hyperparameters cannot be ruled out.
- **v1 TTT procedure (v1 Sec. 4.3, App. B), which differs.** Each iteration takes 4 random test points and the 64 most similar training samples per point, giving a batch of 256. Each iteration is one gradient step. Training stops when the set of selected indices stops growing. For large pools, FAISS k-means is run on the **candidate pool**, and the cluster whose centroid is closest to the test set serves as the pool for the next 10 updates, after which clustering is redone.
- **Compute.** The paper gives no GPU type, wall-clock time or cost for pretraining, fine-tuning or TTT. The released `pt.ckpt` file is 1,867,968,220 bytes, which presumably includes optimizer state (not verified).

## Data

- **Pretraining corpus.** Alberts et al. 2024, "Unraveling Molecular Structure: A Multimodal Spectroscopic Dataset for Chemistry" (arXiv 2407.17492). It has 794,386 entries and 789,328 unique SMILES. Each entry has 5 simulated positive-mode [M+H]+ spectra: CFM-ID 4.0 at 10/20/40 eV, ICEBERG and SCARF, for 3,971,930 spectra in total (App. A, Table 4). After preprocessing, spectra keep at most 31 peaks (CFM-ID), 300 (SCARF) or 595 (ICEBERG).
  - Molecules come from the USPTO reaction dataset (patents). Per the dataset paper, they are "biased towards synthesisable molecules with applications in industry ... may not perform as well on ... natural products".
  - Simulators: CFM-ID 4.0 was trained on METLIN (full/cfm-id-4.md). ICEBERG and SCARF use "publically available checkpoints" (dataset paper), with no statement of their training data in the TTT paper. The public SCARF/ICEBERG releases were built on NPLIB1 (see full/scarf.md); this is an inference, not stated in the TTT paper.
  - No NIST, HMDB, NPAtlas or NPASS appears directly. The dataset paper notes that the published SCARF/ICEBERG accuracies came from NIST20-trained models, but that it used the public checkpoints.
- **Contamination of the pretraining set.** The TTT paper (v1 and v2) does not filter benchmark test structures out of the simulated pretraining set.
  - FRIGID (arXiv 2604.16648, Sec. 5.2, App. A.6, Table 11) counts the overlap by 2D InChIKey: **NPLIB1, 122 structures = 14.90% of the test set; MassSpecGym, 1820 structures = 10.37% of the test set**. These are FRIGID's NPLIB1/MassSpecGym test splits, presumably DiffMS-style. 1820/0.1037 is about 17,550, which matches the number of MassSpecGym test spectra, not its 3,170 unique test structures. Likewise, 122/0.1490 is about 819, close to a DiffMS-style NPLIB1 test-spectrum count, not about 700 unique structures. So the counts are most likely test spectra whose structure is in the pretraining set, despite the "structures" label. This is my arithmetic, not FRIGID's statement.
  - FRIGID adds that the simulators "were likely trained on datasets which contain true NPLIB1 and MassSpecGym test structures", and for this reason excludes TTT from its comparison.
  - The repository README and HF model card (both updated 2026-09-28, after FRIGID v1) say the released `pt` checkpoints were pretrained "without the molecules of that benchmark's test set (2D InChIKey matching)" (`sim-wo-msg`, `sim-wo-nplib1`). The paper itself does not say this. It is therefore unknown whether the v2 tables came from decontaminated pretraining. Assume not until the authors say so.
- **Experimental data (Sec. 5.1, App. A, Table 4).** All positive mode. Splits: "Split provided" means the authors used a published split; otherwise they made a 75/5/20 compound-disjoint split.

  | Dataset | Spectra | Unique SMILES | Split provided | Train/val/test spectra | Unique test SMILES | Adducts |
  |---|---|---|---|---|---|---|
  | NPLIB1-Full (Dührkop 2021 SVM training data, GNPS + MassBank; collision energies split into separate spectra) | 19,687 | 8,553 | no; the authors' own split | 14,897/908/3,882 | 1,711 | H+, Na+ |
  | NPLIB1-H+ | 14,532 | 7,131 | no | 10,927/622/2,983 | not given | H+ |
  | NPLIB1-DiffMS (DiffMS split file `canopus_hplus_100_0.tsv`; CHONPSClF only, H+ only, one spectrum per file) | 7,947 | 7,053 | yes | 6,748/396/803 | 701 | H+ |
  | MassSpecGym (official MCES-10 split) | 231,104 | 31,602 | yes | 194,119/19,429/17,556 | 3,170 | H+, Na+ |
  | MassSpecGym-DiffMS (CHONPSClF, H+ only) | 227,341 | 30,640 | yes | 191,216/19,043/17,082 | 3,076 | H+ |

  NPLIB1-Full is therefore **not** the CANOPUS/MIST split used by DiffMS and others. Only the "-DiffMS" rows are comparable to baselines.
- Morgan fingerprints for training are 128-bit (App. A). Forbidden datasets (NIST, HMDB, NPAtlas, NPASS) do not appear directly in pretraining or adaptation, subject to the simulator-training caveat above.

## Results

**Matching and evaluation details (v2).**
- Exact match: the paper does not state whether it compares InChIKey first blocks, full InChIKeys or SMILES. Fig. 3 counts three stereoisomers with Tanimoto 1.0 as not correct, which implies a **stereo-sensitive** exact match (stricter than our first-block matching).
- Top-k: up to 10 valid candidates from 50 generated (Sec. 5.5). The released code's default is beam search followed by formula-match filtering.
- The formula is given as input.
- Evaluation is per spectrum.
- Tanimoto is averaged over valid top-1 predictions ("excluding the invalid SMILES", Sec. 3.6), which flatters it when validity is low (64% on MassSpecGym).
- The fingerprint and MCES settings are not specified.
- All baseline rows are copied from DiffMS (‡), MassSpecGym (*) or MADGEN (†). None were rerun.

**Table 1 (v2): de novo results, formula known.**

| Split | Model | Top-1 acc | Top-1 MCES | Top-1 Tan | Top-10 acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| NPLIB1-Full (own split) | This work (TTT, from PT) | 12.21% | 6.65 | 0.59 | 28.80% | 4.67 | 0.74 |
| NPLIB1-Full | This work (FT) | 12.42% | 6.40 | 0.61 | 30.83% | 4.42 | 0.76 |
| NPLIB1-Full | This work (TTT-FT) | 12.88% | 6.28 | 0.62 | 31.32% | 4.42 | 0.76 |
| NPLIB1-DiffMS | Spec2Mol ‡ | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| NPLIB1-DiffMS | MADGEN † | 1.0% | 70.45 | - | 1.0% | 45.64 | - |
| NPLIB1-DiffMS | MIST + Neuraldecipher ‡ | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| NPLIB1-DiffMS | MIST + MSNovelist ‡ | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| NPLIB1-DiffMS | DiffMS ‡ | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| NPLIB1-DiffMS | This work (FT) | 13.20% | 5.77 | 0.64 | 31.14% | 3.93 | 0.77 |
| NPLIB1-DiffMS | This work (TTT) | 13.95% | 6.07 | 0.63 | 31.38% | 3.96 | 0.77 |
| MassSpecGym (full) | SMILES Transformer * | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MassSpecGym | SELFIES Transformer * | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| MassSpecGym | Random Generation * | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MassSpecGym | This work (TTT) | 3.16% | 11.77 | 0.46 | 6.07% | 9.65 | 0.54 |
| MassSpecGym-DiffMS | MIST + MSNovelist ‡ | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| MassSpecGym-DiffMS | Spec2Mol ‡ | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MassSpecGym-DiffMS | MIST + Neuraldecipher ‡ | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| MassSpecGym-DiffMS | MADGEN † | 0.8% | 74.19 | - | 1.6% | 53.50 | - |
| MassSpecGym-DiffMS | DiffMS ‡ | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MassSpecGym-DiffMS | This work (TTT) | 2.93% | 11.81 | 0.46 | 5.51% | 9.75 | 0.53 |

Caveats on the baseline rows:
- The paper "assume[s]" that the DiffMS-reported baselines were evaluated on NPLIB1-DiffMS (‡ note).
- The MassSpecGym * baselines are copied from the MassSpecGym paper. The paper does not say whether they come from the formula-given ("bonus") challenge or the standard one.
- The DiffMS-reported baselines (‡) used the DiffMS evaluation; this paper's own MCES/Tanimoto settings are not stated. So the 2-3x MCES/Tanimoto "advantage" may partly be an evaluator difference.

**Table 2 (v2): ablation of adaptation strategy, formula known, top-10 from rejection sampling.**

| Split | Setting | Top-1 | Top-5 | Top-10 | Valid SMILES |
|---|---|---|---|---|---|
| NPLIB1-Full | Fine-tuning from scratch (no simulated PT) | 0.62% | 1.98% | 2.09% | 11.86% |
| NPLIB1-Full | Zero-shot PT model | 3.84% | 7.86% | 9.17% | 74.32% |
| NPLIB1-Full | Fine-tuning PT model | 12.42% | 25.91% | 30.83% | 88.01% |
| NPLIB1-Full | TTT from PT | 12.21% | 24.68% | 28.80% | 87.19% |
| NPLIB1-Full | TTT from FT | 12.88% | 26.38% | 31.32% | 89.12% |
| NPLIB1-Full | Extended fine-tuning (from PT) | 7.16% | 26.94% | 34.67% | 92.60% |
| NPLIB1-Full | Extended TTT (from PT; pool = NPLIB1 train + MassSpecGym) | 17.28% | 27.72% | 31.74% | 84.68% |
| MassSpecGym | Fine-tuning from scratch | 0.00% | 0.01% | 0.02% | 14.44% |
| MassSpecGym | Zero-shot PT model | 1.89% | 3.79% | 4.39% | 62.72% |
| MassSpecGym | Fine-tuning (from PT) | 1.13% | 2.46% | 2.93% | 67.80% |
| MassSpecGym | TTT from FT | 1.26% | 2.60% | 3.22% | 67.76% |
| MassSpecGym | TTT (from PT) | 3.16% | 5.39% | 6.07% | 64.31% |

**Table 3 (v2): similarity classes (Tanimoto >= 0.4 "meaningful", >= 0.675 "close") and validity.**

| Split | Model | Top-1 meaningful | Top-1 close | Top-10 meaningful | Top-10 close | Valid SMILES |
|---|---|---|---|---|---|---|
| NPLIB1-Full | TTT-FT | 72.51% | 43.81% | 88.62% | 62.38% | 89.11% |
| NPLIB1-DiffMS | DiffMS ‡ | 27.40% | 12.83% | 46.45% | 22.04% | 100.0% |
| NPLIB1-DiffMS | This work (FT) | 75.00% | 48.13% | 90.11% | 65.37% | 90.24% |
| NPLIB1-DiffMS | This work (TTT) | 72.60% | 43.99% | 91.50% | 65.45% | 89.28% |
| MassSpecGym | This work (TTT) | 55.53% | 9.99% | 76.07% | 17.03% | 64.31% |
| MassSpecGym-DiffMS | DiffMS ‡ | 12.41% | 3.78% | 32.47% | 6.73% | 100.0% |
| MassSpecGym-DiffMS | This work (TTT) | 56.22% | 9.46% | 76.17% | 16.93% | 64.11% |

Validity for this work is measured over the first 10 predictions; for the others it is over all predictions.

**Other results.**
- NPLIB1-H+ (Table 7): FT gives 14.11/27.56/32.89% top-1/5/10; TTT gives 14.61/27.19/32.55%.
- Pretraining-loss ablation (Table 5): lambda = 0.1 on the simulated test set gives top-1 36.02% (vs 34.05% at lambda = 0). Fine-tuning on NPLIB1-Full with lambda = 1 gives 12.42% (vs 11.62% at lambda = 0).
- MassSpecGym breakdown of TTT (Table 6, top-1):
  - Adduct: [M+H]+ 3.92% (80.12% of spectra); [M+Na]+ 0.09%.
  - Instrument: QTOF 5.24%; Orbitrap 2.86%.
  - Precursor mass: 200-400 Da 3.32%, 400-600 Da 4.75%, 600-800 Da 1.39%, >800 Da 0.0%. Validity is 11.32% at 600-800 Da and 0.34% above 800 Da.
  - Unknown collision energy (42.12% of spectra): 1.08%.

**Version history (exact numbers).**

v1 (27 Oct 2025, 16 pp.):
- Abstract: "surpass ... DiffMS on ... NPLIB1 and MassSpecGym by 100% and 20%", and a 62% relative gain over fine-tuning on MassSpecGym.
- Table 1 placed the authors' rows next to DiffMS-reported baselines with no split distinction:
  - NPLIB1, "This work (FT)": 11.90% / 6.70 / 0.59 top-1; 26.71% / 5.00 / 0.72 top-10.
  - NPLIB1, "This work (Extended TTT)*": 16.80% / 6.46 / 0.62; 28.70% / 5.28 / 0.72.
  - MassSpecGym, "This work (TTT)*": 2.77% / 11.87 / 0.45; 4.58% / 10.40 / 0.51.
  - The asterisk means "Intermediate evaluation: model performance assessed at approximately 10% of the training process, prior to convergence".
- v1 Table 2:
  - NPLIB1: zero-shot 3.83%, FT 11.90%, TTT-PT 11.44%, TTT-FT 11.36%, Extended TTT 16.80%.
  - MassSpecGym: zero-shot 1.88%, FT 1.05%, TTT-PT 2.77%.
  - DiffMS (8.34% / 2.30%) is listed in the same table.
- v1 Table 3 close-match rates: Extended TTT 41.56% (top-1) / 53.93% (top-10); MassSpecGym TTT 9.59% / 14.39%.
- v1 NPLIB1 came from Zenodo 8316682. The text gives 8,553 unique molecules, but v1 Table 4 gives 8,226 unique and "H+" only, an internal inconsistency.
- v1 says the extended pool used the MassSpecGym **training set** "while ensuring no overlap with the NPLIB1 test set". v2 says only "combining its original training set with MassSpecGym" and drops the no-overlap statement.

v2 (16 Jan 2026, 22 pp.):
- Adds NPLIB1-DiffMS and MassSpecGym-DiffMS rows (13.95% and 2.93% top-1) and the 3.16% full-MassSpecGym and 12.88% NPLIB1-Full headlines.
- Replaces the TTT algorithm with the test-set k-means version described above.
- Adds Tables 5-8.
- The "2.93% on MassSpecGym-DiffMS" number named in the brief is the v2 Table 1 row. Note that 2.93% is also, by coincidence, the v2 fine-tuning top-10 on full MassSpecGym (Table 2).

OpenReview workshop versions (AI4Mat and FM4Science): the abstracts match v2 verbatim (3.16% / 12.88%; 27% and 67% over baselines). Their PDFs could not be fetched (browser challenge), so any difference from v2 is unknown.

## Limitations and caveats

- **Pretraining contamination.** As above: 14.90% (NPLIB1) and 10.37% (MassSpecGym) test-structure overlap with the simulated pretraining set (FRIGID Table 11). The simulators may also have been trained on test structures. Neither version of the paper decontaminates. Only the post-hoc README (Sep 2026) claims the released checkpoints are decontaminated, without new numbers. The zero-shot rows (3.84% NPLIB1, 1.89% MassSpecGym) and every downstream row may be inflated by memorised test molecules.
- **Transductive use of the test set.** TTT clusters the whole test set and adapts one model to it. No test labels are used, but the result depends on having the full test batch in advance. Hyperparameters may have been tuned on test-set performance (Fig. 8 wording).
- **Extended pool.** The extended pool for NPLIB1 adds MassSpecGym spectra. MassSpecGym and NPLIB1 both derive largely from GNPS, and v2 does not state that NPLIB1 test structures were removed from that pool (v1 did). The 17.28% headline should be treated as possibly leaky.
- **Split comparability.** The NPLIB1-Full split is the authors' own random compound-disjoint split, not the standard split. Only the "-DiffMS" rows compare like-for-like, and even those rely on baseline numbers copied from DiffMS. The paper notes that this split "assume[s] all the models were evaluated on NPLIB1-DiffMS".
- **Exact-match criterion unclear.** Probably stereo-sensitive (Fig. 3). The decoding constraint differs between paper and code.
- **Metric bias.** Tanimoto averages exclude invalid predictions, and validity is only 64% on MassSpecGym. MCES and Tanimoto settings are not specified, so the large MCES/Tanimoto margins over DiffMS-evaluated baselines are not cleanly comparable.
- **v1 headlines.** The v1 MassSpecGym 2.77% and extended NPLIB1 16.80% were "intermediate" checkpoints at about 10% of training.
- **Weak spots.** Na+ spectra (0.09% top-1) and molecules above 600 Da (validity 11% or lower) are near-failures.
- **Authors' own limitations (Sec. 4).** Pool-search scalability; the method needs structurally relevant neighbours in the pool; noisy spectra hurt.
- **Not checked against MassSpecGym-in-the-Wild.** The paper predates or does not address the MassSpecGym-in-the-Wild corrections, but it does not use MIST, so the MIST padding-mask and checkpoint issues do not apply.

## Relevance to CASMI

- **Setting match.** The formula is an input, as in our setting (our formula inference is 98-100% top-1). Queries are natural-product-like, so NPLIB1 is the closer benchmark. Under formula-known conditions, expect on the order of 12-14% top-1 and about 30% top-10 exact match on NPLIB1-like data at best (Table 1). Discount this for:
  - possible pretraining contamination;
  - a probably stricter, stereo-sensitive match than our first-block match (favourable to us);
  - the fact that our queries are not drawn from the same distribution as a 75/5/20 random split of NPLIB1.
  On MassSpecGym-like OOD chemistry, expect about 3% top-1 and 6% top-10. The model proposes candidates and does not rank them well: ordering is decoder order with no scorer. Generated candidates would need to go through our forward/inverse-spectrum reranker.
- **Checkpoints.**
  - Released `pt` checkpoints: pretrained on simulated USPTO spectra with that benchmark's test molecules removed (per the README).
  - Released `ttt-msg` and `ttt-nplib1` checkpoints: test-time tuned on the MassSpecGym/NPLIB1 test spectra.
  - License: OpenMDW-1.0 (permissive). Code is MIT.
  - Data provenance: USPTO molecules, simulators trained on METLIN (CFM-ID) and on public ICEBERG/SCARF data (NPLIB1-trained, by our inference). No direct NIST/HMDB/NPAtlas/NPASS. This looks usable for us, subject to checking the public ICEBERG/SCARF checkpoints' training sets.
  - The `ttt-*` checkpoints were adapted with benchmark test inputs, so they are not suitable as-is for our validation.
- **Adoptable ideas.**
  1. TTT itself fits our offline setting. Our queries arrive as a batch, so one could cluster their predicted fingerprints, retrieve nearest labelled spectra from our allowed training library, and take a few hundred gradient steps before decoding. The paper gives no cost figure. With about 150M parameters and 500-1000 steps at batch 64-128, this is a modest fine-tune, but on a T4 (fp16, no bf16) under a time limit it must be measured. Our own retrieval neighbourhood (nearest retrieved candidate has median Tanimoto 0.64 to the truth) could supply the selection signal instead of the model's 128-bit fingerprint head.
  2. The text serialisation of peaks plus formula is trivial to reproduce.
  3. The big gain from enlarging the pool (12.21% to 17.28%) suggests adaptation data volume matters more than the selection rule.
- **What not to expect.** No seed- or scaffold-conditioned generation, so it cannot directly do analog generation around our retrieved candidates. Each query's candidates are limited to the top-10 valid of 50 by default, which yields few unique proposals per query for MRR@25.

**Response to an agent message (MIST encoder caveat).** This paper uses no MIST encoder: fingerprints come from its own 128-bit MLP head. The MassSpecGym-in-the-Wild MIST padding/vDiffMS issues therefore do not apply. The FRIGID overlap numbers requested are given in Data above.
