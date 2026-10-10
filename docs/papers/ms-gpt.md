# MS-GPT: Rethinking MS/MS De Novo Structure Elucidation as Spectrum-Induced Posterior Querying of a Molecule-Language Model

| | |
|---|---|
| Authors, venue, year | Xin Zhao, Yumin Liu, Zhuo Li, Weichu Zheng, Feng Zhu, Xiaokang Yang, Yaohui Jin, Yanyan Xu (Shanghai Jiao Tong University; Zhuo Li at ByteDance). arXiv preprint v1, 26 Jul 2026 (the only version). No venue stated. |
| Links | arXiv https://arxiv.org/abs/2607.23607 ; code https://github.com/VIKI623/MS-GPT (Apache-2.0) ; assets (MS-GPT checkpoint, MIST checkpoints, LoRA adapters, benchmark data, optional 100M pretraining set) on SJTU Cloud https://pan.sjtu.edu.cn/web/share/8f63823e4d82280636e537d1c789128d (no licence stated for assets) |
| Full text | [full/ms-gpt.md](full/ms-gpt.md) |
| Task | de novo generation (fingerprint-mediated, formula known) |
| Input → output | MS/MS spectrum + formula → frozen MIST 4096-bit fingerprint posterior → 20 thresholded fingerprint queries x 5 samples → SAFE strings → candidates ranked by generation frequency |

## Claim in one paragraph

Fingerprint-to-molecule decoders are trained on exact (oracle) fingerprints. At test time they receive a single thresholded copy of a noisy predicted fingerprint posterior. MS-GPT closes this gap in three steps:
1. It pretrains a fingerprint- and formula-conditioned SAFE-GPT (150.1M parameters) on about 100M molecules with oracle fingerprints and no spectra.
2. At inference it does not use one threshold. It converts the MIST posterior into a band of 20 thresholds. The band is calibrated so that the expected number of active bits is 0.95-1.50x the average true active-bit count on the encoder's training set. It samples 5 SAFE strings per threshold and ranks the pooled candidates by how often each InChIKey-14 is generated.
3. A small LoRA adapter (350,212 parameters), trained on thresholded posteriors from the benchmark training spectra, adjusts how the model reads queries.

With the formula known and 100 samples per spectrum, MS-GPT reports 29.76% top-1 and 41.07% top-10 exact match (InChIKey-14) on NPLIB1, and 23.91% / 28.65% on MassSpecGym. This is 4.73 / 7.70 and 5.62 / 6.65 points above FRIGID's reported numbers (Table 1). Inference takes 0.93 s per spectrum on an RTX 6000 Ada (Table 4). The MIST encoders are the FRIGID-released checkpoints (App. B.5).

## Method

- **Conditional molecule-language model (Sec. 3.2, App. B.1, Table 6).** Components:

  | Component | Description | Parameters |
  |---|---|---|
  | Backbone | GPT-2 warm-started from SAFE-GPT (Noutahi et al. 2024): 12 layers, d=768, 12 heads, sequence length 256, SAFE vocabulary 1882 | 86.7M |
  | Fingerprint encoder | Learned embeddings of active-bit indices of a 4096-bit radius-2 Morgan fingerprint, at most 256 active bits in ascending index order, followed by a 2-layer Transformer | 18.5M |
  | Formula encoder | MLP over counts of 14 elements | 1.8M |
  | Cross-attention | Blocks after layers 2, 4, 6, 8, 10 and 12 | 42.5M |
  | Context projection | | 0.6M |
  | Total | | 150.1M |

  The output is SAFE, a fragment-based SMILES variant.
- **Pretraining (App. B.2).**
  - Data: a 117,280,040-record subset of the SAFE-GPT molecule collection, with stereochemistry stripped. 17,220,290 records were dropped as failures. A further 52,391 were excluded because their InChIKey-14 matched one of the 9,413 unique validation or test blocks of either benchmark. That leaves 100,007,359 records.
  - Formula-grouped batching: groups of the same formula with at least 64 records form whole batches, so in-batch alternatives share a formula.
  - Optimisation: 2 epochs (about 195k updates), AdamW, peak learning rate 3e-4 with cosine decay, bf16, global batch 1024. The run used about 358 GPU-hours on 8x A800.
  - Oracle fingerprints and formulas are inputs; no spectra are used.
- **Active-bit density band calibration (Sec. 3.3, Eqs. 3-6, App. B.4).**
  - D_enc is the mean number of true active bits on the MIST encoder's training split: 47.95 for NPLIB1 and 42.03 for MassSpecGym.
  - A(t) is the expected active-bit count of 1[pi > t] on that split. The threshold t_kappa solves A(t) = kappa * D_enc.
  - The band K = [0.95, 1.50] is shared by both datasets. It was "chosen empirically with reference to validation-set metrics".
  - Mapped to thresholds, the band is (t_1.50, t_0.95) = (0.062, 0.292) for NPLIB1 and (0.069, 0.274) for MassSpecGym.
  - M = 20 thresholds are spaced linearly between the endpoints.
- **Sampling and ranking (App. B.5).**
  - N = 5 samples per threshold, for B = 100 decoder samples per spectrum.
  - Sampling uses temperature 1.0, top-k 50 and top-p 0.95.
  - Candidates are grouped by InChIKey-14 and ranked by generation frequency. Ties are broken by "posterior similarity", which appears to mean the similarity of the candidate's fingerprint to the query; this is not fully specified.
  - The formula is a hard model input. Table 7's caption refers to "valid, formula-consistent outputs", which implies that outputs with the wrong formula are filtered, but the main text never states an explicit filter.
- **Posterior-aligned adaptation (Sec. 3.4, Eq. 7, App. B.3, Table 7).**
  - Rank-4 LoRA (alpha 8, dropout 0.05) on 39 linear layers in the query-reading pathway: fingerprint encoder projections, context projection and cross-attention. All 150.1M base weights stay frozen; 350,212 parameters are trainable.
  - Each training spectrum is fed as 1[pi > t], with t drawn uniformly from the band.
  - The loss is group-weighted CE plus a forward-KL anchor to the frozen model. Groups are defined from the frozen model's B=100 pool on that training example:

    | Group | Definition | CE weight | KL weight |
    |---|---|---|---|
    | frozen-hit | true molecule already in the pool | 0.05 | 2.0 |
    | residual | miss, with posterior-oracle Tanimoto c >= 0.40 | 1.0 | 1.0 |
    | low-coverage | miss, with c < 0.40 | 0 | 0.5 |

  - Training: 3000 steps on NPLIB1 and 4000 on MassSpecGym, batch 64 on 8x A800. Validation selected checkpoints 3000 and 2500.
- **MIST encoder (App. B.5, quoted).** "For each benchmark, the corresponding dataset-specific MIST (Goldman et al., 2023) checkpoint released by FRIGID (Bohde et al., 2026) produces pi and remains frozen throughout our experiments." The README lists `checkpoints/mist/{mist_nplib1.pt,mist_massspecgym.pt}` in the SJTU bundle.
  - In MassSpecGym-in-the-Wild's terms this is "MIST vFRIGID", the checkpoint that paper does not grey out (Table 3: MassSpecGym retrieval hit@1 53.76%).
  - MS-GPT does not mention the batched-MIST padding-mask bug (MassSpecGym-in-the-Wild Sec. 6.1) and does not cite MassSpecGym-in-the-Wild at all.

## Data

- **Benchmarks (Sec. 4.1).** NPLIB1 (Dührkop et al. 2021; GNPS natural products; described as in-distribution) and MassSpecGym (MCES-based held-out split). The specific NPLIB1 split and the MassSpecGym subset are not restated. The MIST checkpoints are FRIGID's, and the baseline rows match FRIGID's table, so the protocol is presumably FRIGID's (DiffMS-style splits); this is an inference.
  - **Adducts:** the paper is silent on whether MassSpecGym [M+Na]+ spectra are filtered.
- **Pretraining corpus.** A subset of the SAFE-GPT molecule collection. The SAFE paper builds that collection from ZINC and UniChem. MassSpecGym-in-the-Wild (App. A.1.1) likewise describes a "combined pool of approximately 1B molecules from ZINC20 and UniChem".
  - **Forbidden-data flag: UniChem includes HMDB as a source** (UniChem API source ID 18, "HMDB"). HMDB structures are therefore very likely in MS-GPT's 100M pretraining corpus and in SAFE-GPT's own pretraining. Only benchmark validation and test structures were removed. The UniChem source list was checked for NIST, NPAtlas and NPASS by name and none was found; Natural Products Atlas was not separately confirmed absent under another name.
  - Using MS-GPT's pretrained weights or corpus would carry HMDB-derived structures into our models.
- **MIST encoder training data.** FRIGID's checkpoints are dataset-specific, trained on each benchmark's training split per FRIGID. Their licence is CC-BY-NC-4.0 (see frigid.md).
- **Decontamination.** Validation and test InChIKey-14 blocks of both benchmarks are excluded from pretraining. This matches MassSpecGym-in-the-Wild's minimum recommendation (exclude exact 2D-InChIKey test matches). It does not follow the stronger advice for generalisation claims: exclude analogs at Tanimoto >= 0.7 or MCES < 10, and report results stratified by proximity.
  - MS-GPT does stratify NPLIB1 and MassSpecGym results by pretraining proximity (Sec. 4.5, Figs. 5 and 7, values only in figures). Accuracy rises from the low- to the middle-proximity bin. The authors argue that the gain is not driven mainly by memorising near neighbours.

## Results

**Evaluation protocol (Sec. 4.2, App. B.5-B.6).**
- Formula known (input to MIST and to the generator).
- B = 100 samples per spectrum (M=20 x N=5); ranked by frequency.
- Accuracy: InChIKey-14 match (2D connectivity), consistent with the MassSpecGym-in-the-Wild correction.
- Tanimoto: maximum Morgan radius-2 similarity over the top-k.
- MCES follows the **DiffMS** configuration: tautomer-canonicalised, stereo-free, threshold 100, stronger-bound selection disabled, PuLP with no time limit, failed pair scored as the bond-count sum, no candidates scored as 100. This is not the FRIGID or MassSpecGym-in-the-Wild threshold-15 setting. MassSpecGym-in-the-Wild treats threshold-100 MCES as a non-reference variant: it is greyed out in its Table 10.
- Baseline rows are "taken from their papers". MIST+MolForge accuracies (†) are FRIGID's revised numbers.
- Several baseline MCES values match FRIGID's re-evaluation rather than the original papers. Examples: Spec2Mol NPLIB1 top-1 MCES 48.57, compared with 27.82 in the DiffMS and MS-BART tables; MIST+MSNovelist MassSpecGym 39.84, compared with 45.55. The "from respective papers" baselines therefore partly come via FRIGID. App. B.6 concedes that the MCES columns are "not strictly comparable".

**Table 1: main results, formula known.**

| Benchmark | Model | Top-1 acc | Top-1 MCES | Top-1 Tan | Top-10 acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol | 0.00 | 48.57 | 0.12 | 0.00 | 17.58 | 0.16 |
| NPLIB1 | MADGEN | 2.10 | 20.56 | 0.22 | 2.39 | 12.69 | 0.27 |
| NPLIB1 | MIST+MolForge† | 2.24 | 14.16 | 0.40 | 5.11 | 10.96 | 0.47 |
| NPLIB1 | MIST+Neuraldecipher | 2.32 | 10.26 | 0.35 | 6.11 | 8.53 | 0.43 |
| NPLIB1 | MIST+MSNovelist | 5.40 | 13.10 | 0.34 | 11.04 | 8.57 | 0.44 |
| NPLIB1 | MS-BART | 7.45 | 9.66 | 0.44 | 10.99 | 8.31 | 0.51 |
| NPLIB1 | DiffMS | 8.34 | 11.95 | 0.35 | 15.44 | 9.23 | 0.47 |
| NPLIB1 | MSAnchor | 8.51 | 11.12 | 0.38 | 16.90 | 8.95 | 0.49 |
| NPLIB1 | MBGen | 12.20 | 7.72 | 0.41 | 22.29 | 6.71 | 0.50 |
| NPLIB1 | FRIGID | 25.03 | 7.10 | 0.58 | 33.37 | 5.56 | 0.64 |
| NPLIB1 | MS-GPT | 29.76 | 7.38 | 0.61 | 41.07 | 5.51 | 0.67 |
| MassSpecGym | MIST+MSNovelist | 0.00 | 39.84 | 0.06 | 0.00 | 18.83 | 0.15 |
| MassSpecGym | Spec2Mol | 0.00 | 36.78 | 0.12 | 0.00 | 36.02 | 0.16 |
| MassSpecGym | MIST+Neuraldecipher | 0.00 | 22.93 | 0.14 | 0.00 | 21.76 | 0.16 |
| MassSpecGym | MS-BART | 1.07 | 16.47 | 0.23 | 1.11 | 15.12 | 0.28 |
| MassSpecGym | MADGEN | 1.31 | 27.47 | 0.20 | 1.54 | 16.84 | 0.26 |
| MassSpecGym | DiffMS | 2.30 | 18.45 | 0.28 | 4.25 | 14.73 | 0.39 |
| MassSpecGym | MSAnchor | 2.68 | 16.57 | 0.32 | 4.67 | 14.12 | 0.41 |
| MassSpecGym | MBGen | 7.58 | 13.25 | 0.38 | 12.54 | 10.16 | 0.41 |
| MassSpecGym | MIST+MolForge† | 10.73 | 22.15 | 0.37 | 14.48 | 17.88 | 0.41 |
| MassSpecGym | FRIGID | 18.29 | 13.49 | 0.43 | 22.00 | 11.65 | 0.47 |
| MassSpecGym | MS-GPT | 23.91 | 15.50 | 0.52 | 28.65 | 11.74 | 0.54 |

Accuracies are in %. The match criterion of the baseline rows differs by source:
- MS-BART's rows use full InChIKey; its InChIKey-14 MassSpecGym numbers would be 1.26 / 1.28 (MS-BART Table 7).
- DiffMS-era rows use DiffMS's matching.

MSAnchor and MADGEN use scaffold retrieval but no oracle scaffold. No row uses an oracle scaffold.

**Tables 2 and 3: component ablations at B=100.** Each cell is Top-1 / Top-10. %CM is the close-match rate: RDKit topological-fingerprint Tanimoto >= 0.675.

| Variant | NPLIB1 acc | NPLIB1 Tan | NPLIB1 %CM | MSG acc | MSG Tan | MSG %CM |
|---|---|---|---|---|---|---|
| MS-GPT | 29.76/41.07 | 0.61/0.67 | 63.99/70.54 | 23.91/28.65 | 0.52/0.54 | 52.51/55.27 |
| MS-GPT-Base (no LoRA) | 28.42/33.78 | 0.58/0.62 | 62.05/66.37 | 22.77/26.96 | 0.50/0.52 | 50.83/53.33 |
| Outer-band querying (no LoRA) | 24.55/31.55 | 0.54/0.57 | 54.61/59.67 | 19.70/22.84 | 0.41/0.43 | 43.91/45.14 |
| Single query at kappa=1.00 (no LoRA) | 24.40/28.87 | 0.52/0.54 | 54.91/57.74 | 20.08/22.80 | 0.44/0.46 | 45.47/47.23 |
| Single query, validation-F1 threshold (no LoRA) | 22.47/25.30 (t=0.340) | 0.49/0.51 | 50.45/53.12 | 19.58/22.78 (t=0.257) | 0.43/0.44 | 44.17/45.85 |
| Single query, validation-cosine threshold (no LoRA) | 21.88/24.55 (t=0.377) | 0.48/0.49 | 50.15/51.93 | 19.42/22.56 (t=0.269) | 0.42/0.44 | 43.91/45.55 |

All single-query rows keep B=100 (100 samples from one fingerprint). The largest gain comes from the threshold band, not from LoRA. At top-10 on NPLIB1, LoRA adds 7.29 points.

**Table 4: candidate-pool scaling** (RTX 6000 Ada; seconds per spectrum; Top-1 / Top-10 %).

| B | NPLIB1 s/spec | NPLIB1 Top-1 / Top-10 | MSG s/spec | MSG Top-1 / Top-10 |
|---|---|---|---|---|
| 100 | 0.93 | 29.76 / 41.07 | 0.93 | 23.91 / 28.65 |
| 200 | 1.74 | 29.76 / 41.82 | 1.76 | 24.42 / 30.22 |
| 300 | 2.34 | 31.40 / 43.60 | 2.60 | 24.60 / 31.36 |
| 500 | 3.76 | 31.10 / 45.68 | 4.25 | 25.02 / 32.64 |
| 700 | 4.88 | 31.10 / 44.94 | 5.75 | 25.12 / 33.03 |
| 1000 | 6.75 | 30.80 / 45.68 | 9.98 | 25.10 / 33.37 |
| 1500 | 9.35 | 30.95 / 46.88 | 16.21 | 25.40 / 34.06 |

The Fig. 1 comparison of compute against other methods exists only in the figure.

**Table 5: pretraining-data scaling** (separate one-epoch MS-GPT-Base run from a filtered, roughly 1B-structure SAFE-GPT corpus; NPLIB1; Top-1 / Top-10).

| Structures | GPU-hours | Accuracy % | Tanimoto |
|---|---|---|---|
| 5M | 7.8 | 12.05 / 16.52 | 0.325 / 0.352 |
| 10M | 14.9 | 16.96 / 21.28 | 0.393 / 0.418 |
| 50M | 71.8 | 24.85 / 31.10 | 0.513 / 0.546 |
| 100M | 143.1 | 26.04 / 33.48 | 0.526 / 0.567 |
| 500M | 712.0 | 30.65 / 36.46 | 0.555 / 0.583 |
| 1B | 1422.5 | 31.55 / 37.80 | 0.577 / 0.609 |

Even 5M structures give 12.05% top-1 on NPLIB1, already about the level of MBGen.

**Posterior-fidelity stratification (Sec. 4.4, Figs. 4 and 6; values only in figures).** Accuracy rises sharply with the best query-oracle Tanimoto bin (< 0.5, 0.5-0.7, >= 0.7). The low-fidelity bin is near zero on MassSpecGym.

**Table 9: fingerprint ambiguity.** A MassSpecGym hydroxyl-relocation decoy is identical to the target at radius 2 (Tanimoto 1.00), but 0.95 at radius 3 and 0.86 at radius 4. An NPLIB1 side-chain relocation scores 0.83 / 0.64 / 0.54. Radius-2 fingerprint conditioning therefore cannot separate some positional isomers.

## Limitations and caveats

- **Authors' concessions (Sec. 6).** Only two benchmarks; formula known; depends on the fixed-dimensional fingerprint posterior. Low-fidelity posteriors remain the main failure mode (Sec. 4.4).
- **HMDB in pretraining.** The corpus comes via UniChem (see Data). Only exact 2D matches of benchmark validation and test structures are removed. Near-analogs remain, and given the NPLIB1/GNPS chemistry, many NP-like neighbours probably remain.
- **Encoder dependence.**
  - All gains rest on FRIGID's MIST checkpoints. FRIGID is itself a strong baseline built on the same encoders.
  - MassSpecGym-in-the-Wild and CoRe-Gen (App. B Table 7: 1.23% vs 20.02% MassSpecGym top-1 from swapping only the encoder) show that encoder choice can dominate de novo numbers. Much of the jump from DiffMS-era baselines (2-8% top-1) to FRIGID and MS-GPT (18-30%) may therefore come from the encoder, not the decoder.
  - MS-GPT's own head-to-head with FRIGID shares the encoder, so the 4.7-5.6-point top-1 gain is the fairer comparison.
  - The text is silent on the padding-mask bug, and on whether FRIGID's checkpoints or inference code are affected.
- **Hyperparameters tuned on validation, not test.** The band endpoints, LoRA checkpoint and group thresholds were chosen with validation metrics, per the text. The band is shared across datasets but was tuned with them in view.
- **Mixed MCES evaluators.** MS-GPT uses DiffMS's threshold-100 MCES. Baselines use 15, 20 or 100 thresholds (Table 8), so the MCES columns are not comparable. MS-GPT does not win top-1 MCES on either benchmark.
- **Unclear protocol details.** It is not stated whether MassSpecGym is filtered by adduct, which NPLIB1 split is used, or whether wrong-formula candidates are filtered before ranking.
- **Ranking by sample frequency** means top-1 depends on B and on sampler temperature. Top-1 plateaus at about 31% (NPLIB1) while top-10 keeps rising (Table 4).
- **Cost of reproduction.** The 358 A800 GPU-hours of pretraining are not reproducible on our budget. The released checkpoint carries HMDB-derived pretraining.

## Relevance to CASMI

- **Closest match among de novo papers.** It assumes the formula is known, as we do (our formula inference is near-perfect). It ranks by frequency among InChIKey-14 groups, matching our first-block scoring. NPLIB1 is the NP-like benchmark.
  - If we could use it, MS-GPT predicts on the order of 30% top-1 and 41-47% top-10 with B = 100-1500 on NPLIB1-like queries (Tables 1 and 4), given a good MIST posterior.
  - Our queries are not the NPLIB1 test distribution, and our MIST-like posterior would need its own density calibration (D_enc from our encoder's training split).
- **Directly adoptable ideas, independent of the checkpoint.**
  1. *Threshold band over the fingerprint posterior.* Do not threshold once; sweep thresholds so the expected active-bit count spans 0.95-1.50x the training-set mean. Generate or retrieve for each threshold, then pool. This applies equally to retrieval: querying a candidate database with several thresholded fingerprints, or scoring candidates by agreement across the band, is cheap.
  2. *Frequency-consensus ranking over InChIKey-14 groups.* Can be merged with our reranker as a feature, for example a generation count per candidate.
  3. *Recoverability-grouped LoRA loss.* Fine-tune only on misses that are recoverable, with a KL anchor; a general recipe for adapting a frozen generator.
- **T4 budget.** Measured 0.93 s per spectrum at B=100 on an RTX 6000 Ada (Table 4). A T4 has much lower fp16 throughput, so expect several seconds per spectrum (not measured). The model is 150M parameters plus MIST, so it fits a T4 in fp16. The paper used bf16; fp16 numerics need checking.
- **Data rules and licensing.** The pretrained MS-GPT weights descend from SAFE-GPT and a UniChem-derived corpus that includes HMDB, and our rules forbid HMDB even for pretraining. **MS-GPT's and SAFE-GPT's released weights are therefore not usable for us as-is.** A clean re-implementation would need a corpus without HMDB, NPAtlas and NPASS. Table 5 suggests 50-100M structures already give 25-26% top-1 on NPLIB1, at about 72-143 A800 GPU-hours for one epoch.
  - The FRIGID MIST checkpoints are CC-BY-NC-4.0.
  - Code is Apache-2.0; the SJTU assets carry no licence.
- **For our reranker.** MS-GPT candidates, which are formula-consistent and NP-like, would add de novo structures absent from our candidate databases. Its top-10 recall (41% on NPLIB1) is a plausible upper bound on what generated candidates could contribute when the database misses the truth.

**Response to an agent message (MIST encoder caveat).** Quoted from App. B.5: "the corresponding dataset-specific MIST (Goldman et al., 2023) checkpoint released by FRIGID (Bohde et al., 2026) produces pi and remains frozen throughout our experiments." This is MIST vFRIGID, not the greyed-out "MIST vDiffMS". MS-GPT is silent on the batched-MIST padding-mask bug and does not cite MassSpecGym-in-the-Wild (arXiv 2606.19624).
