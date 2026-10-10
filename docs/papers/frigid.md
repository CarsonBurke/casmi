# FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

| | |
|---|---|
| Authors, venue, year | Montgomery Bohde, Hongxuan Liu (equal contribution), Mrunali Manjrekar, Magdalena Lederbauer, Shuiwang Ji, Runzhong Wang, Connor W. Coley (MIT, Texas A&M). ICML 2026 (PMLR 306). arXiv v1 17 Apr 2026, v2 27 Jul 2026 (this entry: v2) |
| Links | arXiv https://arxiv.org/abs/2604.16648 ; code https://github.com/coleygroup/FRIGID (Apache-2.0, adapted from NVIDIA GenMol) ; checkpoints https://zenodo.org/records/19685145 (CC-BY-NC-4.0, 2.8 GB, dated 2026-04-21) |
| Full text | [full/frigid.md](full/frigid.md) |
| Task | de novo generation (spectrum -> fingerprint -> structure), with forward-model-guided iterative refinement |
| Input → output | MS/MS spectrum + molecular formula (ground truth in main results) → MIST 4096-bit fingerprint → SAFE strings from a masked diffusion LM → ranked SMILES |

## Claim in one paragraph

FRIGID-base is a 12-layer masked diffusion language model (MDLM, GenMol-style) that generates BPE-tokenized SAFE strings conditioned, via cross-attention, on the formula (element counts) and a MIST-predicted fingerprint (as a set of active bits). It is pretrained for one epoch on up to ~1B unlabeled structures (fingerprints and formulas computed from the structures; no spectra) and never fine-tuned on spectra. FRIGID adds inference-time scaling: ICEBERG simulates spectra of the current best candidates, attributes simulated peaks to fragments/atoms, and tokens covering atoms in fragments whose simulated peaks are absent from the experimental spectrum get remasked and re-denoised. With the formula known, top-1 exact match goes to 25.03% on NPLIB1 (FRIGID-base 19.80%; DiffMS 8.34%) and 18.29% on MassSpecGym (FRIGID-base 16.09%; DiffMS 2.30%) (Table 1). Top-1 accuracy grows roughly log-linearly with inference compute (Fig. 4, figure only) and with pretraining compute (Fig. 1, Table 13).

## Method

- **Conditioning.** Formula C is a count vector over 30 elements. Each element gets element, count (clipped at 200) and positional embeddings, giving a 30-token sequence with zero-count elements masked (App. B.1). The fingerprint f is a 4096-bit radius-2 Morgan fingerprint predicted by MIST. At inference, active bits are the bits with MIST probability above 0.187, a threshold chosen so the predicted bit density matches the validation set (Sec. 3.2 footnote). During training, the true fingerprint's non-zero bits are used (App. B.1). At most 256 active indices are kept; each gets a learned embedding, followed by 3 self-attention layers without positional encoding (a permutation-invariant set encoder). The formula and fingerprint token sequences are concatenated and injected by a shared cross-attention sublayer in every transformer block. Fingerprint conditioning dropout is 0.25 during training and formula dropout is 0. The appendix swaps the two subscripts, which looks like a typo.
- **Backbone.** BERT-style transformer encoder: 12 layers, d=896, 14 heads, FFN 3072, dropout 0.1. Vocabulary is 1880 BPE SAFE tokens; maximum length is 256. The best model has 247.0M parameters (Sec. 3.1, App. B.1). The public README/config describe a 182.2M model (d=768, 12 heads, trained on up to 230M structures), so the released checkpoint is probably not the 1B-structure model behind the headline numbers. This is not verified.
- **Objective.** MDLM masked-token NLL with a log-linear schedule (alpha_max=1, alpha_min=1e-3), continuous time, antithetic sampling, and EMA 0.9999. No auxiliary formula loss.
- **Length prediction.** NGBoost maps element counts to Normal(mu, sigma^2) over SAFE token length. Sample L ~ N(mu, lambda*sigma^2), round, and clip. The masked prior is [BOS] + L x [MASK] + [EOS].
- **Sampling.** L steps. At each step, sample provisional tokens at masked positions; confidence is the max softmax probability plus annealed Gumbel noise; unmask the single most confident position. Decode SAFE to SMILES.
- **Ranking.** Candidates are first filtered or prioritized by formula match, then ranked by Tanimoto between the candidate's fingerprint and the MIST-predicted fingerprint (Fig. 2, App. B.3). Dedup uses connectivity identifiers (stereo-agnostic). FRIGID-base draws 128 samples per spectrum (App. B.4).
- **ICEBERG-guided refinement (Sec. 4, Algorithm 1, App. B.3).**
  - The verifier is the forward fragmentation model ICEBERG (MAGMa-supervised fragment DAG generator plus intensity model, contrastively fine-tuned against decoys). A separate ICEBERG is retrained per benchmark on that benchmark's training split only: NPLIB1 has 6,810 structures / 9,272 spectra; MassSpecGym has 13,543 / 101,573 (Table 12).
  - Round 1: generate B=128 candidates from scratch.
  - Rounds r>1: take the top K=12 unique pool candidates by fingerprint Tanimoto. For each, simulate [M+H]+ spectra at collision energies 10-90 eV in steps of 10 and keep the energy that minimizes the discrepancy (this also covers spectra without recorded collision energy).
  - Select a few informative simulated peaks by intensity threshold / top few. A peak is "matched" if it lies within 20 ppm of any experimental peak; otherwise it is a "hallucination". The precursor peak is ignored.
  - Atom score: S_a = sum over simulated fragments containing atom a of (+1 if matched, -gamma if hallucinated), with gamma=1. Normalize to [-1, 1].
  - Token score: the minimum over the atoms the token covers. P_mask(token) = p_max * |S_token| if S_token <= 0, else 0, with p_max=0.75.
  - Build M=8 independently masked variants per candidate and re-denoise them under the original conditions. That gives up to 96 refined samples per round; the remaining B - 96 = 32 are fresh samples.
  - The pool persists and is re-ranked by fingerprint Tanimoto with formula-match priority. ICEBERG outputs are cached and batched.
  - R is swept up to 25 rounds. The number of rounds behind the Table 1 "FRIGID" numbers is not stated. The 86.49 s/sample cost (Table 3) is the only compute figure for that configuration.
  - Notation is inconsistent: Sec. 4 calls top-count M and variants N, while App. B.3 calls them K and M.
- **Training compute.** Largest run: 400k steps, global batch 576, bf16, AdamW, peak LR 3e-4, 50k warmup steps, cosine schedule. It took 2777.77 GPU hours for 1.0B structures (Table 13). Fine-tuning on NPLIB1/MassSpecGym spectra did not help, so none is done (App. B.2, Table 10).

## Data

- **Decoder pretraining.** The SAFE-GPT corpus (Noutahi et al. 2023) has up to 1B structures; about 17% of its SAFE strings are invalid and were kept with an all-zero condition mask. All NPLIB1 and MassSpecGym test and validation structures were removed by 2D InChIKey (App. B.2).
  - **Forbidden-data flag (our check, not stated in the paper):** the Hugging Face card for datamol-io/safe-gpt says the corpus is ZINC20 (~1.0B) plus UniChem (~188M). The UniChem source list (EBI UniChem API, queried 2026-10-09) includes HMDB as a source. The FRIGID decoder checkpoints were therefore very likely pretrained on a corpus that contains HMDB structures, which our rules forbid even for pretraining.
  - The NGBoost length model can optionally be trained with PubChem auxiliary data (repo README).
- **Evaluation.**
  - NPLIB1 (CANOPUS) uses the standard DiffMS/MIST split.
  - MassSpecGym uses its MCES-based split, where test molecules are at MCES >= 10 from training.
  - Main results use the ground-truth formula (Sec. 5.2). NIST is not used (Sec. 5.2).
- **MIST encoders.** The paper does not describe how its MIST encoders were trained. The repo provides mist_canopus.pt and mist_msg.pt.
  - Table 7 gives MassSpecGym MIST fingerprint Tanimoto 0.457 for the corrected MIST that FRIGID uses.
  - MassSpecGym-in-the-Wild (arXiv 2606.19624, Table 3, not greyed) lists "MIST vFRIGID" with MassSpecGym formula-bonus retrieval hit@1 53.76%, versus 9.57% for vanilla MIST. That number equals its Table 1 Setting 3: a MIST trained with augmentation from a train-split ICEBERG on PubChem structures, test molecules excluded, judged leakage-free there. The same paper links a FRIGID repo branch "MIST-FRIGID" with forward-simulation augmentation. So FRIGID's MassSpecGym encoder is probably an ICEBERG-augmented MIST. That is an inference from matching numbers, not stated in the FRIGID paper.

## Results

All results assume the **ground-truth formula** unless marked otherwise, use a MIST-predicted fingerprint, and are ranked by formula match then Tanimoto to the predicted fingerprint. Accuracy is exact match, top-k over the ranked list. FRIGID-base uses 128 samples. "FRIGID" is FRIGID-base plus ICEBERG refinement with B=128 per round, K=12, M=8, p_max=0.75, gamma=1, and an unstated number of rounds (up to 25).

**Table 1 (main results, formula known).** The baselines are mostly copied from earlier papers. MIST + MolForge (marked †) is FRIGID's reimplementation with the corrected batched MIST.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| **NPLIB1** | | | | | | |
| Spec2Mol | 0.00% | 48.57 | 0.12 | 0.00% | 17.58 | 0.16 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| MIST + Neuraldecipher | 2.32% | 10.26 | 0.35 | 6.11% | 8.53 | 0.43 |
| MIST + MolForge† | 2.24% | 14.16 | 0.40 | 5.11% | 10.96 | 0.47 |
| MIST + MSNovelist | 5.40% | 13.10 | 0.34 | 11.04% | 8.57 | 0.44 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| DiffMS | 8.34% | 10.46 | 0.35 | 15.44% | 8.54 | 0.47 |
| FRIGID-base | 19.80% | 7.88 | 0.54 | 24.41% | 6.20 | 0.61 |
| FRIGID | 25.03% | 7.10 | 0.58 | 33.37% | 5.56 | 0.64 |
| **MassSpecGym** | | | | | | |
| MIST + MSNovelist | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 |
| Spec2Mol | 0.00% | 36.78 | 0.12 | 0.00% | 36.02 | 0.16 |
| MIST + Neuraldecipher | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| DiffMS | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 |
| MIST + MolForge† | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 |
| FRIGID-base | 16.09% | 15.02 | 0.41 | 18.19% | 11.95 | 0.46 |
| FRIGID | 18.29% | 13.49 | 0.43 | 22.00% | 11.65 | 0.47 |

Several baseline MCES values differ from the values other papers copy from DiffMS: DiffMS NPLIB1 top-1 MCES 10.46 here versus 11.95 elsewhere, and MassSpecGym 13.96 versus 18.45. The accuracy and Tanimoto values match. The paper does not explain this, so MCES was probably recomputed with a different implementation. MCES is not comparable across papers.

**Table 2 (inference cost of the backbone).** Measured on one NVIDIA RTX 6000 Ada, NPLIB1 random samples. Each value is the total time for all samples per spectrum: FRIGID 128, DiffMS 100, MADGEN 50 (App. B.4).

| Model | Params | s / spectrum | Speedup vs DiffMS |
|---|---|---|---|
| DiffMS | 53.2M | 131.2 | 1.00x |
| MADGEN | 2.51M | 23.80 | 5.51x |
| FRIGID (base) | 247.0M | 6.58 | 20.0x |

**Table 3 (ICEBERG refinement applied to DiffMS, NPLIB1, formula known).** The DiffMS + ICEBERG row is after 11 rounds of guidance (Sec. 5.3). The column is labelled sec./sample; for FRIGID-base it equals the per-spectrum figure in Table 2. The authors report a "similar qualitative trend" on MassSpecGym but give no numbers.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | Compute (s) |
|---|---|---|---|---|---|---|---|
| DiffMS | 8.34% | 10.46 | 0.35 | 15.44% | 8.54 | 0.47 | 131.21 |
| DiffMS + ICEBERG | 13.33% | 9.30 | 0.43 | 23.29% | 6.91 | 0.54 | 1423.30 |
| FRIGID-base | 19.80% | 7.88 | 0.54 | 24.41% | 6.20 | 0.61 | 6.58 |
| FRIGID | 25.03% | 7.10 | 0.58 | 33.37% | 5.56 | 0.64 | 86.49 |

**Table 4 (validity and close/meaningful match).** Meaningful means RDKit-fingerprint Tanimoto >= 0.4; close means >= 0.675 (Butler et al. definitions).

- NPLIB1: FRIGID is 100% valid; top-1 meaningful/close 80.20% / 57.41%; top-10 88.04% / 67.25%. FRIGID-base: top-1 79.70% / 52.80%; top-10 88.42% / 67.00%. DiffMS: top-1 77.10% / 42.82%; top-10 87.50% / 59.03%.
- MassSpecGym: FRIGID top-1 75.61% / 34.63%; top-10 86.34% / 41.86%. DiffMS top-1 78.56% / 28.28%; top-10 96.67% / 51.74%. FOAM top-1 78.00% / 35.55%; top-10 93.66% / 62.94%. On MassSpecGym, DiffMS and FOAM beat FRIGID on top-10 close/meaningful match.

**Table 5 (compute-matched naive scaling, NPLIB1).**

| Strategy | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| Random masking | 21.54% | 7.76 | 0.54 | 26.65% | 6.22 | 0.599 |
| No masking (resample from scratch) | 21.17% | 7.45 | 0.546 | 27.27% | 5.92 | 0.608 |
| FRIGID (ICEBERG-targeted) | 25.03% | 7.10 | 0.58 | 33.37% | 5.56 | 0.643 |

Of the +5.2 points top-1 gain over FRIGID-base, about 1.4-1.7 come from extra samples alone (from-scratch resampling or random remasking at the same budget). The rest comes from ICEBERG targeting.

**Table 6 (sensitivity, NPLIB1).** Across the gamma, p_max, K and M settings tried, top-1 ranges from 22.67% to 25.03% and top-10 from 30.88% to 33.75%. The default (gamma=1, p_max=0.75, K=12, M=8) is the best top-1.

**Table 7 (MIST + MolForge batched-MIST bug, MassSpecGym).**

| Model | MIST FP Tanimoto | Top-1 Acc | Top-1 Tan | Top-10 Acc | Top-10 Tan |
|---|---|---|---|---|---|
| MIST + MolForge (corrected) | 0.457 | 10.73% | 0.37 | 14.48% | 0.41 |
| MIST + MolForge (inflated, batch size 24) | 0.812 | 31.75% | 0.68 | 40.55% | 0.74 |
| FRIGID | 0.457 | 18.29% | 0.43 | 22.00% | 0.47 |

**Table 8 (formula unknown).** Uses the top-5 MIST-CF formula hypotheses, with the total generation budget fixed and split across the 5 formulas.

| Setting | NPLIB1 Top-1 | NPLIB1 Top-10 | MSG Top-1 | MSG Top-10 |
|---|---|---|---|---|
| FRIGID-base, known formula | 19.80% | 24.41% | 16.09% | 18.19% |
| FRIGID-base, formula unknown | 18.68% | 22.91% | 11.60% | 13.13% |
| FRIGID, known formula | 25.03% | 33.37% | 18.29% | 22.00% |
| FRIGID, formula unknown | 21.79% | 30.14% | 14.28% | 17.43% |

Top-1 Tanimoto with the formula unknown: NPLIB1 0.52 (base) / 0.55 (FRIGID); MassSpecGym 0.35 / 0.37.

**Discrepancy with MARLIN.** MARLIN (arXiv 2607.04774, Table II) reports FRIGID at 13.95% top-1 and 23.29% top-10 on NPLIB1 with the formula unknown. MARLIN supplies the **top-1** MIST-CF formula, uses its own inference pipeline, and accepts candidates by 10 ppm mass agreement. It says FRIGID's top-1 candidate has the true formula for only 32.6% of spectra in that setting. Possible causes of the gap from 21.79%: top-1 versus top-5 formulas, base model versus ICEBERG refinement, and different budgets. MARLIN does not resolve which one applies.

**Table 9 (by MIST fingerprint quality, FRIGID).** Bins are the Tanimoto between the predicted fingerprint and the true fingerprint.

| Bin | [0, 0.25) | [0.25, 0.5) | [0.5, 0.75) | [0.75, 1.0] |
|---|---|---|---|---|
| NPLIB1 top-1 | 0.0% | 6.09% | 23.55% | 60.00% |
| NPLIB1 top-10 | 4.80% | 13.71% | 32.97% | 70.24% |
| MassSpecGym top-1 | 0.2% | 3.00% | 7.68% | 42.44% |
| MassSpecGym top-10 | 0.3% | 4.93% | 11.65% | 48.73% |

**Table 10 (direct spectrum conditioning, fine-tuned end-to-end, versus the fingerprint pipeline).** Top-1, without and with refinement:

| Variant | NPLIB1 base | NPLIB1 refined | MSG base | MSG refined |
|---|---|---|---|---|
| End-to-end | 18.30% | 24.28% | 6.05% | 11.13% |
| Fingerprint-conditioned | 19.80% | 25.03% | 16.09% | 18.29% |

**Table 11 (overlap of the Multimodal Spectroscopic Dataset with the test sets, 2D InChIKey).** NPLIB1: 122 structures (14.90% of the test set). MassSpecGym: 1820 structures (10.37%). This is the reason the test-time-tuning paper (Mismetti et al.) is excluded from the comparison.

**Table 13 (pretraining scale, NPLIB1, FRIGID with refinement presumably, since the 1.0B row equals the Table 1 FRIGID row).**

| Structures | Params | GPU hours | Top-1 Acc | Top-1 Tan | Top-10 Acc | Top-10 Tan |
|---|---|---|---|---|---|---|
| 3.2M | 82.5M | 3.92 | 9.22% | 0.39 | 12.58% | 0.46 |
| 8M | 82.5M | 9.89 | 10.58% | 0.43 | 14.57% | 0.49 |
| 12.5M | 182.2M | 27.06 | 13.82% | 0.47 | 18.93% | 0.53 |
| 25.1M | 182.2M | 54.12 | 16.81% | 0.50 | 22.42% | 0.56 |
| 49.9M | 182.2M | 107.83 | 18.06% | 0.50 | 22.79% | 0.56 |
| 112.8M | 182.2M | 243.65 | 20.30% | 0.53 | 26.77% | 0.60 |
| 230.4M | 182.2M | 497.67 | 20.92% | 0.55 | 28.02% | 0.61 |
| 1.0B | 247.0M | 2777.77 | 25.03% | 0.58 | 33.37% | 0.64 |

The inference-compute scaling curves (Fig. 4) and training-compute curve (Fig. 1) are figure-only. The text says the full refinement scaling gives a 14-26% relative improvement over FRIGID-base (Sec. 5.3).

## Limitations and caveats

- **Oracle formula.** Main results assume the ground-truth formula. With top-5 MIST-CF formulas, MassSpecGym top-1 falls from 18.29% to 14.28% (Table 8). A third-party re-run with the top-1 MIST-CF formula gives 13.95% on NPLIB1 (MARLIN).
- **Ranking reuses the MIST fingerprint as the scorer.** Candidates are ranked by Tanimoto to the predicted fingerprint, so accuracy depends heavily on encoder quality (Table 9: 60% top-1 when the predicted-fingerprint Tanimoto is >= 0.75, near 0 below 0.25). ICEBERG drives refinement, but the paper does not use it to rank the final list.
- **Encoder provenance and the batched-MIST bug.** FRIGID identifies the batched-MIST padding bug and uses a corrected encoder (Table 7, App. A.3). Per MassSpecGym-in-the-Wild, its MassSpecGym MIST appears to be the ICEBERG-augmented, leakage-free variant (see Data). That is legitimate, but it means the decoder comparison against DiffMS and MS-BART is confounded with a stronger encoder. The paper never states how its MIST was trained.
- **Baselines.** Baseline MCES values were apparently re-computed, since they differ from DiffMS's own numbers. Baseline sample budgets differ (DiffMS 100, MADGEN 50, FRIGID 128 per round over many rounds). The refined FRIGID uses about 13x the base wall-clock (86.49 s versus 6.58 s per spectrum).
- **Refinement details.** The number of rounds for the headline numbers is not stated, and the inference hyperparameter notation is inconsistent.
- **Failure modes the authors show.** Refinement can turn a correct top-1 into a decoy that mimics the spectrum, and the true structure can stay unrecovered after 24-26 rounds (Fig. 6-7). Sec. 4.2 defines "hallucination" two ways: unmatched observed peaks and unmatched simulated peaks.
- **Pretraining data.** The test and validation structures were removed only by 2D InChIKey. Close analogs remain in the 1B corpus, which matters most for in-distribution NPLIB1. The corpus contains UniChem, which includes HMDB.
- **Robustness.** Collision energy is chosen per candidate by best match over 10-90 eV, which gives the verifier extra freedom. Everything is [M+H]+ only.

## Relevance to CASMI

- **Forbidden data.**
  - The FRIGID-base checkpoints were pretrained on SAFE-GPT (ZINC20 + UniChem). UniChem includes HMDB, so the released decoder is very likely unusable for us as-is.
  - The Zenodo weights are also CC-BY-NC-4.0, and the released model looks like the smaller 182M variant.
  - To use FRIGID we would retrain the decoder on a clean corpus, for example ZINC20 alone or a PubChem/ZINC subset filtered to exclude any HMDB/NPAtlas/NPASS-derived entries. The training code is Apache-2.0.
  - Training cost reference: 230M structures took 498 GPU-h and 1B took 2,778 GPU-h. Even 25-50M structures (54-108 GPU-h) gave 16.8-18.1% NPLIB1 top-1 (Table 13).
- **What it predicts for us.**
  - We know the formula and our queries are NP-like, which is closer to NPLIB1 than MassSpecGym. A FRIGID-class decoder could plausibly put the exact structure in its top-10 for roughly a quarter to a third of queries whose truth is generatable, at NPLIB1-like encoder quality (24-33% top-10, Table 1).
  - Performance falls steeply with encoder quality (Table 9), and our MIST-equivalent fingerprint quality is what matters.
  - FRIGID ranks well among its own samples: top-1 is close to top-10, especially on MassSpecGym (18.29 vs 22.00). We would still merge its candidates into our pool and let our forward/inverse reranker decide.
- **Most transferable idea: seeded, verifier-targeted remasking.** Algorithm 1 refines existing SAFE strings by masking only the tokens that a forward model says are unsupported by the spectrum and re-denoising them under formula and fingerprint conditioning. This is exactly analog generation around our retrieved candidates:
  - Our top-20 retrieved candidates often share the truth's scaffold (median nearest Tanimoto 0.64).
  - We could seed X_top with retrieved candidates whose formula matches or nearly matches, use our own forward model's peak-to-fragment attributions in place of ICEBERG to compute per-atom consistency, remask inconsistent SAFE tokens, and denoise with a clean-trained MDLM.
  - Table 5 shows targeting beats random remasking and resampling at equal budget (25.03% vs 21.5% top-1).
  - Table 3 shows the trick also lifts a different backbone (DiffMS 8.34% to 13.33% top-1), so the remask-and-redenoise logic is model-agnostic.
  - A needed piece is formula-preserving edits: FRIGID only filters by formula after generation.
- **Compute.**
  - FRIGID-base takes 6.58 s per spectrum for 128 samples on an RTX 6000 Ada (Table 2). The full refinement is 86.49 s per spectrum.
  - On a T4 in fp16 (no bf16), expect several times slower. That is not measured by the paper; it is our estimate from relative GPU throughput, so treat it as uncertain.
  - With a few hundred to thousands of queries under a Kaggle time limit, only a small number of refinement rounds, or refinement on a subset of queries, is affordable.
  - ICEBERG simulation at 9 collision energies per candidate is a large part of the refinement cost. Our existing forward model may be cheaper.
- **Other reusable pieces.**
  - NGBoost formula-to-length predictor: tiny and directly useful for any length-conditioned decoder.
  - The set-of-active-bits fingerprint encoder with probability threshold 0.187.
  - Formula-first, then fingerprint-Tanimoto ranking: a simple baseline ranking for generated candidates before our reranker.
