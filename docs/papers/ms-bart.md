# MS-BART: Unified Modeling of Mass Spectra and Molecules for Structure Elucidation

| | |
|---|---|
| Authors, venue, year | Yang Han, Pengyu Wang, Kai Yu, Xin Chen, Lu Chen (Shanghai Jiao Tong University X-LANCE Lab; Suzhou Laboratory; Shanghai Innovation Institute). NeurIPS 2025 (arXiv comment). arXiv v1, 23 Oct 2025 (the only version). |
| Links | arXiv https://arxiv.org/abs/2510.20615 ; code https://github.com/OpenDFM/MS-BART (no license file as of 2026-10-09) ; data and weights https://figshare.com/articles/dataset/MS-BART-Model-Weights-Data/30393544 |
| Full text | [full/ms-bart.md](full/ms-bart.md) |
| Task | de novo generation (fingerprint-mediated: MIST fingerprint to SELFIES) |
| Input → output | MS/MS spectrum + formula → MIST 4096-bit fingerprint posterior → thresholded bit tokens → SELFIES; 100 samples reranked by formula distance |

## Claim in one paragraph

MS-BART turns a spectrum into a sequence of "fingerprint tokens". A pretrained MIST model predicts a 4096-bit Morgan fingerprint, the posterior is thresholded, and each active bit becomes a token such as `<fp0123>`. A BART-base encoder-decoder, trained from scratch, then translates these tokens into SELFIES. Pretraining uses about 4M molecule-fingerprint pairs computed with RDKit, with denoising and translation tasks. The model is then fine-tuned on MIST-predicted fingerprints of the benchmark training spectra. Finally, a contrastive rank loss aligns sequence likelihood with Tanimoto similarity to the true molecule ("chemical feedback"). The formula is not a model input; it is used only to rerank the 100 sampled candidates.

With formula-distance reranking, MS-BART reaches 7.45% top-1 and 10.99% top-10 exact match (full InChIKey) on NPLIB1, and 1.07% and 1.11% on MassSpecGym. It is below DiffMS on accuracy (8.34% and 2.30% top-1) but better on its reported MCES and Tanimoto (Table 1). With the gold (oracle) fingerprint as input it reaches 73.50% top-1 on NPLIB1 and 47.56% on MassSpecGym, so the MIST encoder is the bottleneck. Inference takes about 3 s per spectrum on an RTX 4090 with beam 100, which the authors say is "53x" faster than DiffMS at about 160 s (Sec. 4.6).

## Method

- **Spectrum tokenisation (Sec. 3.1, Eq. 1).**
  - A pretrained MIST model takes the spectrum, conditioned on the formula, and outputs per-bit probabilities over a 4096-bit Morgan fingerprint.
  - Bits with p_i >= epsilon are set active. Epsilon is 0.2 for NPLIB1, "chosen empirically" after seeing that most probabilities were below 0.3 (App. A). For MassSpecGym, epsilon is 0.11, the best validation top-1 Tanimoto in a sweep from 0.10 to 0.20 (App. A, Table 4). All values in that sweep fall between 0.1636 and 0.1678.
  - Each active bit becomes the token `<fp{i:04d}>`.
  - Pretraining fingerprints are computed with RDKit from the molecules. The paper does not state the Morgan radius for the input fingerprint; the 2048-bit radius-2 setting in Sec. 4.2 refers to the evaluation Tanimoto.
- **Molecule representation.** Canonical SELFIES with a 185-token vocabulary (following [15]).
- **Backbone (Sec. 4.3).** BART-base, randomly initialised. Maximum length is 512 during pretraining and 256 for fine-tuning and alignment.
- **Pretraining (Sec. 3.2, App. B).** Four conditional-generation tasks, all trained with cross-entropy:
  1. SELFIES denoising with 30% of tokens masked.
  2. Fingerprint-to-SELFIES translation.
  3. and 4. Hybrid denoising: [FP, <fps_sep>, masked SELFIES] in either order, predicting the full SELFIES.

  Training setup: 4x A800-80GB, bf16, per-device batch 96 with 2 gradient-accumulation steps (effective batch 768), 3 epochs, 10k warm-up steps to a peak learning rate of 6e-4, cosine decay to 1e-5. Pretraining took about 34 h.
- **Fine-tuning (Sec. 3.3, App. B).** Cross-entropy from MIST-predicted fingerprint tokens to SELFIES on the benchmark training set. Single A800, learning rate 5e-5, batch 128. Early stopping on validation top-1 Tanimoto with patience 3. On MassSpecGym, [M+Na]+ spectra are removed from fine-tuning and alignment but kept in the test set (Sec. 4.4).
- **Alignment with chemical feedback (Sec. 3.4, Eqs. 3-5).**
  - For each training fingerprint, generate n candidates and rank them by Tanimoto to the ground truth.
  - Apply a contrastive rank loss: L_rank = sum over pairs i<j with Ps(S_i) > Ps(S_j) of max(0, P(S_j) - P(S_i) + gamma_ij), where gamma_ij = (j - i) * gamma.
  - Total loss: L = L_ce + alpha * L_rank. The final alpha is 5.
  - The encoder is frozen; only the decoder is updated.
  - Hyperparameter grid (App. B, Table 6): learning rate {1e-5, 5e-5}, gamma {0.05, 0.1, 0.2}, alpha {1, 3, 5}, candidates {3, 5}, length penalty {1.4, 1.6}. Selection is by validation top-1 Tanimoto. The chosen gamma and candidate count are not reported.
  - The ground truth is used only for training-set labels, so this is a form of supervised preference tuning (BRIO-like). It does not use test information.
- **Decoding and ranking (Sec. 4.2, Eq. 6, Sec. 4.6).**
  - Decoding is "beam-search multinomial sampling" with beam width 100, producing 100 molecules per spectrum.
  - Candidates are reranked by formula atom-count L1 distance D(F1, F2) = sum over atoms of |n_a - m_a| to the given formula. Ties are broken by model log-probability.
  - The paper does not state whether duplicates are merged or invalid or wrong-formula candidates are filtered; wrong-formula candidates are simply ranked lower.
  - Results are insensitive to temperature (0.2, 0.4 and 0.8 give identical accuracy; App. D, Table 8).
- **Formula use.** The formula enters only through MIST (which conditions on it) and the reranking step. The generator does not see it (Limitations, Sec. 7).
- **MIST encoder used.** The text says only "we employ the pretrained MIST model [18]" (Sec. 3.1), citing Goldman et al. 2023. It does not say which checkpoint, who trained it, or on what data, and it does not mention the padding-mask bug in batched MIST later reported by MassSpecGym-in-the-Wild (Sec. 6.1). So the paper is silent on whether it used the DiffMS-released MIST, its own retrained MIST, or another.
  - The Figshare release README labels the MassSpecGym folder `mist # retrained with clean CANOPUS dataset`. That comment is ambiguous, and the paper does not explain it.
  - The current README (2026-10) adds FRIGID's `mist_msg.pt` and `mist_canopus.pt` as alternative encoders. The published numbers predate FRIGID, so they cannot use those encoders.

## Data

- **Pretraining corpus (Sec. 3.2, App. B, Table 5).**
  - "4M fingerprint-molecule pairs" built from the MassSpecGym "refined subset of the 4M unlabeled molecules", which excludes molecules within MCES < 2 of any MassSpecGym test-fold molecule.
  - For the NPLIB1 model, molecules with maximum Tanimoto > 0.5 to any NPLIB1 test molecule were also removed. Before filtering, about 3% of pretraining molecules were similar to NPLIB1 test molecules: Table 5 puts 3.79% in the 0.5-0.6 band and 3.50% in total above 0.6. By my sum, 7.29% lie above 0.5 (the paper's "approximately 3%" matches only the above-0.6 share). The size after filtering is not given.
  - The MassSpecGym paper describes its 4M set as "4 million molecules spanning a diverse range of chemical classes" and attributes it to a single reference (full/massspecgym.md, Sec. 2.6 and App.). Our earlier lookup traced that reference to Dührkop et al. 2021 (CANOPUS). The sources behind that set were not verified here. They plausibly include biomolecule databases such as HMDB.
  - **Forbidden-data flag (uncertain):** the pretraining molecules may include HMDB- or NPAtlas-derived structures. Treat the released pretrained weights as possibly HMDB-contaminated until the 4M set's provenance is checked.
- **Experimental data (Sec. 4.1).**
  - NPLIB1 (the CANOPUS GNPS subset, presumably the DiffMS/MIST split; the split is not restated).
  - MassSpecGym (MCES-based split, 231k spectra).
  - The authors decline NIST23, which MADGEN uses, because of its licence.
- **MIST training data.** The paper does not state it (see Method). DiffMS-era MIST checkpoints were trained on the benchmark training folds.
- No NIST in training or evaluation. HMDB status is uncertain via the 4M set.

## Results

**Conditioning for all numbers:**
- The formula is known, but it is used only for reranking and inside MIST.
- 100 sampled molecules per spectrum (beam width 100); top-k after formula-distance reranking.
- Accuracy is a **full InChIKey** match, which is stereo-sensitive and stricter than InChIKey-14.
- Tanimoto uses Morgan radius 2 with 2048 bits.
- MCES: per MS-GPT App. B.6, Table 8, the released MS-BART evaluator uses threshold 15, canonical SMILES, a fallback of 15 for failed pairs and 100 for no candidates, and PuLP with no time limit. DiffMS uses threshold 100 with tautomer canonicalisation. **MS-BART's MCES values are therefore capped-threshold and not directly comparable to the DiffMS MCES values in the same table.** This undercuts the claimed MCES lead.
- Rows marked * are copied from MassSpecGym and DiffMS. The MADGEN and DiffMS rows are unmarked; they match values in those papers but may come from a different source.

**Table 1: main results.**

| Benchmark | Model | Top-1 acc | Top-1 MCES | Top-1 Tan | Top-10 acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol* | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| NPLIB1 | MIST + Neuraldecipher* | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| NPLIB1 | MIST + MSNovelist* | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| NPLIB1 | MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| NPLIB1 | DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| NPLIB1 | MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| NPLIB1 | MS-BART (gold fingerprint) | 73.50% | 2.14 | 0.90 | 79.12% | 1.60 | 0.94 |
| MassSpecGym | SMILES Transformer* | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MassSpecGym | SELFIES Transformer* | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| MassSpecGym | Random Generation* | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MassSpecGym | Spec2Mol* | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MassSpecGym | MIST + Neuraldecipher* | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| MassSpecGym | MIST + MSNovelist* | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| MassSpecGym | MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MassSpecGym | DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MassSpecGym | MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| MassSpecGym | MS-BART (gold fingerprint) | 47.56% | 3.26 | 0.85 | 64.62% | 2.02 | 0.93 |

The gold-fingerprint rows feed the true molecule's fingerprint, an oracle input. They measure the decoder alone.

**Table 2: pretraining-task ablation on NPLIB1** (same metric order).

| Pretraining | Top-1 acc | Top-1 MCES | Top-1 Tan | Top-10 acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| None | 1.71% | 12.93 | 0.27 | 3.05% | 11.36 | 0.34 |
| Sd (SELFIES denoising only) | 0.37% | 14.41 | 0.24 | 0.98% | 12.42 | 0.32 |
| Trans (FP to SELFIES only) | 6.23% | 9.37 | 0.42 | 10.26% | 7.98 | 0.50 |
| Hybrid only | 5.13% | 9.96 | 0.41 | 7.81% | 8.87 | 0.48 |
| All (MS-BART) | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |

**Table 3: hyperparameter ablations.**
- MassSpecGym threshold epsilon:
  - 0.11: 1.07% / 16.47 / 0.23 / 1.11% / 15.12 / 0.28
  - 0.15: 1.20% / 16.88 / 0.23 / 1.20% / 15.45 / 0.28
  - 0.20: 1.19% / 17.27 / 0.23 / 1.20% / 15.75 / 0.28
- NPLIB1 rank-loss weight alpha:
  - 1: 7.08% / 10.56 / 0.44 / 12.45% / 9.10 / 0.52
  - 3: 7.20% / 9.53 / 0.44 / 10.50% / 8.21 / 0.51
  - 5: 7.45% / 9.66 / 0.44 / 10.99% / 8.31 / 0.51

The best test-set configuration is not the one selected on validation, as the authors note.

**Stage ablation on MassSpecGym (Sec. 4.5, Fig. 3; text values only).** Pretrain only: 0.00% / 0.01% top-1 / top-10. Pretrain + FT: 1.07% / 1.12%. Alignment leaves accuracy unchanged (1.07% / 1.11%) and improves Tanimoto and MCES. Table 8 also shows Pretrain-FT at 1.07% / 1.12% with Tanimoto 0.22 / 0.27.

**Table 7: InChIKey-14 (2D) accuracy.** NPLIB1 7.45% / 10.99%, identical to full InChIKey. MassSpecGym 1.26% / 1.28%, against 1.07% / 1.11% with the full key.

**Speed (Sec. 4.6, Fig. 5).**
- About 3 s per spectrum on an RTX 4090 at beam 100, against about 160 s for DiffMS ("53x").
- On an A800 over the full MassSpecGym test fold, latency scales linearly with beam width from 10 to 100, and accuracy rises with beam width. The per-beam values appear only in Fig. 5.
- MS-GPT later remeasured MS-BART on an RTX 6000 Ada at B=100, but its Figure 1 values are figure-only.

**Later re-reporting.** MS-GPT Table 1 copies MS-BART's numbers unchanged: 7.45 / 9.66 / 0.44 / 10.99 / 8.31 / 0.51 on NPLIB1 and 1.07 / 16.47 / 0.23 / 1.11 / 15.12 / 0.28 on MassSpecGym.

## Limitations and caveats

- **MIST is the bottleneck,** as the authors concede (Sec. 7). The decoder recovers 73.5% / 47.6% top-1 from oracle fingerprints but only 7.45% / 1.07% from MIST.
  - The MIST checkpoint is unspecified. MassSpecGym-in-the-Wild (Sec. 6.1) reports a padding-mask bug in batched MIST and shows that MIST checkpoint choice can swing downstream results by an order of magnitude. CoRe-Gen App. B Table 7 shows that swapping only the encoder moves MassSpecGym top-1 from 1.23% to 20.02%.
  - Because the paper does not say which checkpoint or code path it used, its MassSpecGym numbers may reflect a weak or buggy encoder rather than the decoder.
- **MCES comparisons are not like-for-like** (threshold 15 vs 100; see Results). The "SOTA on 5/12 metrics" claim rests largely on MCES and Tanimoto.
- **Little top-k diversity.** Top-10 is barely above top-1 on MassSpecGym (1.11% vs 1.07%), and temperature has no effect. The 100 samples are probably highly redundant, so the candidate set offers little recall headroom.
- **Pretraining corpus.** Its provenance (MassSpecGym 4M set) is not traced to source databases and may include HMDB. Decontamination is at MCES < 2 (MassSpecGym) and Tanimoto > 0.5 (NPLIB1). This is stronger than exact-match removal, and the authors blame it for trailing DiffMS.
- **Na+ excluded from training** but kept in the MassSpecGym test set, which depresses MassSpecGym numbers.
- **Unreported settings.** The selected alignment hyperparameters (gamma, candidate count, learning rate) are not reported. The NPLIB1 epsilon was chosen by inspection.
- **No licence** on the code repository, so reuse rights are unclear.

## Relevance to CASMI

- **Setting match.** The formula is known for us, but MS-BART's generator ignores it; the formula only reranks by atom-count distance. A formula-filtered pool from MS-BART would contain few unique correct-formula structures. On natural-product-like data (NPLIB1), expect under 11% top-10 with a stock MIST encoder (Table 1). That is far below fingerprint-band samplers such as MS-GPT (41.07% top-10, MS-GPT Table 1) and FRIGID.
- **Useful idea: fingerprint-bit tokenisation.** Representing a fingerprint posterior as a set of bit tokens, so that any seq2seq model can read it, is simple and is reused by MS-GPT, whose fingerprint encoder takes active-bit tokens. The large gap between gold and predicted fingerprints says that better fingerprint posteriors matter more than decoder tricks. This also holds for our inverse model.
- **Useful idea: rank-loss alignment.** Aligning sequence likelihood to Tanimoto against the truth (L_ce + alpha * L_rank) is a cheap way to make sampling order track similarity. It is applicable if we train any generator for analog proposals around our retrieved candidates.
- **Speed.** About 3 s per spectrum at beam 100 on an RTX 4090. A T4 in fp16 is several times slower than a 4090, so expect on the order of 10 s per spectrum, which is borderline for large query batches. This is an extrapolation, not measured.
- **Licensing and provenance.** There is no licence on the code. The Figshare weights include MIST checkpoints of unclear training data, and the pretraining set may include HMDB. Not recommended as a drop-in dependency.

**Response to an agent message (MIST encoder caveat).** MS-BART's text says only "we employ the pretrained MIST model [18]" (Sec. 3.1). It is silent on which checkpoint (DiffMS-released, MIST vDiffMS, own retraining or other) and on the batched-MIST padding-mask bug. The Figshare README comment "retrained with clean CANOPUS dataset" for the MassSpecGym MIST is not explained in the paper.
