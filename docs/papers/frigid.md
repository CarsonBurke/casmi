# FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

| | |
|---|---|
| Authors, venue, year | Montgomery Bohde, Hongxuan Liu (equal contribution), Mrunali Manjrekar, Magdalena Lederbauer, Shuiwang Ji, Runzhong Wang, Connor W. Coley (MIT, Texas A&M). ICML 2026 (PMLR 306). arXiv v1 17 Apr 2026, v2 27 Jul 2026, **v3 25 Oct 2026 (this entry)** |
| Links | arXiv https://arxiv.org/abs/2604.16648 ; code https://github.com/coleygroup/FRIGID (Apache-2.0, adapted from NVIDIA GenMol) ; MIST training code https://github.com/coleygroup/MIST ; checkpoints https://zenodo.org/records/23543494 (v3, Apache-2.0, 2.61 GB; MIST v3 encoders at https://zenodo.org/records/23303289, MIT). 19685145 is the deprecated v2 record (CC-BY-NC-4.0, test-informed encoders). Code audit: [frigid-code-2026-11](frigid-code-2026-11.md) |
| Full text | [full/frigid.md](full/frigid.md) (v3 PDF text) |
| Task | de novo generation (spectrum -> fingerprint -> structure), with forward-model-guided iterative refinement |
| Input → output | MS/MS spectrum + molecular formula (ground truth in main results) → MIST 4096-bit fingerprint → SAFE strings from a masked diffusion LM → ranked SMILES |

## Version changes (2026-11-19): v2 → v3

v3 retracts the v2 headline numbers. The v2 MIST encoders were trained with ICEBERG-simulated spectra of
PubChem molecules **selected to closely resemble the test molecules** (exact test structures excluded by 2D
InChIKey, but the augmentation pool was chosen with test-set structural information; App. B.2.3). v3 retrains MIST
from scratch with GLACIER-simulated spectra of test-agnostic pools: **MIST 2M-aug** (NPLIB1; 2,000,000 PubChem
molecules, val/test InChIKeys removed, 40M synthetic spectra) and **MIST 4M-aug** (MassSpecGym; the official
MassSpecGym v1.0 4M molecules at MCES > 2 from test, 78.45M synthetic spectra; GLACIER trained on the MSG training
split). The decoder is unchanged. The authors say the v2 checkpoint "was quickly adopted by several subsequent
studies" and that they contacted those authors (App. B.2.3). MS-GPT used it (see [ms-gpt](ms-gpt.md)).

| Change | v2 | v3 | Where |
|---|---|---|---|
| NPLIB1 FRIGID top-1 / top-10 | 25.03% / 33.37% | **14.16% / 25.27%** | Table 1, Table 12 |
| NPLIB1 FRIGID-base top-1 / top-10 | 19.80% / 24.41% | 13.31% / 20.15% | Table 1, Table 12 |
| MSG FRIGID top-1 / top-10 | 18.29% / 22.00% | **9.05% / 12.23%** | Table 1, Table 12 |
| MSG FRIGID-base top-1 / top-10 | 16.09% / 18.19% | 8.21% / 9.82% | Table 1, Table 12 |
| MSG test set | 17,082 spectra (474 with atoms outside MIST's set dropped) | all 17,556 | Table 12 caption |
| MIST + MolForge† (same encoder as FRIGID) | NPLIB1 2.24% / 5.11%; MSG 10.73% / 14.48% (vDiffMS, B=1) | NPLIB1 5.62% / 11.36%; MSG **3.29% / 5.65%** (4M-aug) | Table 1, Table 6 |
| MIST fingerprint Tanimoto on MSG | 0.457 | 0.433 (4M-aug) | Table 6 |
| Fingerprint threshold | 0.187 | 0.2042523548 (NPLIB1), 0.1879101470 (MSG), calibrated by on-bit count | Sec. 3.2 footnote, B.3 |
| Refinement rounds | unstated, "up to 25" | **R = 11: initial generation + 10 refinements** | Table 1 caption, B.3 |
| Refinement cost (NPLIB1) | 86.49 s / sample | 41.3 s / sample | Table 3 |
| Refinement gain (10 rounds over base) | "14-26% relative" | "6.4-10.2% relative" (NPLIB1 +0.85 pt top-1, +5.12 pt top-10; MSG +0.84 / +2.41) | Sec. 5.3, Table 1 |
| Compute-matched naive scaling (random remask / resample from scratch) | Table 5: 21.54% / 21.17% vs 25.03% | **removed**; no v3 evidence that ICEBERG targeting beats equal-budget resampling | (v2 Table 5) |
| Formula unknown (top-5 MIST-CF), NPLIB1 | FRIGID 21.79% / 30.14%; MSG 14.28% / 17.43% | FRIGID 12.33% / 20.76% (fixed FP); 11.48% / 21.00% (FP rebuilt with matched preprocessing); **no MSG row** | Table 7 |
| By fingerprint quality (top-1, bins [0,.25) [.25,.5) [.5,.75) [.75,1]) | NPLIB1 0 / 6.09 / 23.55 / 60.00; MSG 0.2 / 3.00 / 7.68 / 42.44 | NPLIB1 **0 / 0 / 10.71 / 52.44**; MSG **0 / 0.06 / 8.50 / 63.05** | Table 8 |
| End-to-end spectrum conditioning (NPLIB1 top-1 base / refined) | 18.30 / 24.28 (MSG 6.05 / 11.13) | **5.13 / 7.69**; no MSG row | Table 9 |
| Pretraining scale table | 8 rows incl. 12.5M and 230.4M; 1.0B = 25.03% | 6 rows; 3.2M 5.25% → 1.0B 14.16% | Table 13 |
| Largest-model optimisation | 400k steps, batch 576 | 1,000,000 steps, batch 1024, cosine T_max 400k | B.2.1 |
| Close/meaningful match | NPLIB1 FRIGID top-1 80.20 / 57.41 | 80.59 / 51.89; MSG FRIGID 80.15 / 31.95 top-1, 88.45 / 42.17 top-10 | Table 4 |
| Sensitivity grid (NPLIB1) | top-1 22.67-25.03% | 13.80-15.02%; default is no longer the best (p_max = 1.0 gives 15.02%) | Table 5 |
| Table numbering | 13 tables | Table 5 (naive scaling) removed; new Table 12 (v2 vs v3) | |

Reading the change: on the honest encoder the decoder adds little beyond what fingerprint quality already fixes.
The near-analog augmentation was worth +9.2 pt top-1 on MassSpecGym and +10.9 pt on NPLIB1, more than the whole
refinement stage and more than the gap between FRIGID and DiffMS in v2. Every 2026 number that used the v2 "MIST
vFRIGID" encoder (MS-GPT 23.91% MSG, Wild v1's 53.76% retrieval hit@1, our docs that quote it) is inflated by the
same mechanism, by an unknown amount per method.

## Claim in one paragraph

FRIGID-base is a 12-layer masked diffusion language model (MDLM, GenMol-style) that generates BPE-tokenized SAFE
strings conditioned, via cross-attention, on the formula (element counts) and a MIST-predicted fingerprint (as a
set of active bits). It is pretrained for one epoch on up to ~1B unlabeled structures (fingerprints and formulas
computed from the structures; no spectra) and never fine-tuned on spectra. FRIGID adds inference-time scaling:
ICEBERG simulates spectra of the current best candidates and attributes simulated peaks to fragments and atoms.
Tokens covering atoms in fragments whose simulated peaks are absent from the experimental spectrum are remasked
and re-denoised. With the formula known and the test-agnostic encoders of v3, top-1 exact match is 14.16% on NPLIB1
(FRIGID-base 13.31%; DiffMS 8.34%) and 9.05% on MassSpecGym (FRIGID-base 8.21%; DiffMS 2.30%) (Table 1). Top-1
grows with pretraining compute (Fig. 1, Table 13: 5.25% at 3.2M structures to 14.16% at 1.0B) and modestly with
refinement rounds (Fig. 4, figure only).

## Method

- **Conditioning.** Formula C is a count vector over 30 elements. Each element gets element, count (clipped at 200)
  and positional embeddings, giving a 30-token sequence with zero-count elements masked (App. B.1). The fingerprint
  f is a 4096-bit radius-2 Morgan fingerprint predicted by MIST. At inference, active bits are those with MIST
  probability above a threshold calibrated so the predicted on-bit count matches the reference count on
  validation spectra (0.2042523548 NPLIB1, 0.1879101470 MSG; Sec. 3.2 footnote). During training the true
  fingerprint's non-zero bits are used (App. B.1). At most 256 active indices are kept; each gets a learned
  embedding, followed by 3 self-attention layers without positional encoding (a permutation-invariant set
  encoder). The formula and fingerprint token sequences are concatenated and injected by a shared cross-attention
  sublayer in every transformer block. Fingerprint conditioning dropout 0.25, formula dropout 0 (v3 App. B.1 now
  states this consistently).
- **Backbone.** BERT-style transformer encoder: 12 layers, d=896, 14 heads, FFN 3072, dropout 0.1. Vocabulary is
  1880 BPE SAFE tokens; maximum length 256. The best model has 247.0M parameters. The public README/config
  describe a 182.2M model (d=768, 12 heads), so the released checkpoint is probably not the 1B-structure model
  behind the headline numbers (not verified).
- **Objective.** MDLM masked-token NLL with a log-linear schedule, continuous time, antithetic sampling, EMA 0.9999.
  Auxiliary formula loss weight zero.
- **Length prediction.** NGBoost maps element counts to Normal(mu, sigma^2) over SAFE token length. Sample
  L ~ N(mu, lambda*sigma^2), round, and clip. The masked prior is [BOS] + L x [MASK] + [EOS].
- **Sampling.** At each step, sample provisional tokens at masked positions; confidence is the max softmax
  probability plus annealed Gumbel noise; unmask the single most confident position.
- **Ranking.** Candidates whose formula matches are prioritised, then ranked by Tanimoto between the candidate's
  fingerprint and the MIST-predicted fingerprint (Fig. 2, App. B.3). Dedup by connectivity (stereo-agnostic).
  Budget: B=128 per round (B.3); B.4 says "FRIGID and DiffMS generate 100 samples" for the latency benchmark, an
  internal inconsistency.
- **ICEBERG-guided refinement (Sec. 4, Algorithm 1, App. B.3).**
  - The verifier is ICEBERG (MAGMa-supervised fragment generator plus intensity model, contrastively fine-tuned
    against decoys), retrained per benchmark on that benchmark's training split only: NPLIB1 6,810 structures /
    9,272 spectra; MassSpecGym 13,543 / 101,573 (Table 11).
  - Round 1: B=128 candidates from scratch. Rounds r > 1: take the top M=12 unique pool candidates by fingerprint
    Tanimoto; simulate [M+H]+ at 10-90 eV in steps of 10; a few informative simulated peaks are "matched" if within
    20 ppm of an experimental peak, else "hallucinated"; precursor ignored.
  - Atom score S_a = sum over simulated fragments containing a of (+1 matched, -gamma hallucinated), gamma=1,
    normalised to [-1, 1]. Token score = min over its atoms. P_mask = p_max * |S_token| if S_token <= 0, else 0;
    p_max = 0.75.
  - N=8 masked variants per candidate are re-denoised under the original conditions (up to 96 refined samples);
    the remaining 32 are fresh samples. The pool persists and is re-ranked by fingerprint Tanimoto with
    formula-match priority. **ICEBERG guides which tokens to remask; it does not rank the final list.**
  - v3 fixes R = 11 (initial + 10 refinements) for both datasets.
- **Training compute.** Largest run: 1,000,000 steps, global batch 1024, bf16, AdamW, peak LR 3e-4, 50k warmup,
  cosine (T_max 400k), 2777.77 A100 GPU-hours for 1.0B structures (Table 13; B.2.1). No fine-tuning on spectra.
- **MIST encoders (new in v3, App. B.2.3).** 72.3M parameters each; 4096-bit Morgan output from peak-formula
  annotations (up to 10 peaks); 4 peak-attention layers, 16 heads, 4 refinement layers, hidden 1024; cosine +
  0.1 soft-Tanimoto + 0.4 iterative supervision; half the spectra augmented by peak dropping and intensity jitter.
  Each batch has 8,192 synthetic pairs plus 900 (NPLIB1) or 300 (MSG) experimental pairs; about 50 passes over the
  synthetic corpus (244,150 / 478,850 steps). Synthetic spectra: [M+H]+ and [M+Na]+, Orbitrap and QTOF, 5
  collision energies.

## Data

- **Decoder pretraining.** SAFE-GPT corpus (Noutahi et al. 2023), up to 1B structures; about 17% of its SAFE
  strings are invalid and kept with an all-zero condition mask. NPLIB1 and MassSpecGym test and validation
  structures removed by 2D InChIKey only (App. B.2.1). Close analogs remain.
  - **Forbidden-data flag (our check, not stated in the paper):** the Hugging Face card for datamol-io/safe-gpt
    says the corpus is ZINC20 (~1.0B) plus UniChem (~188M). UniChem lists HMDB as a source (EBI UniChem API,
    queried 2026-10-09). The decoder checkpoints were therefore very likely pretrained on a corpus that contains
    HMDB structures. HMDB has been allowed since the Oct 17 host clarification, so this is no longer a blocker.
- **MIST augmentation pools (v3).** NPLIB1: 2,000,000 PubChem molecules drawn by hash priority from a 104.3M-entry
  catalogue after removing val/test InChIKeys (no analog filter). MSG: the MassSpecGym v1.0 4M set (MCES > 2 from
  test). The GLACIER simulators are trained on each benchmark's experimental training split. MassSpecGym-in-the-Wild
  v2 classifies this 4M-aug setting as leakage-free (its Table 1, Setting 4).
- **Evaluation.** NPLIB1 (CANOPUS) standard DiffMS/MIST split; MassSpecGym MCES split (test at MCES >= 10 from
  train), all 17,556 test spectra in v3. Main results use the ground-truth formula. NIST is not used.

## Results

All results assume the **ground-truth formula** unless marked, use a MIST-predicted fingerprint (2M-aug on NPLIB1,
4M-aug on MSG), and are ranked by formula match then Tanimoto to the predicted fingerprint. FRIGID-base: 128
samples. FRIGID: FRIGID-base plus 10 rounds of ICEBERG refinement, B=128, M=12, N=8, p_max=0.75, gamma=1.

**Table 1 (main results, formula known).** Baselines other than MIST + MolForge† are copied from earlier papers and
keep their original encoders. MIST + MolForge† is FRIGID's reimplementation on the same 2M/4M-aug encoders.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| **NPLIB1** | | | | | | |
| Spec2Mol | 0.00% | 48.57 | 0.12 | 0.00% | 17.58 | 0.16 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| MIST + Neuraldecipher | 2.32% | 10.26 | 0.35 | 6.11% | 8.53 | 0.43 |
| MIST + MolForge† | 5.62% | 20.72 | 0.43 | 11.36% | 10.55 | 0.52 |
| MIST + MSNovelist | 5.40% | 13.10 | 0.34 | 11.04% | 8.57 | 0.44 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| DiffMS | 8.34% | 10.46 | 0.35 | 15.44% | 8.54 | 0.47 |
| FRIGID-base | 13.31% | 7.58 | 0.50 | 20.15% | 6.16 | 0.56 |
| FRIGID | 14.16% | 7.16 | 0.51 | 25.27% | 5.79 | 0.58 |
| **MassSpecGym** | | | | | | |
| MIST + MSNovelist | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 |
| Spec2Mol | 0.00% | 36.78 | 0.12 | 0.00% | 36.02 | 0.16 |
| MIST + Neuraldecipher | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MS-BART | 1.26% | 16.47 | 0.23 | 1.28% | 15.12 | 0.28 |
| DiffMS | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 |
| MIST + MolForge† | 3.29% | 31.77 | 0.31 | 5.65% | 16.67 | 0.40 |
| FRIGID-base | 8.21% | 13.16 | 0.38 | 9.82% | 11.65 | 0.43 |
| FRIGID | 9.05% | 12.60 | 0.39 | 12.23% | 11.41 | 0.43 |

- MS-BART MSG accuracy is now the 2D-InChIKey figure from its App. C (1.26% / 1.28%; v2 printed 1.07 / 1.11).
- The DiffMS, MADGEN, MSNovelist and Neuraldecipher rows use their own (older) encoders, including the DiffMS-released
  MIST checkpoint that Wild could not reproduce. The comparison is therefore not encoder-matched except for MolForge.
- FOAM keeps the best top-10 MCES and Tanimoto on MSG (6.06, 0.53), and its 10.28% top-10 is close to FRIGID's 12.23%.
- MassSpecGym in the Wild v2 additionally shows that full-InChIKey matching on the same FRIGID predictions gives
  4.97% / 6.80% (its Table 11).

**Table 2 (inference cost of the backbone).** One NVIDIA RTX 6000 Ada, NPLIB1 samples; total time for all samples
per spectrum.

| Model | Params | s / spectrum | Speedup vs DiffMS |
|---|---|---|---|
| DiffMS | 53.2M | 131.2 | 1.00x |
| MADGEN | 2.51M | 23.80 | 5.51x |
| FRIGID (base) | 247.0M | 6.58 | 20.0x |

**Table 3 (ICEBERG refinement applied to DiffMS, NPLIB1, formula known).** DiffMS + ICEBERG is copied unchanged from
v2 (11 rounds); its encoder is DiffMS's, not 2M-aug.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | Compute (s/sample) |
|---|---|---|---|---|---|---|---|
| DiffMS | 8.34% | 10.46 | 0.35 | 15.44% | 8.54 | 0.47 | 131.21 |
| DiffMS + ICEBERG | 13.33% | 9.30 | 0.43 | 23.29% | 6.91 | 0.54 | 1423.30 |
| FRIGID-base | 13.31% | 7.58 | 0.50 | 20.15% | 6.16 | 0.56 | 6.58 |
| FRIGID | 14.16% | 7.16 | 0.51 | 25.27% | 5.79 | 0.58 | 41.3 |

Refinement now adds +5.0 pt top-1 to DiffMS but only +0.85 pt to FRIGID-base on NPLIB1. The weaker the base
sampler, the more the verifier-targeted resampling helps; FRIGID-base already proposes most of what refinement
can reach.

**Table 4 (validity and close/meaningful match; RDKit-fingerprint Tanimoto >= 0.4 / >= 0.675).**

| Model | Valid | Top-1 meaningful | Top-1 close | Top-10 meaningful | Top-10 close |
|---|---|---|---|---|---|
| NPLIB1 DiffMS | 100% | 77.10% | 42.82% | 87.50% | 59.03% |
| NPLIB1 MIST + MolForge† | 79.88% | 68.13% | 39.19% | 81.20% | 52.14% |
| NPLIB1 FRIGID-base | 100% | 79.49% | 49.08% | 87.06% | 60.56% |
| NPLIB1 FRIGID | 100% | 80.59% | 51.89% | 87.91% | 61.29% |
| MSG DiffMS | 100% | 78.56% | 28.28% | 96.67% | 51.74% |
| MSG FOAM | 100% | 78.00% | 35.55% | 93.66% | 62.94% |
| MSG MIST + MolForge† | 73.70% | 56.39% | 22.40% | 79.00% | 30.84% |
| MSG FRIGID-base | 100% | 79.54% | 30.20% | 88.81% | 40.87% |
| MSG FRIGID | 100% | 80.15% | 31.95% | 88.45% | 42.17% |

On MSG, DiffMS and FOAM beat FRIGID on top-10 close and meaningful match.

**Table 5 (sensitivity, NPLIB1).** gamma in {1, 5, 10}, p_max in {0.25, 0.5, 0.75, 1.0}, (M, N) in {(12, 8), (6, 6),
(16, 4), (8, 12)}: top-1 13.80-15.02%, top-10 23.93-26.13%. The default (gamma 1, p_max 0.75, M 12, N 8) gives
14.16 / 25.27; p_max 1.0 gives 15.02 / 25.27; (M, N) = (6, 6) gives 14.53 / 26.13. The spread (about 1.2 pt top-1)
is larger than the refinement gain itself (0.85 pt).

**Table 6 (MIST checkpoints and batch size, MSG).**

| Model | MIST FP Tanimoto | Top-1 Acc | Top-1 Tan | Top-10 Acc | Top-10 Tan |
|---|---|---|---|---|---|
| MIST 4M-aug + MolForge | 0.433 | 3.29% | 0.31 | 5.65% | 0.40 |
| MIST vDiffMS + MolForge (B=1) | 0.457 | 10.73% | 0.37 | 14.48% | 0.41 |
| MIST vDiffMS + MolForge (B=24) | 0.812 | 31.75% | 0.68 | 40.55% | 0.74 |
| MIST 4M-aug + FRIGID | 0.433 | 9.05% | 0.39 | 12.23% | 0.43 |

The vDiffMS checkpoint at batch size 1 (0.457 Tanimoto, 10.73% with MolForge) still beats 4M-aug + MolForge (0.433,
3.29%). Wild v2 now greys every vDiffMS row; whether the B=1 checkpoint is also contaminated is not resolved.

**Table 7 (formula unknown: top-5 MIST-CF hypotheses, total budget fixed; NPLIB1 only in v3).**

| Setting | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| FRIGID-base, fixed FP, known formula | 13.31% | 7.58 | 0.50 | 20.15% | 6.16 | 0.56 |
| FRIGID-base, fixed FP, predicted formula | 11.60% | 9.85 | 0.46 | 16.12% | 7.46 | 0.53 |
| FRIGID, fixed FP, known formula | 14.16% | 7.16 | 0.51 | 25.27% | 5.79 | 0.58 |
| FRIGID, fixed FP, predicted formula | 12.33% | 9.39 | 0.48 | 20.76% | 7.47 | 0.54 |
| FRIGID-base, rebuilt FP, known formula | 13.55% | 7.51 | 0.50 | 20.15% | 6.12 | 0.56 |
| FRIGID-base, rebuilt FP, predicted formula | 11.97% | 11.23 | 0.43 | 16.12% | 9.38 | 0.48 |
| FRIGID, rebuilt FP, known formula | 14.29% | 7.10 | 0.51 | 24.54% | 5.82 | 0.58 |
| FRIGID, rebuilt FP, predicted formula | 11.48% | 10.90 | 0.44 | 21.00% | 9.28 | 0.50 |

("Rebuilt FP": the fingerprint is re-predicted with the known or predicted formula under matched raw
preprocessing.) The v2 MassSpecGym formula-unknown rows (14.28% / 17.43%) were dropped, not replaced.

**Discrepancy with MARLIN.** MARLIN (arXiv 2607.04774, Table II) reports FRIGID at 13.95% top-1 and 23.29% top-10 on
NPLIB1 with the top-1 MIST-CF formula. That was run with the v2 (test-informed) encoder setting, so it is not
comparable to either version's own numbers; see [marlin](marlin.md).

**Table 8 (by MIST fingerprint quality, FRIGID; bins are Tanimoto between predicted and true fingerprint).**

| Bin | [0, 0.25) | [0.25, 0.5) | [0.5, 0.75) | [0.75, 1.0] |
|---|---|---|---|---|
| NPLIB1 top-1 | 0.00% | 0.00% | 10.71% | 52.44% |
| NPLIB1 top-10 | 0.00% | 3.32% | 28.57% | 71.95% |
| NPLIB1 Tanimoto@1 | 0.16 | 0.32 | 0.60 | 0.90 |
| MassSpecGym top-1 | 0.00% | 0.06% | 8.50% | 63.05% |
| MassSpecGym top-10 | 0.00% | 0.35% | 17.99% | 69.97% |
| MassSpecGym Tanimoto@1 | 0.15 | 0.30 | 0.55 | 0.87 |

Bin counts are not given. Below a predicted-fingerprint Tanimoto of 0.5 the decoder essentially never recovers the
truth (0-0.06% top-1). Above 0.75 it recovers it 52-63% of the time. The decoder is a fingerprint inverter; its
success is set by the encoder.

**Table 9 (direct spectrum conditioning, NPLIB1).** E2E FT-Base 5.13% / 9.40%; E2E FT (refined) 7.69% / 14.04%;
fingerprint-conditioned FRIGID-base 13.31% / 20.15%; FRIGID 14.16% / 25.27% (top-1 / top-10).

**Table 10 (overlap of the Multimodal Spectroscopic Dataset with the test sets, 2D InChIKey).** NPLIB1: 122
structures (14.90% of the test set). MassSpecGym: 1820 (10.37%). Reason given for excluding the test-time-tuning
paper (Mismetti et al.).

**Table 13 (pretraining scale, NPLIB1, FRIGID with refinement; the 1.0B row equals Table 1).**

| Structures | Params | GPU hours | Top-1 Acc | Top-1 Tan | Top-10 Acc | Top-10 Tan |
|---|---|---|---|---|---|---|
| 3.2M | 82.5M | 3.92 | 5.25% | 0.36 | 9.28% | 0.43 |
| 8M | 82.5M | 9.89 | 8.91% | 0.42 | 14.04% | 0.48 |
| 25.1M | 182.2M | 54.12 | 10.38% | 0.46 | 16.85% | 0.52 |
| 49.9M | 182.2M | 107.83 | 12.09% | 0.48 | 19.66% | 0.54 |
| 112.8M | 182.2M | 243.65 | 13.43% | 0.50 | 21.86% | 0.56 |
| 1.0B | 247.0M | 2777.77 | 14.16% | 0.51 | 25.27% | 0.58 |

Top-1 still rises with decoder corpus size, but more slowly than in v2 (+0.73 pt from 112.8M to 1.0B). Because
the corpus is filtered by exact InChIKey only, part of the corpus-size gain may be more near analogs of test
molecules (Wild v2 Fig. 2a, Table 7 make this point for MolForge).

## Limitations and caveats

- **The v2 result was leakage through augmentation-pool selection, and it propagated.** The v2 MSG encoder's
  augmentation pool was chosen to resemble the test molecules. Any method that used the released v2 MIST
  checkpoint (MS-GPT; possibly others) carries the same inflation.
- **Oracle formula.** Main results assume the ground-truth formula. With top-5 MIST-CF formulas, NPLIB1 top-1 falls
  from 14.16% to 12.33% (Table 7). No MSG formula-unknown result in v3.
- **Ranking reuses the MIST fingerprint as the scorer.** Candidates are ranked by Tanimoto to the predicted
  fingerprint, so accuracy is set by encoder quality (Table 8). ICEBERG drives refinement but never ranks.
- **Refinement evidence is now thin.** +0.84-0.85 pt top-1 over FRIGID-base on both benchmarks, less than the
  hyperparameter spread in Table 5, and the equal-compute random-remask control was removed. The top-10 gain
  (+5.1 pt NPLIB1, +2.4 pt MSG) is the more robust effect.
- **Baselines are not encoder-matched**, except MolForge. DiffMS, MADGEN, MSNovelist and Neuraldecipher keep their
  published numbers.
- **Pretraining data.** Test structures removed only by 2D InChIKey; close analogs remain in the 1B corpus. The
  corpus contains UniChem, which includes HMDB.
- **Robustness.** Collision energy for the verifier is chosen per candidate by best match over 10-90 eV, which gives
  the verifier extra freedom. [M+H]+ only.
- **Failure modes shown (Fig. 6-7).** Refinement can turn a correct top-1 into a spectrum-mimicking decoy; some
  truths stay unrecovered after all rounds.

## Relevance to CASMI

- **Data rules.** The decoder checkpoints were pretrained on SAFE-GPT (ZINC20 + UniChem; UniChem includes HMDB,
  allowed since the Oct 17 clarification); no NIST source was found ([frigid-code-2026-11](frigid-code-2026-11.md) §0).
  The v2 Zenodo weights were CC-BY-NC-4.0; the v3 record is Apache-2.0. Retraining the decoder on a clean
  corpus (ZINC20 alone, or PubChem/COCONUT/LOTUS) is possible with the Apache-2.0 code. 25-50M structures cost
  54-108 GPU-h and gave 10.4-12.1% NPLIB1 top-1 (Table 13).
- **What it predicts for us.**
  - Honest numbers: about 14% top-1 / 25% top-10 on in-distribution natural products (NPLIB1), and 9% / 12% on the
    MCES-held-out MassSpecGym split, with the formula known. Our novel truths (absent from every DB, about .30 of
    hidden weight) are closer to the held-out regime than to NPLIB1.
  - Table 8 is the decision-relevant number: the decoder recovers the truth only when the predicted fingerprint is
    already within Tanimoto 0.5-0.75 (9-11% top-1) or above 0.75 (52-63%). Generation quality is downstream of
    inverse-model quality.
  - The v2 to v3 drop (+9 to +11 pt from near-analog augmentation) is a measured value of training the encoder on
    simulated spectra of molecules close to the queries. For us that is a legitimate design, not leakage, if the
    pool is chosen from our structure DB and the edit neighbourhoods of our retrieved candidates without using
    truths. It is the strongest lever in this paper.
- **Seeded, verifier-targeted remasking.** Algorithm 1 refines existing SAFE strings by masking only tokens that a
  forward model says are unsupported by the spectrum, and re-denoising under formula and fingerprint conditioning.
  It maps onto analog generation around our retrieved candidates. v3 weakens the case: the targeted refinement is
  worth +0.85 pt top-1 over a strong sampler and the compute-matched control is gone. It helped a weaker sampler
  much more (DiffMS +5.0 pt). It needs formula-preserving edits; FRIGID only filters by formula after generation.
- **Compute.** FRIGID-base 6.58 s per spectrum on an RTX 6000 Ada; full 10-round refinement 41.3 s per spectrum. A T4
  in fp16 would be several times slower (our estimate, not measured).
- **Reusable pieces.** NGBoost formula-to-length predictor; set-of-active-bits fingerprint encoder with an
  on-bit-count-calibrated threshold; formula-first then fingerprint-Tanimoto ranking as a baseline for generated
  candidates.
