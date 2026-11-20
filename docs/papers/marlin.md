# MARLIN: De Novo Molecular Structure Elucidation from Tandem Mass Spectra without a Ground-Truth Formula

| | |
|---|---|
| Authors, venue, year | Xujun Che, Xiuxia Du, Depeng Xu (UNC Charlotte). arXiv v1 6 Jul 2026 ("submitted to the IEEE"); **v2 25 Oct 2026 (this entry)**, extended version of the IEEE BIBM 2026 paper (venue per the arXiv record; the text carries an IEEE copyright notice) |
| Links | arXiv 2607.04774 (https://arxiv.org/abs/2607.04774); code and trained models https://github.com/du-lab-data-science/MARLIN (new in v2; licence not checked) |
| Full text | [full/marlin.md](full/marlin.md) (v2) |
| Task | de novo generation, formula-free |
| Input → output | MS/MS spectrum + measured precursor mass (no formula) → predicted 4096-bit Morgan fingerprint → candidate SMILES (SAFE) accepted by ppm mass agreement and ranked by Tanimoto to the predicted fingerprint |

## Version changes (2026-11-19): v1 → v2

MARLIN's own numbers are unchanged. What changed is the FRIGID baseline, which is now run in a stated, fairer
protocol, the formula-predictor reference, and the disclosure of training data. The MIST variant moved to an
appendix. v2 does not mention FRIGID v3's encoder retraction (same release day).

| Quantity | v1 | v2 | Where (v2) |
|---|---|---|---|
| MARLIN (DreaMS) top-1 / top-10; MCES; Tanimoto | 16.94 / 23.54; 6.79 / 5.83; 0.55 / 0.60 | unchanged | Table II |
| MARLIN (MIST) top-1 / top-10; MCES; Tanimoto | 19.18 / 26.65; 8.59 / 7.40; 0.51 / 0.57 (main Table II) | unchanged, moved to App. A Table V | Table V |
| FRIGID, formula unknown, top-1 / top-10 | 13.95 / 23.29 | **14.94 / 24.03** | Table II |
| FRIGID MCES; Tanimoto | 12.56 / 9.94; 0.46 / 0.52 | 10.73 / 8.49; 0.50 / 0.56 (now on MARLIN (DreaMS)-answered spectra; 8.86 / 6.77, 0.53 / 0.59 on MARLIN (MIST)-answered) | Tables II, V |
| FRIGID protocol | "MIST-CF top-1 formula as for MARLIN"; variant and budget unstated | **FRIGID-base (no ICEBERG refinement), 384 decodes, all on the top-1 MIST-CF formula** | Sec. IV-A |
| MIST-CF top-1 formula accuracy | 82.3% | **79.0%** (MIST-CF retrained on their split); 83.3% on MARLIN-answered spectra | Sec. IV-A, IV-D |
| FRIGID top-1 has true formula | 32.6% | 33.6% | Sec. IV-D |
| Top-1 by mass, FRIGID (<300 / 300-500 / >=500 Da) | 18.5 / 13.7 / 6.7 | 20.5 / 14.2 / 7.4 | Table IV |
| Top-1 by mass, MARLIN DreaMS; MIST | 17.4 / 18.7 / 11.4; 27.8 / 17.2 / 9.4 | unchanged | Table IV, App. A |
| Ablation "FRIGID + conditioning diversity" | 14.07 / 0.40 / 23.04 / 0.48 | 14.94 / 0.44 / 24.53 / 0.53 | Table III |
| Ablation "w/o mass conditioning" | 14.69 / 0.62 / 19.18 / 0.66 | same numbers, relabelled "w/o mass cond. & prune" | Table III |
| Binarisation threshold eta | not given | 0.30 (DreaMS, tuned on validation) | Table I |
| DreaMS fine-tuning data | not stated | NPLIB1 training spectra + simulated spectra of molecules disjoint from val/test; cosine loss to Morgan | Sec. III-A, IV-A |
| Decoder corpus | not stated (via FRIGID) | SAFE-GPT corpus minus NPLIB1 val/test InChIKey-14; warm start from released FRIGID decoder | Sec. IV-A |
| New analyses | | non-exact top-1 carry the true formula 96.0%; predicted FP Tanimoto to truth 0.55; median distinct structures in top-10 2 → 6 with diversity; formula recovery 54.0% without mass components; MIST-CF and MARLIN disagree on 108 answered spectra, MARLIN right on 97; MIST-encoder mass ablation 18.93 / 24.66, w/o prune 20.05 / 28.14 | Sec. IV-C, IV-D, App. A |
| Accuracy denominator | "presumably all spectra" | stated: all 803 test spectra, no-candidate = failure; MCES/Tanimoto over answered spectra only | Sec. IV-A |

Consequence: the v1 note's "MARLIN beats FRIGID by 3 points top-1" is now 2.00 points (DreaMS) and 4.24
(MIST); at top-10 FRIGID now leads the DreaMS variant (24.03 vs 23.54).

## Claim in one paragraph

MARLIN replaces the molecular formula with the measured neutral precursor mass. An encoder (DreaMS, formula-free; or
the released FRIGID MIST checkpoint, featurised with a MIST-CF top-1 formula) predicts a 4096-bit Morgan
fingerprint. A block-diffusion language model over SAFE strings, warm-started from FRIGID and conditioned on
fingerprint + mass, generates candidates under a "mass-shell" logit mask: tokens that would push the committed
heavy-atom mass above M + delta are pruned (provably never pruning the true molecule), EOS is gated by a
valence-based hydrogen bound, and a candidate is accepted once it is valid and within 10 ppm of M. Diversity comes
from per-candidate random dropout of fingerprint bits. On NPLIB1 it reports 16.94% / 23.54% top-1 / top-10 with
DreaMS and 19.18% / 26.65% with MIST, against FRIGID-base at 14.94% / 24.03% given the MIST-CF top-1 formula.

## Method

- Encoder (Sec. III-A, IV-A): DreaMS (raw peaks only), pretrained self-supervised on GNPS spectra ("may include NPLIB1
  test spectra but carry no structures"), then fine-tuned with a growing fingerprint head, cosine loss to Morgan,
  LR 1e-3 head / 3e-5 backbone, early stopping on validation. Fine-tuning data: NPLIB1 training spectra plus simulated
  spectra of molecules "disjoint from the validation and test sets" (simulator and molecule selection not given).
  Binarised at eta = 0.30. MIST variant: FRIGID's released checkpoint, not fine-tuned.
- Conditioning: tokens [z_M; z_iso; z_f]. z_M = MLP of Fourier features of M. z_iso encodes M+1/M+2 isotope ratios:
  enabled in training, disabled at inference (NPLIB1 has no MS1). z_f has one token per fingerprint on-bit.
  Cross-attention at every layer (Sec. III-B).
- Decoder: masked discrete diffusion over SAFE tokens, block-causal (block width 8, 8 denoising steps per block),
  committed blocks frozen and KV-cached. Hidden 896, 12 layers, 14 heads, vocabulary 1,880, max length 256 (Table
  I). Two-stream single-pass training of the per-block NELBO. Trained on SAFE-GPT-corpus structures with RDKit-
  computed conditioning (no spectra), NPLIB1 val/test InChIKey-14 removed; warm start from the released FRIGID
  decoder. AdamW 5e-5, batch 256, EMA 0.9999.
- Mass-shell decoding (Algorithm 1; Sec. III-D): heavy-atom token mass table. Prune v if h + mu_v > M + delta,
  delta = tau * 1e-6 * M, tau = 10 ppm. Forbid EOS while h + H_max * m_H < M - delta (valence-implied H capacity,
  slack 4); boost EOS if h + mu_min > M + delta. Grammar masks. After each block, parse with RDKit and finalise when
  valid and within 10 ppm.
- Symmetric fingerprint-noise training: with p_c = 0.5, drop a fraction rho ~ U[0.1, 0.3] of on-bits and add an equal
  number of random off-bits.
- Conditioning diversity: candidate c decoded from f with independent dropout 0.3 on on-bits; 384 decodes per
  spectrum; accepted candidates deduplicated by InChIKey-14 and ranked by Tanimoto to the unperturbed f.

## Data

- Evaluation only on NPLIB1, 803 test spectra (259 / 395 / 149 by mass bin). No MassSpecGym.
- Decoder corpus: SAFE-GPT collection (ZINC + UniChem). **Forbidden-data flag: UniChem includes HMDB**, so the
  released decoder (and FRIGID's, which it starts from) carries HMDB-derived structures. Only NPLIB1 val/test exact
  structures removed.
- Encoder: DreaMS pretraining on GNPS/MassIVE (unlabelled; may contain test spectra). Fine-tuning augmentation set
  undisclosed beyond exact val/test disjointness.
- **MIST checkpoint provenance (open).** "Its released checkpoint" of FRIGID's MIST. FRIGID's Zenodo release is dated
  2026-04-21, i.e. the v2-era encoders that FRIGID v3 retracted because their augmentation molecules were selected
  for similarity to the test molecules (see [frigid](frigid.md)). If that is the checkpoint used, both MARLIN (MIST)
  19.18% and the FRIGID baseline 14.94% sit on a leakage-like encoder; MARLIN does not say which release.
- No NIST or NPAtlas use stated.

## Results

Table II (NPLIB1). Formula-given rows are copied from other papers (dagger = via DiffMS). Formula-unknown rows come
from the authors' single pipeline. Accuracy over all 803 spectra; MCES and Tanimoto over spectra with a candidate
(FRIGID's on the spectra MARLIN answers).

| Model | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| Formula given | | | | | | |
| Spec2Mol† | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher† | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist† | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSAnchor | 8.51% | 11.12 | 0.38 | 16.90% | 8.95 | 0.49 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| Formula unknown | | | | | | |
| FRIGID (base, MIST-CF top-1 formula, 384 decodes) | 14.94% | 10.73 | 0.50 | 24.03% | 8.49 | 0.56 |
| MARLIN (DreaMS) | 16.94% | 6.79 | 0.55 | 23.54% | 5.83 | 0.60 |
| MARLIN (MIST; App. A Table V) | 19.18% | 8.59 | 0.51 | 26.65% | 7.40 | 0.57 |

On MARLIN (MIST)-answered spectra FRIGID's structural metrics are 8.86 / 6.77 MCES and 0.53 / 0.59 Tanimoto, better
than MARLIN (MIST) except top-1 MCES.

Ablations (Table III, NPLIB1, DreaMS encoder):

| Configuration | Top-1 Acc. | Top-1 Tani. | Top-10 Acc. | Top-10 Tani. |
|---|---|---|---|---|
| full | 16.94% | 0.55 | 23.54% | 0.60 |
| w/o conditioning diversity | 12.83% | 0.57 | 14.94% | 0.59 |
| w/o mass conditioning & prune | 14.69% | 0.62 | 19.18% | 0.66 |
| w/o heavy-atom prune | 16.44% | 0.56 | 23.04% | 0.60 |
| without noise augmentation (matched step) | 13.20% | 0.54 | 16.19% | 0.58 |
| with noise augmentation (matched step) | 15.19% | 0.57 | 20.42% | 0.61 |
| FRIGID | 14.94% | 0.50 | 24.03% | 0.56 |
| FRIGID + conditioning diversity | 14.94% | 0.44 | 24.53% | 0.53 |

MIST encoder: w/o mass conditioning & prune 18.93 / 24.66 (top-1 Tanimoto 0.61); w/o prune 20.05 / 28.14, i.e.
removing the prune *raises* accuracy with MIST.

Top-1 by neutral mass (Table IV): FRIGID 20.5 / 14.2 / 7.4%; MARLIN (DreaMS) 17.4 / 18.7 / 11.4%; MARLIN (MIST)
27.8 / 17.2 / 9.4% for <300 / 300-500 / >=500 Da.

Formula recovery (Sec. IV-D): MARLIN's top-1 has the true formula for 76.7% of all spectra and 96.9% of answered
ones (MIST variant 72.2% of all); MIST-CF 79.0% / 83.3%; FRIGID 33.6%; 54.0% without mass components. Derived:
76.7 / 96.9 implies about 79% of spectra get a candidate, so about a fifth get none.

Error analysis: non-exact top-1 have median MCES 6, about 70% within MCES 10, 96.0% carry the true formula; the
predicted fingerprints average Tanimoto 0.55 to the truth. Fig. 3 near-misses: lactone position, ring
regiochemistry, dipeptide sequence permutation, each nearly fingerprint-equivalent to the reference (Tanimoto near
1, MCES 2-6).

Decoding time: 34.1 s per spectrum (MARLIN decoder) vs 55.8 s (FRIGID decoder), 384 decodes, one L40S, MIST
fingerprints, decoder only.

## Limitations and caveats

- Still no same-model formula-given vs formula-free comparison. The "beats formula-given baselines" claim is against
  old, copied baselines; FRIGID with the true formula (v3: 14.16% top-1 on the honest 2M-aug encoder; v2: 25.03% on
  the legacy one) is not in the table.
- The FRIGID comparison is now a defined protocol (base model, top-1 formula, matched 384 decodes), which is fairer
  than v1, but it still withholds FRIGID's refinement and its native top-5-formula protocol.
- Possible leakage through the MIST checkpoint (see Data) and through the undisclosed DreaMS augmentation set; DreaMS
  pretraining may contain the test spectra unlabelled.
- About 21% of spectra get no candidate; MCES and Tanimoto are over answered spectra and so flattering. Single
  benchmark (NPLIB1, NP-like and train/test structurally similar), no confidence intervals.
- Ranking uses only Tanimoto to the predicted fingerprint; no spectrum-based verifier.

## Relevance to CASMI

- **Hardest honest split:** none. NPLIB1 is the in-distribution benchmark; the most formula-honest number is MARLIN
  (DreaMS) 16.94% top-1 / 23.54% top-10, with the encoder's augmentation set unverified. No MassSpecGym result.
- **Oracle use:** none of the formula at test time (the point of the paper); the 10 ppm acceptance uses the measured
  precursor mass, which we also have.
- **Our losses.** Our formula inference is 98-100% top-1, so formula-free generation is not our regime. On reach vs
  verification it looks like the other fingerprint-mediated generators: errors are almost all isomers of the truth
  (96% correct formula, median MCES 6), and the residual is the fingerprint bottleneck (predicted-FP Tanimoto 0.55).
  Fig. 3's near-misses (regio-, lactone-position and sequence isomers that the fingerprint does not resolve) are the
  same confusable-near-isomer class we lose on. Ranking by Tanimoto to the predicted fingerprint cannot separate
  them; a spectrum-side verifier would have to.
- **Absent-from-DB weight (≈ .30).** Nothing here measures generation for structures far from the training corpus;
  NPLIB1 test structures are close to training. No evidence that it lifts our writing mechanisms above ≤ .02.
- **Adoptable tricks** for a formula-known generator: (1) logit masking by a running mass/atom budget (with a known
  formula, an exact per-element budget, stricter than the mass shell; note the prune itself is a feasibility device
  and does not add accuracy, and with MIST removing it helped); (2) symmetric fingerprint corruption during decoder
  training (+1.99 top-1, +4.23 top-10 at a matched step); (3) per-candidate fingerprint-bit dropout to break
  block-decoding collapse (+4.11 top-1, +8.60 top-10; no gain for a full-sequence decoder).
- **Compute:** 34 s per spectrum for 384 decodes on an L40S; well over a minute on a T4. Released weights carry
  HMDB-derived pretraining via SAFE-GPT/FRIGID, so not usable as-is. Low priority.
