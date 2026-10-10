# MARLIN: De Novo Molecular Structure Elucidation from Tandem Mass Spectra without a Ground-Truth Formula

| | |
|---|---|
| Authors, venue, year | Xujun Che, Xiuxia Du, Depeng Xu (UNC Charlotte); arXiv preprint 6 Jul 2026 (v1, latest as of 2026-10-09); "submitted to the IEEE" |
| Links | arXiv 2607.04774 (https://arxiv.org/abs/2607.04774); code: "will be made available upon publication" (none at time of writing) |
| Full text | [full/marlin.md](full/marlin.md) |
| Task | de novo generation, formula-free |
| Input → output | MS/MS spectrum + measured precursor mass (no formula) → predicted 4096-bit Morgan fingerprint → candidate SMILES (SAFE) accepted by ppm mass agreement and ranked by Tanimoto to the predicted fingerprint |

## Claim in one paragraph

MARLIN replaces the molecular formula with the measured neutral precursor mass. An encoder (DreaMS, formula-free; or MIST with a MIST-CF top-1 predicted formula used only for peak featurization) predicts a 4096-bit Morgan fingerprint. A block-diffusion language model over SAFE strings, warm-started from FRIGID and conditioned on fingerprint + mass, generates candidates under a "mass-shell" logit mask: tokens that would push the committed heavy-atom mass above M + delta are pruned (provably never pruning the true molecule), EOS is gated by a valence-based hydrogen bound, and a candidate is accepted once it is valid and within 10 ppm of M. Diversity comes from per-candidate random dropout of fingerprint bits. On NPLIB1 it reports 16.94% (DreaMS) / 19.18% (MIST) top-1 and 23.54% / 26.65% top-10 with no ground-truth formula (Table II), and its top-1 candidate has the right formula for 76.7% of spectra (DreaMS) vs 82.3% for MIST-CF top-1.

## Method

- Encoder: DreaMS (raw peaks only) or MIST (needs subformula peak annotation; uses MIST-CF top-1 formula). Output: 4096-bit probabilities, binarized at threshold eta (value not given). The paper does not say how either encoder was fine-tuned for fingerprint prediction or on which data.
- Conditioning: tokens [z_M; z_iso; z_f]. z_M = MLP of Fourier features of M. z_iso encodes M+1/M+2 isotope ratios: enabled in training, disabled by default at inference. z_f has one token per fingerprint on-bit. Injected by cross-attention at every layer (Sec. III-B).
- Decoder: masked discrete diffusion over SAFE tokens, block-causal (block width 8), committed blocks frozen and KV-cached. Hidden 896, 12 layers, 14 heads, SAFE vocabulary 1,880 (Table I). Loss: continuous-time absorbing NELBO per block (Eq. 1). Warm-start from FRIGID. AdamW lr 5e-5, batch 256, EMA 0.9999.
- Mass-shell decoding (Algorithm 1; Sec. III-D): token mass table counts heavy atoms only. Prune a token v if h + mu_v > M + delta, with delta = tau * 1e-6 * M. Forbid EOS while h + H_max * m_H < M - delta, where H_max is the valence-implied H capacity with slack 4.0. Boost EOS if h + mu_min > M + delta. Grammar masks keep SAFE valid. After each block, parse with RDKit and finalize as soon as the molecule is valid and |mass - M| / M <= 10 ppm.
- Symmetric fingerprint-noise training: with p_c = 0.5, drop a fraction rho ~ U[0.1, 0.3] of on-bits and add an equal number of random off-bits.
- Conditioning diversity: candidate c is decoded from f with independent dropout 0.3 on the on-bits. n = 384 candidates per spectrum. Accepted candidates are ranked by Tanimoto to the unperturbed predicted fingerprint f.

## Data

- Evaluation only on NPLIB1 (803 test spectra, summing the mass bins of Table IV: 259 + 395 + 149). No MassSpecGym results.
- Decoder: warm-started from FRIGID, which per the FRIGID paper was pretrained on the SAFE-GPT corpus (up to 1B structures) with NPLIB1/MassSpecGym test and validation structures removed. MARLIN does not describe its own decoder training data beyond that.
- DreaMS encoder (pretrained on GeMS/MassIVE in the DreaMS paper). MIST-CF for the MIST variant.
- No NIST, NPAtlas, NPASS or HMDB use is stated. The data provenance of the fine-tuning stages is under-specified, so verify before reusing any checkpoint (none are released yet).

## Results

Table II (NPLIB1). Formula-given rows are copied from other papers (dagger = "reproduced from DiffMS"). The formula-unknown rows (FRIGID, MARLIN) come from the authors' own single inference pipeline with MIST-CF top-1 formula where a formula is needed (Sec. IV-B). MARLIN uses 384 candidates per spectrum, accepted at 10 ppm and ranked by Tanimoto to the predicted fingerprint. Tanimoto and MCES are "averaged over spectra that produced a candidate"; accuracy is presumably over all spectra.

| Model | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| Formula given | | | | | | |
| Spec2Mol (from DiffMS) | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher (from DiffMS) | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist (from DiffMS) | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSAnchor | 8.51% | 11.12 | 0.38 | 16.90% | 8.95 | 0.49 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| Formula unknown | | | | | | |
| FRIGID | 13.95% | 12.56 | 0.46 | 23.29% | 9.94 | 0.52 |
| MARLIN (DreaMS) | 16.94% | 6.79 | 0.55 | 23.54% | 5.83 | 0.60 |
| MARLIN (MIST) | 19.18% | 8.59 | 0.51 | 26.65% | 7.40 | 0.57 |

Ablations (Table III, NPLIB1, DreaMS encoder unless noted):

| Configuration | Top-1 Acc. | Top-1 Tani. | Top-10 Acc. | Top-10 Tani. |
|---|---|---|---|---|
| full | 16.94% | 0.55 | 23.54% | 0.60 |
| w/o conditioning diversity | 12.83% | 0.57 | 14.94% | 0.59 |
| w/o mass conditioning | 14.69% | 0.62 | 19.18% | 0.66 |
| w/o mass-shell constraint | 16.44% | 0.56 | 23.04% | 0.60 |
| without noise augmentation (matched step) | 13.20% | 0.54 | 16.19% | 0.58 |
| with noise augmentation (matched step) | 15.19% | 0.57 | 20.42% | 0.61 |
| FRIGID | 13.95% | 0.46 | 23.29% | 0.52 |
| FRIGID + conditioning diversity | 14.07% | 0.40 | 23.04% | 0.48 |

Top-1 by neutral mass (Table IV; bins hold 259 / 395 / 149 spectra): FRIGID 18.5% / 13.7% / 6.7%; MARLIN (DreaMS) 17.4% / 18.7% / 11.4%; MARLIN (MIST) 27.8% / 17.2% / 9.4% for <300 / 300-500 / >=500 Da.

Formula recovery (Sec. IV-D): the top-1 candidate has the true formula for 76.7% of all spectra (DreaMS), and for 96.9% of the spectra where MARLIN returns a candidate. MIST variant: 72.2%. FRIGID (formula-unknown setting): 32.6%. MIST-CF top-1 formula accuracy on the same test set: 82.3%. Derived, not stated in the paper: 76.7 / 96.9 implies a candidate is returned for roughly 79% of spectra, so about a fifth of queries get no candidate at all.

Error analysis (Sec. IV-D): among non-exact top-1 predictions, median MCES is 6 and roughly 70% are within MCES 10.

Decoding time (Sec. IV-D): with the MIST encoder and 384 decodes per spectrum, 34.1 s per spectrum for MARLIN vs 55.8 s for FRIGID's decoder on one NVIDIA L40S. This excludes MIST-CF and subformula annotation.

## Limitations and caveats

- No same-model formula-given vs formula-free comparison. The paper does not quantify how much the true formula would help MARLIN itself. Its "beats formula-given baselines" claim compares against older baselines copied from other papers. It does not include stronger formula-given numbers such as FRIGID's own 25.03% top-1 with the known formula (FRIGID Table 8; from the FRIGID entry, not this paper) or the CoRe-Gen and DualLGD NPLIB1 numbers.
- FRIGID baseline discrepancy. MARLIN reports FRIGID at 13.95% top-1 (formula unknown). FRIGID's own Table 8 reports 21.79% for FRIGID and 18.68% for FRIGID-base with the top-5 MIST-CF formulas, at the same total budget. MARLIN's explanation of its setting is that it supplies "a MIST-CF predicted top-1 formula exactly as we do for FRIGID" (Sec. IV-B), i.e. top-1 rather than top-5. It does not say whether the base model or the ICEBERG-refined FRIGID was run, nor which budget was used. FRIGID's formula recovery of 32.6% under MARLIN's pipeline also looks low for a model that receives a formula with about 82% top-1 accuracy, which suggests the FRIGID setup may be handicapped. Treat the FRIGID comparison as unverified.
- MCES and Tanimoto are averaged only over spectra that produced a candidate (about 79% by the derivation above), so they are flattering. The no-candidate rate is not reported directly.
- Single benchmark (NPLIB1, 803 spectra), no MassSpecGym, no seeds or confidence intervals. Code and models are not released.
- Ranking uses Tanimoto to the predicted fingerprint only, with no spectrum-based reranking.
- Encoder fine-tuning data and threshold eta are unspecified.

## Relevance to CASMI

- Formula-free generation is not our regime: our formula inference is 98-100% top-1, so MARLIN's main selling point does not apply. For quantifying "how much does the known formula help", this paper gives no within-model ablation. The best numbers available come from other entries: FRIGID 25.03% (known formula) vs 21.79% (MIST-CF top-5) top-1 on NPLIB1 (FRIGID Table 8); CoRe-Gen 21.49% (ground-truth formula) vs 13.94% (MSBuddy top-5) top-1 on NPLIB1 (CoRe-Gen Tables 2 and 10). Formula knowledge mostly sharpens top-1 ranking, and our formula accuracy keeps us in the "known" regime.
- Adoptable tricks for a formula-known generator of our own: (1) logit masking by a running mass/atom budget during decoding. With a known formula, the analogous mask is an exact per-element atom budget, which is stricter than MARLIN's mass shell. (2) Symmetric fingerprint corruption (drop and add an equal number of bits) during decoder training. (3) Per-candidate fingerprint-bit dropout to diversify block-wise decoding (+4.1 pp top-1, +8.6 pp top-10 in the ablation).
- The mass-shell result is useful in itself: mass + fingerprint recovered the true formula 96.9% of the time when a candidate was produced. This is weak independent support that formula consistency can be enforced cheaply.
- Compute: 34 s per spectrum for 384 decodes on an L40S suggests well over a minute per query on a T4. That is likely too slow for full use, and there are no checkpoints. Low priority for us.
