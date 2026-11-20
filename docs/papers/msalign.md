# MSAlign: Aligning Molecule and Mass Spectra Representations for Metabolite Identification

| | |
|---|---|
| Authors, venue, year | Paul Krzakala, Gabriel Melo, Camille Lançon, Charlotte Laclau, Rémi Flamary, Etienne Thévenot, Florence d'Alché-Buc (Télécom Paris, École Polytechnique, CEA/INRAE MetaboHUB). NeurIPS 2026 poster (OpenReview 69xCNxFiTJ, accepted 24 Sept 2026). arXiv 2605.19752 v1 2026-05-19, v2 2026-09-25, v3 2026-11-02 (v3 read here) |
| Links | arXiv https://arxiv.org/abs/2605.19752 ; code https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026 (created 2026-09-25); processed data Zenodo record 22830464; reviews https://openreview.net/forum?id=69xCNxFiTJ |
| Full text | [full/msalign.md](full/msalign.md) (arXiv v3 HTML, source-audited reading-list edition, references removed) |
| Task | inverse retrieval (spectrum and molecule embeddings in a shared space, plus late score fusion) |
| Input → output | one MS/MS spectrum (top 100 peaks) + precursor m/z + adduct + collision energy, and a candidate set (≤256 PubChem structures within 10 ppm of the true neutral mass) → candidates ranked by cosine of two MLP-projected frozen embeddings, optionally fused with other scorers |

## Claim in one paragraph

MSAlign keeps two pretrained encoders frozen: DreaMS for spectra (the `DreaMS_embedding` checkpoint, 1024-d) and MolDeBERTa for molecules (`SaeedLab/MolDeBERTa-base-123M-mtr`, first-token 768-d). It trains only two MLP heads into a 512-d shared space. The loss is InfoNCE whose denominator holds the candidate set of the query, not the other molecules in the batch. Both embeddings are precomputed, so training takes under 1 h on one V100. The variant "MSAlign-bar" adds a convex late fusion of 7 scorers fitted on validation R@1: four alignment models (binned or DreaMS spectra × Morgan or MolDeBERTa molecules) plus three Gaussian scores of the ppm gap between precursor-derived mass and candidate mass. On MassSpecGym with a formula-disjoint split (paper's default), R@1 is 47.5 for MSAlign and 58.2 for MSAlign-bar. On the official MCES split it is 19.0 and 30.8; this +11.8 is the headline fusion gain. On Spectraverse it is 31.8 and 41.3 (Table 3). The formula-free baselines it reimplements score 1.9-42.7 R@1. Two clean, transferable results stand out. First, candidate-set negatives beat in-batch negatives by a wide margin: 47.5 vs 19.5 R@1 (Table 5). Even 1 candidate negative per query beats 16k in-batch negatives (Fig. 3b). Second, foundation encoders beat binned spectra and Morgan fingerprints by 13 R@1 (Table 4). The headline comparison is weaker than it looks. The baselines are reimplementations that score far below their own papers. The candidate sets are the authors' own regeneration. And part of the fusion gain comes from mass scorers that read MassSpecGym's precursor m/z, which is close to theoretical for most records (see Caveats).

## Method

**Framework (Sec. 2, Table 1).** The score is rho(s, m) = sim(g(s), h(m)), with g = phi_ms ∘ E_ms and h = phi_mol ∘ E_mol. E is a fixed featurizer (binning, fingerprint, frozen foundation model) and phi a trainable head. The paper places FFN, DeepSets, MIST, Emb-Cos, JESTR, FLARE and MSAlign in this frame (Table 1). It notes that MIST and FLARE need the formula, and that MIST was the first to fine-tune with candidate InfoNCE (rebuttal).

**Encoders (Sec. 3, App. B.3, code).**
- Spectrum: DreaMS `PreTrainedModel.from_name("DreaMS_embedding")`, frozen, at a pinned DreaMS commit. Input goes through DreaMS's `SpectrumPreprocessor` with `n_highest_peaks = 100` plus the precursor m/z. DreaMS's own preprocessing applies (relative intensities; precursor token). Output is 1024-d. The `DreaMS_embedding` checkpoint is DreaMS after its contrastive spectral-similarity fine-tune on MoNA (see [dreams.md](dreams.md)), not the raw self-supervised model.
- Molecule: MolDeBERTa-base-123M-mtr (a DeBERTa SMILES model with a multi-task-regression objective). The weights are gated on Hugging Face and need acceptance of the model terms. The model is frozen, and the representation is the first token (768-d). Alternatives tested: ChemBERTa-13M, IBM MoLFormer, GROVER (3200-d), MHG-GED, and Morgan 4096-bit. The OpenReview (submitted) version used ChemBERTa. v3 switched to MolDeBERTa, which differs by ≤0.6 R@1 (Table 4).
- Binned spectra baseline representation: 0.1-Da bins up to 1005 m/z (10,050-d).
- Heads: z_s = MLP_ms,out([Linear_ms,in(E_ms(s)); phi_e(CE); phi_a(adduct)]) and z_m = MLP_mol(E_mol(m)), both 512-d.
  - The MLP block is Linear → LayerNorm → GELU → Dropout. Hidden size is 2048. The spectrum head has 1 (MCES) or 2 (formula split) hidden layers, the molecule head 3. Dropout is 0.3 (0.2 on Spectraverse).
  - Collision energy: a fixed 64-d Fourier encoding of CE/100 (32 sin/cos pairs, base 1e4), with a learned vector when CE is missing.
  - Adduct: a 64-d vector built from a 32-d learned class embedding and a 32-d learned polarity embedding, with an unknown class for missing adducts.
  - Instrument type is not an input.
- Similarity: cosine. Temperature epsilon is learned in log space, initialized at 0.07.

**Loss (Eq. 6).** With C_K(s_i) a random subset of the target's candidate set (target included):
L_cand = −(1/B) Σ_i log [ exp(rho(s_i, m_i)/eps) / Σ_{m' in C_K(s_i)} exp(rho(s_i, m')/eps) ]
- Code (`datamodule.py`): K = 128 per query, i.e. the target plus 127 negatives drawn uniformly without replacement from the ≤255 non-target candidates. Batch B = 128. The training negatives therefore come from the same candidate generator, and roughly half of the same candidate list, as test.
- Optimisation: AdamW, lr 1e-4, wd 1e-6, 2,000 warmup steps, cosine decay, 20k / 30k / 50k steps (MCES / formula / Spectraverse).
- The in-batch comparison (Eq. 4) uses the other molecules in the batch.
- App. A.1 makes the case against in-batch negatives with a mass-only scorer. Given the target's exact mass, it scores 1 for same-mass molecules and 0 otherwise. It drives in-batch InfoNCE below 1e-2 (Fig. 5) while scoring 0 R@1 on candidate sets, which always contain same-mass isomers.
- Prop. A.3: 1 − R@1 ≤ L_cand / log 2, so candidate InfoNCE is a surrogate for top-1 error. In-batch InfoNCE is not.

**Late fusion (Eq. 7, App. B.2, Alg. 1).**
- The fused score is rho_alpha = Σ_l alpha_l rho_l, with alpha on the simplex. The weights maximise validation R@1 via a concave surrogate: for each T in a grid, alpha_T = argmax of the mean over validation queries of log softmax_T(rho_alpha) at the target, over the full candidate set. T* is then chosen by validation R@1. Component scores are cached, so fitting costs no model evaluations.
- Mass scorers (Eq. 8):
  - e_ppm = 1e6 (M_hat(s) − M(m)) / M(m) and rho_sigma = exp(−e_ppm^2 / (2 sigma^2)), with sigma in {0.01, 0.1, 1} ppm.
  - M_hat comes from the metadata `precursor_mz` minus the adduct offset (code `MSAlign_fusion/data.py`); M(m) is RDKit ExactMolWt.
- "+Filter" variant: restricts the ≤256 mass candidates to those sharing the ground-truth formula (code `formula_filter.py`, labelled "oracle ... evaluation only").

**Inference.** One forward pass through each head on precomputed embeddings, then dot products. Training cost (Table 10, V100): MSAlign 0.82 h (MassSpecGym formula), MSAlign-bar 3.29 h (all four alignment models), against 7.34 h for JESTR, 16.53 h for MVP and 2.50 h for FLARE. Precomputing the DreaMS and MolDeBERTa embeddings takes about 5 h, once.

**Interpretability (Sec. 5.4).** LIME over peak dropout (Bernoulli q = 0.1, 1,024 samples) on the margin rho(s, m) − max over other candidates. About half the test spectra need ≤10 peaks to explain 95% of the margin, and all need ≤60 (Fig. 4 right). The 100-peak input cap is above that.

## Data

- **MassSpecGym** (v1 data as released; the paper does not say v1 or v1.5): 231,104 pairs, 28,936 molecules, 15% non-[M+H]+ (Table 7).
- **Spectraverse**: 488,797 pairs, 44,307 molecules, 52% non-[M+H]+. Spectraverse aggregates GNPS, MoNA, MS-DIAL, HMDB and MSnLib (per [spurious-evals.md](spurious-evals.md)), so **it contains HMDB** (now allowed for us; information only).
- The v3 paper uses no NIST. The submitted version also reported NPLIB1 (reviewer qYgr), which contains NIST20-derived spectra. v3 drops it.
- Frozen-encoder pretraining:
  - DreaMS: GeMS (24M unlabelled MassIVE spectra), then a labelled contrastive fine-tune on MoNA for the `DreaMS_embedding` checkpoint.
  - MolDeBERTa: about 123M molecules (per the model name and the rebuttal's "110M unlabeled molecules" for ChemBERTa; corpus not specified in the paper).
- Splits (Sec. 4, Sec. 5.1, code `split.py`):
  - **Formula split** (default): molecules grouped by molecular formula, 90/5/5 train/test/val by unique formula, 3 random seeds.
  - **Official MassSpecGym MCES split**: averaged over 2 variants, the official one and one with validation and test swapped. The "MCES" numbers are therefore not the official test fold alone.
  - InChIKey split results appear only in the rebuttal.
- Candidates (code `prepare_candidates.py`):
  - The authors rebuild ≤256 candidates per target from MassSpecGym's 1M, 4M and 118M PubChem pools in priority order.
  - Candidates lie within 10 ppm of the target's exact mass (pool masses rounded to 4 dp).
  - Once a pool would overfill the set, candidates are sampled uniformly at random from it.
  - The target is candidate 0, and all SMILES are RDKit-canonicalized and sanitized (App. B.1).
  - These are not the official MassSpecGym candidate files.
- Metric: R@k, the fraction of queries whose target ranks ≤k. Ties count as failures (strict `>=` in `losses.py`).
- **Shift metric (Sec. 4, Table 2).** Sliced Wasserstein distance between train and test (100 projections, POT) on concatenated L2-normalized spectrum and molecule embeddings, normalized by the random-split value. MassSpecGym, DreaMS–MolDeBERTa encoding: InChIKey 4.44, Formula 4.98, Murcko 8.51, MCES 15.89, Murcko-histogram 18.42. Binned–Morgan encoding: 4.71 / 5.19 / 9.24 / 9.10 / 15.22. The authors read MCES and Murcko as very shifted and Formula/InChIKey as the balanced choice. The rebuttal's encoder-agnostic recomputation keeps the ranking.

## Results

**Table 3** (R@k, mean ± sd over 3 formula splits or 2 MCES variants; ≤256 candidates within 10 ppm). The left columns use no formula. MIST, MVP and FLARE read the true formula (peak subformula annotation). "+Filter" removes candidates whose formula differs from the truth's.

| Dataset | k | DeepSet | JESTR | Emb-Cos | MSAlign | MSAlign-bar | MIST | MVP | FLARE | MSAlign-bar +Filter |
|---|---|---|---|---|---|---|---|---|---|---|
| Spectraverse (formula split) | 1 | 2.0 | 5.4 | 26.6 | 31.8 | 41.3 | 22.7 | 9.6 | 14.2 | 44.4 |
| | 5 | 8.4 | 17.5 | 49.5 | 58.2 | 68.3 | 41.5 | 25.9 | 34.7 | 71.4 |
| | 20 | 22.9 | 39.4 | 71.0 | 78.3 | 85.4 | 64.1 | 48.3 | 60.3 | 87.5 |
| MassSpecGym (formula split) | 1 | 4.7 | 13.9 | 42.7 | 47.5 | 58.2 | 41.4 | 23.3 | 32.8 | 60.4 |
| | 5 | 13.0 | 32.5 | 65.2 | 71.3 | 80.7 | 60.8 | 47.3 | 61.8 | 82.1 |
| | 20 | 27.5 | 57.0 | 80.4 | 87.0 | 92.8 | 76.2 | 71.8 | 82.3 | 93.6 |
| MassSpecGym (MCES split) | 1 | 1.9 | 7.9 | 12.6 | 19.0 | 30.8 | 16.4 | 25.6 | 28.4 | 37.7 |
| | 5 | 8.4 | 22.3 | 29.9 | 41.2 | 59.3 | 35.8 | 55.3 | 60.2 | 67.2 |
| | 20 | 21.8 | 44.8 | 51.6 | 64.9 | 82.0 | 60.2 | 79.9 | 82.8 | 87.1 |

Standard deviations, MassSpecGym MCES R@1: MSAlign ±3.2, MSAlign-bar ±2.5, FLARE ±2.1, MVP ±0.8. These are split-to-split or fold-swap spreads.

The "+11.8 R@1 on MCES" is MSAlign → MSAlign-bar on the MCES row (19.0 → 30.8). The paper also quotes +9.5 (Spectraverse) and +10.7 (MassSpecGym formula) for fusion, and +3.1 / +2.2 / +6.9 more from the formula filter.

**Table 4** (encoders, MassSpecGym formula split, R@1 / R@5 / R@20):

| Spectra | Molecules | R@1 | R@5 | R@20 |
|---|---|---|---|---|
| Binned (10050) | Morgan FP (4096) | 34.3 ± 1.3 | 56.2 | 71.8 |
| DreaMS (1024) | Morgan FP | 38.6 ± 2.8 | 60.4 | 77.6 |
| Binned | MolDeBERTa (768) | 44.5 ± 5.1 | 68.5 | 84.9 |
| DreaMS | MolDeBERTa | 47.5 ± 3.4 | 71.3 | 87.0 |
| DreaMS | ChemBERTa-13M | 46.9 ± 3.0 | 71.6 | 87.8 |
| DreaMS | MoLFormer | 46.5 ± 5.6 | 69.1 | 85.6 |
| DreaMS | GROVER (3200) | 42.2 ± 5.0 | 67.4 | 84.9 |
| DreaMS | MHG-GED | 47.0 ± 5.2 | 70.3 | 85.9 |

The Binned–Morgan row (34.3) is Emb-Cos's representation with the same loss. The molecule side matters more than the spectrum side: +10.2 from MolDeBERTa vs +4.3 from DreaMS.

**Table 5** (loss, MassSpecGym formula split, R@1 / R@5 / R@20, DreaMS–MolDeBERTa):

| Loss | R@1 | R@5 | R@20 |
|---|---|---|---|
| Regression mol → ms (predict DreaMS embedding) | 22.8 | 42.0 | 60.3 |
| Regression ms → mol (predict MolDeBERTa embedding) | 16.7 | 32.3 | 49.6 |
| In-batch InfoNCE | 19.5 | 42.6 | 67.7 |
| Candidate InfoNCE | 47.5 | 71.3 | 87.0 |

**Fig. 3b** (read from the figure).
- Candidate InfoNCE at B = 128: R@1 is about 34 with K = 1 negative, 40 at K = 4, 45 at K = 16, and plateaus about 47 at K = 64-256.
- In-batch InfoNCE: R@1 is about 14 at B = 32 and rises slowly to about 22 at B = 16k.

**Fig. 3a.** Candidate-pair cosine distance averages 0.09 in raw MolDeBERTa space and 0.67 in the learned space.

**Table 6 / Table 11** (fusion ablation, MassSpecGym formula split, R@1):
- Single scorers: B/FP 34.3, B/MD 44.5, D/FP 38.6, D/MD (MSAlign) 47.5.
- Mass scorers alone: 0.6 (sigma 0.01), 0.8 (sigma 0.1), 0.7 (sigma 1). Alone they cannot separate same-formula isomers, which tie with the target (ties count as failures).
- Fused:

| Fusion | R@1 |
|---|---|
| 4 alignment scorers | 54.4 (+6.9) |
| MSAlign + mass scorers | 51.3 (+3.8) |
| all 7 (MSAlign-bar) | 58.2 (+10.7) |

**Fig. 3c / Fig. 7** (error overlap).
- Jaccard overlap of "candidates ranked above the target" between alignment scorers is 0.11-0.31.
- Between alignment and mass scorers it is ≤0.08.
- Directional view (Fig. 7): MSAlign has 9.7 false positives per query on average, and 76-82% of them are also ranked above the target by the mass scorers. The other alignment models catch 39-52% of them.

**Table 9** (difficulty, MassSpecGym formula split). Difficulty is the minimum distance between the target and its closest candidate. MSAlign R@1 on the hardest K% of queries, by MCES / by Tanimoto:

| Hardest K% | 100 | 80 | 60 | 40 | 20 | 10 | 5 |
|---|---|---|---|---|---|---|---|
| MCES | 47.5 | 46.3 | 45.8 | 43.5 | 35.3 | 22.3 | 22.0 |
| Tanimoto | 47.5 | 46.1 | 42.9 | 37.8 | 29.3 | 24.0 | 25.2 |

**Rebuttal-only numbers** (OpenReview, submitted ChemBERTa version, not in v3).
- Fixed-split seed spread, R@1: MCES 15.6 ± 0.4 vs Emb-Cos 12.4 ± 0.2; formula 50.4 ± 1.5 vs 41.8 ± 1.4.
- InChIKey split, R@1: 45.1 vs Emb-Cos 39.7 on MassSpecGym; 29.6 vs 26.9 on Spectraverse.
- Calibration: temperature scaling reduces ECE from 0.47 to 0.03 on the formula split.
- Extra ppm filtering with the true mass raises R@1 (MCES: 15.0 at 10 ppm with 252 candidates, 26.6 at 1 ppm with 53). The authors then concede that the precursor-estimated mass "coincides with the ground-truth mass for only 66.9% of the samples". With the estimated mass, a 1 ppm filter lowers formula-split R@1 from 49.9 to 35.7 because it drops targets.
- [M+Na]+ is the worst adduct despite being frequent. Per-adduct expert models were a negative result. CE input gave +0.7 R@1 (reviewer vTHm quoting the submitted version).

## Answers to the five standing questions

**(a) Loss, negatives, train/serve match.**
- The loss is InfoNCE (cross-entropy over candidates, learned temperature). Negatives are 127 drawn uniformly from the query's own ≤256 mass-window PubChem candidates. There are no in-batch, same-formula-only or hard-mined negatives.
- Training negatives and test candidates come from the same generator: 10 ppm window, the same pool priority, random sampling. Within the benchmark, train and serve are matched, and the authors credit the 28-point gain over in-batch training to exactly that.
- The negatives are mostly different-formula, same-nominal-mass PubChem compounds. Same-formula isomers are only a fraction of them; the rebuttal's 1 ppm oracle window keeps about 53-103 of 256. Close structural analogs are rare: the hardest 10% of queries by nearest-candidate MCES drop to 22 R@1 (Table 9).
- They are not near-isomers produced by structural edits.

**(b) Which spectrum is read.**
- DreaMS reads the top 100 peaks by intensity plus a precursor token, with DreaMS's intensity normalization. One spectrum per query; no multi-spectrum or multi-CE merging.
- CE enters as a Fourier feature concatenated after the frozen DreaMS embedding, so it cannot change which peaks DreaMS attends to.
- The binned representation reads all peaks ≤1005 m/z at 0.1 Da.

**(c) Instrument and adduct conditioning.**
- Adduct is an input (32-d class + 32-d polarity embedding), CE is an input, and instrument is not.
- DreaMS itself sees only peaks and precursor m/z. Its pretraining is 97% Orbitrap (GeMS-A), and its embedding fine-tune is MoNA [M+H]+.

**(d) Protocol.**
- Candidates are mass-based, ≤256 within 10 ppm, built from MassSpecGym's pools by the authors' own script. The official MassSpecGym candidate files are not used.
- No formula bonus track is run. The "+Filter" variant formula-filters the mass candidates, which leaves a smaller set (on the order of 50-100) than the official formula track's ≤256 same-formula candidates. "+Filter" numbers are therefore easier than the official formula track and not comparable to it.
- The default split is the authors' formula split. The MCES numbers average the official MCES split and its val/test swap, so they do not reproduce the official test fold exactly.
- The MassSpecGym in the Wild audit (arXiv 2606.19624, June 2026) is not cited.
  - Canonicalization shortcut: neutralized, because every target and candidate is RDKit-canonicalized and candidates are regenerated.
  - Popularity order: avoided, since candidates are sampled at random within a pool rather than in PubChem order. The 1M → 4M → 118M priority remains, and with it the library-likeness bias of spurious-evals. No spectrum-masked control is reported.
  - Formula leakage: the left panel is formula-free by input. But the fusion's mass scorers read `precursor_mz` from metadata. In MassSpecGym that value is at or near the theoretical m/z for most rows. **Our measurement** on MassSpecGym 1.5 (231,104 rows; precursor m/z against theoretical from `precursor_formula`):
    - within 0.1 ppm: 38.8% of all rows, 53.7% of the official test fold;
    - within 1 ppm: 66.9% (matching the authors' 66.9% "coincides" figure);
    - median error: 0.21 ppm.
  - Measured Orbitrap or QTOF precursors are not that accurate, so these are probably library-recorded theoretical values. With sigma = 0.01-0.1 ppm, the mass scorers then act as a soft ground-truth-formula filter on about half the queries. This is plausibly much of the +3.8 (formula split) and of the mass-scorer share of the +11.8 (MCES). Our inference: the paper does not separate it. Supporting evidence: the true-formula filter adds only 2.2 R@1 on top of MSAlign-bar on the formula split but 6.9 on MCES.
  - Spectraverse precursor accuracy was not checked.

**(e) Does it beat MIST / JESTR / MVP / FLARE on a comparable protocol?**
- Only within the paper's own reimplementations, and those are weak.
  - JESTR scores 7.9 R@1 here (MCES, mass candidates) against 15.13 in its own paper (official mass track). The authors cite JESTR GitHub issue #5.
  - FLARE scores 28.4 here against 43.15 reported (mass track with formula leak; 22.66 on the official formula track).
  - MVP scores 25.6 here against 26.37 reported, which is consistent.
  - MIST scores 16.4 here against 14.64 (MassSpecGym baseline, mass track with formula).
- On the MCES split, standalone MSAlign (19.0) loses to the reimplemented MVP (25.6) and FLARE (28.4). Those read the true formula, MSAlign does not.
- MSAlign-bar (30.8) edges FLARE (28.4), with the mass-scorer caveat above.
- Against published clean numbers, nothing is directly comparable (different candidate sets, fold averaging):
  - MIST + data-safe MIST-CF formula on the official mass track: 26.64 R@1 (Wild Table 2).
  - Official formula track: FLARE 22.66, ICEBERG 36.18, MIST vFRIGID 53.76 (Wild Table 3).
- MSAlign-bar +Filter's 37.7 sits on a smaller formula-filtered set. It does not establish that MSAlign beats MIST trained on simulated spectra, or ICEBERG, on the formula track.
- On the paper's formula split, MSAlign beats every reimplemented baseline, including formula-reading ones (47.5 vs MIST 41.4). That split is in-distribution by the paper's own shift metric.

## Limitations and caveats

- **Author concessions.**
  - Performance depends on the frozen foundation models; no de novo capability.
  - Formula oracle is used only in "+Filter".
  - In the rebuttal: the estimated mass is exact for only 66.9% of MassSpecGym; the advantage over Emb-Cos shrinks in absolute terms on MCES (+6.4 R@1 in v3; +3.9 in the submitted version); [M+Na]+ is weak.
- **Baselines.** The baselines are reimplemented in the authors' codebase with the original hyperparameters, and several land far below their published numbers (JESTR, FLARE). The ranking against them is therefore uncertain. The cleanest comparison is with Emb-Cos (same loss, classical featurizers). It shows that the encoders are worth about 5-13 R@1 at matched loss and candidates (Table 4: 34.3 → 47.5).
- **Leakage into frozen encoders (our concern, not tested).**
  - `DreaMS_embedding` was fine-tuned with structure-derived supervision on MoNA spectra. MoNA is one of MassSpecGym's sources, so test-fold molecules may have shaped the frozen spectral encoder.
  - The MolDeBERTa pretraining corpus very likely contains test molecules unlabelled (as does every candidate pool).
  - None of this is audited. The paper's "test set is a distinct cluster" t-SNE (Fig. 2) uses the same encoders.
- **Fusion design.** Fusion weights and temperature are chosen on validation; the test fold is not used. But the MCES numbers average a model whose validation and test folds are swapped. Each variant's weights are clean; the reported mean mixes two different test sets.
- **Variance.** R@1 spreads are large on formula splits (±3.4 for MSAlign, ±5 for some encoder rows), so encoder differences ≤3 R@1 in Table 4 are within noise.
- **Spectraverse** candidate sets are also the authors' own 10 ppm regeneration, not Spectraverse's CLM decoys. The spurious-evals shortcut (library-likeness) is not controlled.

## Relevance to CASMI

- **Candidate-matched negatives are the single largest lever, and the evidence is clean.**
  - The comparison holds architecture, encoders and data fixed and changes only where negatives come from: 19.5 → 47.5 R@1. One candidate negative already beats 16k in-batch negatives (Fig. 3b).
  - This is direct outside evidence for our finding that no scorer is trained against the rivals it meets at serving. 75% of our serving rivals are generated near-isomers.
  - Prediction (extrapolation): an inverse or joint scorer trained with negatives sampled from our actual serving candidate distribution should gain far more than any encoder change. That distribution is same-formula DB windows plus generated structural edits of the seeds.
  - The loss form is simple: cross-entropy over the target plus K sampled candidates. MSAlign's curve saturates at K ≈ 64.
  - Our rivals are closer to the truth than theirs. Their negatives are mostly other-formula, same-mass PubChem compounds, and their hardest-decile R@1 is about 22. So the plateau K and the gain for us are unknown; mixing in hard rivals is where we should go beyond MSAlign.
- **Precompute frozen per-structure and per-spectrum embeddings, train only heads.**
  - This matches our compute rules: per-structure values computed once, hot paths read arrays. It makes candidate-set losses nearly free.
  - What we can adopt: a frozen molecule-LM embedding (MolDeBERTa/ChemBERTa/MoLFormer class) as one candidate-side feature, stored once per structure in the molstore.
  - What we should do better: our candidates are near-isomers that differ by substituent position. Pooled SMILES-LM first-token embeddings put same-mass candidates at cosine distance 0.09 (Fig. 3a). Expect them to separate positional isomers poorly, and keep atom- or fragment-level structure on the candidate side.
  - Licence check needed: MolDeBERTa weights are gated.
- **Spectrum side.**
  - DreaMS adds 4.3 R@1 over 0.1-Da bins, a smaller gain than the molecule side gives.
  - MSAlign reads one spectrum, top 100 peaks, with CE only as a late concatenation. That is the same evidence-truncation pattern we flagged in our own scorer (first CE only, ~68% of sqrt-intensity weight). The paper does not test multi-CE input, so it says nothing about the size of that loss.
  - DreaMS is Orbitrap-heavy, and our hidden set is timsTOF. Its value for us is unmeasured.
- **Late fusion of complementary scorers.**
  - The fused scorers have low error overlap (alignment-model Jaccard 0.11-0.31), so they add near-additively: +6.9 from fusing four alignment models.
  - We already fuse with a learned ranker. The transferable part is their measurement: score heterogeneous towers (different featurizers) and check error overlap before adding a feature.
  - Their mass scorers are irrelevant for us (formula known) and partly a MassSpecGym metadata artefact.
- **What it does not address.** Near-isomers that spectra cannot separate, priors, and the forward direction. Its failure analysis (Table 9) confirms that pooled-embedding retrieval collapses on the closest rivals, which is our main loss.
- **Comparability.** Do not cite 30.8 or 37.7 R@1 as MassSpecGym SOTA. The candidate sets, fold averaging, metadata-mass fusion and "+Filter" subset differ from the official tracks. The clean takeaway is the within-paper ablations (Tables 4-6, Fig. 3b), not the leaderboard position.
