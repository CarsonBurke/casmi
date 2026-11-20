# MS-GPT: Rethinking MS/MS De Novo Structure Elucidation as Spectrum-Induced Posterior Querying of a Molecule-Language Model

| | |
|---|---|
| Authors, venue, year | Xin Zhao, Yumin Liu, Zhuo Li, Weichu Zheng, Feng Zhu, Xiaokang Yang, Yaohui Jin, Yanyan Xu (Shanghai Jiao Tong University; Zhuo Li listed as independent researcher, Beijing, in v2, ByteDance in v1). arXiv v1 26 Jul 2026, **v2 29 Oct 2026 (this entry)**. No venue stated. |
| Links | arXiv https://arxiv.org/abs/2607.23607 ; code https://github.com/VIKI623/MS-GPT (Apache-2.0) ; v1 README pointed to assets (checkpoints, LoRA adapters, benchmark data, optional 100M pretraining set) on SJTU Cloud https://pan.sjtu.edu.cn/web/share/8f63823e4d82280636e537d1c789128d (no licence stated for assets; not re-checked for v2) |
| Full text | [full/ms-gpt.md](full/ms-gpt.md) (v2) |
| Task | de novo generation (fingerprint-mediated, formula known) |
| Input → output | MS/MS spectrum + formula → frozen MIST 4096-bit fingerprint posterior → 20 thresholded fingerprint queries x 5 samples → SAFE strings → formula-matched candidates ranked by generation frequency |

## Version changes (2026-11-19): v1 → v2

**Why the numbers fell: the encoder.** v1 used the MIST checkpoints released with FRIGID v2. FRIGID v3 (see
[frigid](frigid.md)) disclosed that these were trained with simulated spectra of PubChem molecules selected for
structural similarity to the test molecules (exact test structures excluded). MS-GPT v2 App. B.3 repeats this for
the MassSpecGym checkpoint. v2 switches to the "official" **MIST 2M-aug (NPLIB1) and 4M-aug (MassSpecGym)**, the
FRIGID v3 retrained, test-agnostic encoders. Evidence that the encoder, not the decoder fix, carries the drop:
App. B.3 Table 8 re-runs v2's pipeline on the legacy encoders and gets back to v1-sized numbers (NPLIB1
26.62/42.98, MassSpecGym 24.81/32.25). The legacy-encoder rows are labelled "corrected evaluations" without naming
the correction; they differ from v1 (NPLIB1 top-1 29.76 → 26.62, MassSpecGym top-10 28.65 → 32.25) because the
LoRA ranks, band, ranking (formula match first plus repair) and test set (all 17,556 MassSpecGym spectra) also
changed. The share due to each is not separable from the paper.

| Quantity | v1 | v2 | Where (v2) |
|---|---|---|---|
| MIST encoder | FRIGID-released (legacy, similarity-selected augmentation) | official MIST 2M-aug / 4M-aug | Table 1 caption, C.5 |
| NPLIB1 MS-GPT top-1 / top-10 | 29.76 / 41.07 | **17.09 / 27.59** | Table 1 |
| MSG MS-GPT top-1 / top-10 | 23.91 / 28.65 | **10.22 / 13.21** | Table 1 |
| NPLIB1 MS-GPT top-1 / top-10 MCES; Tanimoto | 7.38 / 5.51; 0.61 / 0.67 | 6.69 / 5.11; 0.53 / 0.61 | Table 1 |
| MSG MS-GPT top-1 / top-10 MCES; Tanimoto | 15.50 / 11.74; 0.52 / 0.54 | 12.09 / 10.55; 0.39 / 0.45 | Table 1 |
| NPLIB1 FRIGID (baseline row) | 25.03 / 33.37 | 14.16 / 25.27 | Table 1 |
| MSG FRIGID (baseline row) | 18.29 / 22.00 | 9.05 / 12.23 | Table 1 |
| Margin over FRIGID, top-1 / top-10 | NPLIB1 +4.73 / +7.70; MSG +5.62 / +6.65 | NPLIB1 +2.93 / +2.32; MSG **+1.17 / +0.98** | Sec. 4.2 |
| NPLIB1 MS-GPT-Base (no LoRA) | 28.42 / 33.78 | 15.87 / 23.93 | Table 2 |
| MSG MS-GPT-Base | 22.77 / 26.96 | 9.27 / 12.75 | Table 3 |
| Density band K | [0.95, 1.50] | **[0.85, 1.25]** | C.4 |
| D_enc (NPLIB1 / MSG) | 47.95 / 42.03 | 47.07 / 42.27 | C.4 |
| Threshold endpoints NPLIB1; MSG | (0.062, 0.292); (0.069, 0.274) | **(0.000943, 0.9553); (0.03113, 0.7947)** | C.4 |
| LoRA | rank 4 (alpha 8), 350,212 params, both datasets | rank 8 (alpha 16), 700,424 params NPLIB1; rank 16 (alpha 32), 1,400,848 params MSG | C.3 |
| Group weights CE / KL (frozen-hit, residual, low-coverage) | 0.05/2.0, 1.0/1.0, 0/0.5 | 0.0/1.0, 2.0/0.5, 0.1/0.25 | Table 10 |
| LoRA steps / chosen checkpoint | 3000 / 4000 steps; ckpt 3000 / 2500; 8x A800 | 6000-step schedule; ckpt 1000 (NPLIB1) / 3000 (MSG); one GPU, batch 64 | C.3 |
| Ranking | frequency, ties by posterior similarity; formula filter implied | **formula match → frequency → posterior similarity; formula repair by local atom/bond edits when < k matches** | C.5 |
| MCES evaluator | DiffMS config, threshold 100 | threshold 15, stronger bound on, CBC 600 s (Wild setting) | C.5 |
| Pretraining records | 100,007,359 | 100,001,004 | C.2 |
| Compute at B=100 (RTX 6000 Ada) | 0.93 s/spec (generation) | 2.60 (NPLIB1) / 2.80 (MSG) s/spec incl. top-10 postprocessing | Table 4 |
| Pretraining-scaling 1B checkpoint (NPLIB1) | 31.55 / 37.80 | 17.34 / 25.27 | Table 5 |
| Radius-2 ambiguity example (MSG; NPLIB1) | hydroxyl relocation 1.00/0.95/0.86; side-chain relocation 0.83/0.64/0.54 | residue permutation 1.00/0.91/0.77; dipeptide reversal 0.78/0.57/0.48 | Table 11 |
| New in v2 | | Recall column; formula-unknown (B.1); from-scratch 50M decontaminated-corpus route (B.2); legacy-encoder archive (B.3); case studies (App. D) | |
| Baselines | MSAnchor, MBGen rows | dropped; FOAM added; MolForge† now 5.62 / 3.29 top-1 (was 2.24 / 10.73); MS-BART MSG now InChIKey-14 (1.26 / 1.28) | Table 1 |

## Claim in one paragraph

Fingerprint-to-molecule decoders are trained on exact (oracle) fingerprints but queried at test time with one
thresholded copy of a noisy predicted posterior. MS-GPT (1) pretrains a fingerprint- and formula-conditioned
SAFE-GPT (150.1M parameters) on about 100M molecules with oracle fingerprints and no spectra; (2) converts the MIST
posterior into a band of 20 thresholds whose expected active-bit count spans 0.85-1.25x the encoder training set's
true count, samples 5 SAFE strings per threshold, and ranks InChIKey-14 groups by formula match, then frequency;
(3) fits a small dataset-specific LoRA adapter on thresholded posteriors of the benchmark training spectra. With
the formula known, B=100 and the honest MIST encoders, it reports 17.09% / 27.59% top-1 / top-10 on NPLIB1 and
10.22% / 13.21% on MassSpecGym, 1-3 points above FRIGID on the same encoders.

## Method

- **Conditional molecule-language model (Sec. 3.2, App. C.1, Table 9).**

  | Component | Description | Parameters |
  |---|---|---|
  | Backbone | GPT-2 warm-started from SAFE-GPT: 12 layers, d=768, 12 heads, sequence length 256, SAFE vocabulary 1880 + `<`, `>` = 1882 | 86.7M |
  | Fingerprint encoder | Learned embeddings of active-bit indices of a 4096-bit radius-2 Morgan fingerprint, at most 256 active bits in ascending index order, 2-layer Transformer | 18.5M |
  | Formula encoder | 14 element tokens (C H N O S P F Cl Br I B Si Se As), count MLP | 1.8M |
  | Cross-attention | Blocks after layers 2, 4, 6, 8, 10, 12 over a 270-position context (256 FP + 14 formula) | 42.5M |
  | Context projection | Linear 768 → 768 | 0.6M |
  | Total | | 150.1M |

- **Pretraining (App. C.2).**
  - Data: a subset of the SAFE-GPT molecule collection, stereo stripped, records whose InChIKey-14 matches any
    validation or test structure of either benchmark removed; 100,001,004 records.
  - Formula-grouped batching: formula groups with at least 64 records form whole same-formula batches.
  - 2 epochs, AdamW, peak LR 3e-4 cosine, bf16, global batch 1024; about 358 GPU-hours on 8x A800.
- **Density band calibration (Sec. 3.3, App. C.4).**
  - D_enc = mean true active bits on the encoder's training split (47.07 NPLIB1, 42.27 MSG). A(t) = expected
    active bits of 1[pi > t] there; t_kappa solves A(t) = kappa * D_enc.
  - K = [0.85, 1.25], shared, "chosen empirically with reference to validation-set metrics". Endpoints map to
    (0.000943, 0.9553) on NPLIB1 and (0.03113, 0.7947) on MSG; M = 20 thresholds spaced linearly between them.
  - Our reading: a threshold interval this wide for a 0.85-1.25x density change means the 2M-aug/4M-aug
    posteriors are close to binary (most mass near 0 or 1), so many of the 20 thresholds probably give the same or
    nearly the same query. The paper does not report the number of distinct queries.
  - Fig. 11 (post hoc): the high-fidelity share peaks slightly below kappa = 1; validation and test curves nearly
    overlap.
- **Sampling, ranking, repair (App. C.5).** Temperature 1.0, top-k 50, top-p 0.95. Decode, canonicalise
  tautomers, strip stereo, group by InChIKey-14. Rank by formula match, then generation frequency, then posterior
  similarity (max Morgan Tanimoto to the grid queries). If fewer than k formula-matched structures exist, local
  atom/bond edits repair wrong-formula candidates (one per parent, chosen by posterior similarity), appended after
  the true matches. Recall is evaluated at k = B.
- **Posterior-aligned adaptation (Sec. 3.4, Eq. 7, App. C.3, Table 10).**
  - LoRA on 39 linear layers of the query-reading path (fingerprint encoder value/combine projections, context
    projection, six projections per cross-attention block). Base frozen. Rank 8 / 700,424 params (NPLIB1), rank 16
    / 1,400,848 (MSG).
  - Each training spectrum is fed as 1[pi > t], t uniform in the band. Loss: group-weighted CE plus forward KL to
    the frozen model. Groups from the frozen model's B=100 pool: frozen-hit (target in pool; CE 0.0, KL 1.0),
    residual (miss, best query-oracle Tanimoto c >= 0.40; CE 2.0, KL 0.5), low-coverage (miss, c < 0.40; CE 0.1,
    KL 0.25). The oracle fingerprint is used only to assign groups.
  - AdamW, LR 1e-4, 6000-step schedule, batch 64 on one GPU; checkpoints at steps 1000 (NPLIB1) and 3000 (MSG).
- **MIST encoder (App. C.5, Table 1 caption).** "the corresponding dataset-specific MIST checkpoint from the
  official release": MIST 2M-aug for NPLIB1 and 4M-aug for MassSpecGym. Per [frigid](frigid.md) v3 these are
  trained with GLACIER-simulated spectra of 2M PubChem molecules (val/test InChIKeys removed) and of the official
  MassSpecGym 4M molecules at MCES > 2 from test.

## Data

- **Benchmarks (Sec. 4.1).** NPLIB1 (GNPS natural products; training and test structurally similar,
  "in-distribution") and MassSpecGym (MCES-held-out split). Legacy-encoder MSG rows cover all 17,556 test spectra
  (Table 8 caption); the main-table MSG test count is not restated but presumably the same. Adduct filtering is not
  stated.
- **Pretraining corpus.** The SAFE-GPT collection, which the SAFE paper builds from ZINC and UniChem.
  - **Forbidden-data flag: UniChem includes HMDB as a source** (UniChem source 18). HMDB structures are very likely
    in MS-GPT's 100M corpus and in SAFE-GPT's own pretraining. Only benchmark val/test InChIKey-14 blocks were
    removed.
  - The App. B.2 alternative is the MassSpecGym v1.5 50M corpus (Tanimoto >= 0.7 to any test molecule excluded).
    Its sources were not checked here; if it is drawn from the same ZINC/UniChem pool it carries the same flag.
- **Encoder training data.** Benchmark training splits plus GLACIER-simulated spectra (FRIGID v3); checkpoints
  CC-BY-NC-4.0.
- **Decontamination and proximity.** Main corpus: exact 2D test matches removed only. Proximity stratification
  (Figs. 5, 7; values read from the bars, approximate): NPLIB1 MS-GPT top-1 / top-10 about 12/20 (low, 31.7% of
  test), 20/30 (mid), 19/32 (high); MSG about 4.5/7 (low, 38.0%), 7/10 (mid, 26.1%), 18.5/22 (high, 35.9%). On
  MassSpecGym accuracy rises most from the middle to the high bin, so close pretraining analogs matter there.
  The from-scratch run on the Tanimoto-0.7-decontaminated 50M corpus (Table 7) gets MS-GPT-Base 8.88/11.55 and
  MS-GPT 8.49/11.44 on MSG, against 9.27/12.75 and 10.22/13.21 for the main route.

## Results

**Protocol.** Formula known; B = 100 (M=20 x N=5); InChIKey-14 match; Tanimoto = max radius-2 Morgan over top-k;
MCES threshold 15 with stronger bound (Wild setting); %CM = RDKit topological-fingerprint Tanimoto >= 0.675;
Recall = target anywhere in the B-sample pool. Baseline rows come from their papers, MolForge† via FRIGID; MS-GPT,
FRIGID and MolForge† share the 2M-aug/4M-aug encoders.

**Table 1: main results, formula known (top-1 acc / MCES / Tan | top-10 acc / MCES / Tan).**

| Benchmark | Model | Top-1 acc | Top-1 MCES | Top-1 Tan | Top-10 acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol | 0.00 | 48.57 | 0.12 | 0.00 | 17.58 | 0.16 |
| NPLIB1 | MADGEN | 2.10 | 20.56 | 0.22 | 2.39 | 12.69 | 0.27 |
| NPLIB1 | MIST+Neuraldecipher | 2.32 | 10.26 | 0.35 | 6.11 | 8.53 | 0.43 |
| NPLIB1 | MIST+MSNovelist | 5.40 | 13.10 | 0.34 | 11.04 | 8.57 | 0.44 |
| NPLIB1 | MIST+MolForge† | 5.62 | 20.72 | 0.43 | 11.36 | 10.55 | 0.52 |
| NPLIB1 | MS-BART | 7.45 | 9.66 | 0.44 | 10.99 | 8.31 | 0.51 |
| NPLIB1 | DiffMS | 8.34 | 10.46 | 0.35 | 15.44 | 8.54 | 0.47 |
| NPLIB1 | FRIGID | 14.16 | 7.16 | 0.51 | 25.27 | 5.79 | 0.58 |
| NPLIB1 | MS-GPT | 17.09 | 6.69 | 0.53 | 27.59 | 5.11 | 0.61 |
| MassSpecGym | MIST+MSNovelist | 0.00 | 39.84 | 0.06 | 0.00 | 18.83 | 0.15 |
| MassSpecGym | Spec2Mol | 0.00 | 36.78 | 0.12 | 0.00 | 36.02 | 0.16 |
| MassSpecGym | MIST+Neuraldecipher | 0.00 | 22.93 | 0.14 | 0.00 | 21.76 | 0.16 |
| MassSpecGym | MS-BART | 1.26 | 16.47 | 0.23 | 1.28 | 15.12 | 0.28 |
| MassSpecGym | MADGEN | 1.31 | 27.47 | 0.20 | 1.54 | 16.84 | 0.26 |
| MassSpecGym | FOAM (DiffMS + PubChem) | 1.50 | 12.21 | 0.35 | 10.28 | 6.06 | 0.53 |
| MassSpecGym | DiffMS | 2.30 | 13.96 | 0.28 | 4.25 | 11.68 | 0.39 |
| MassSpecGym | MIST+MolForge† | 3.29 | 31.77 | 0.31 | 5.65 | 16.67 | 0.40 |
| MassSpecGym | FRIGID | 9.05 | 12.60 | 0.39 | 12.23 | 11.41 | 0.43 |
| MassSpecGym | MS-GPT | 10.22 | 12.09 | 0.39 | 13.21 | 10.55 | 0.45 |

Baseline MCES values are mixed-provenance (DiffMS-era rows were not all re-run at threshold 15), so only MS-GPT vs
FRIGID MCES is clearly like-for-like.

**Tables 2 and 3: ablations at B = 100 (Top-1/Top-10; Recall = in pool).**

| Variant | NPLIB1 acc | NPLIB1 %CM | NPLIB1 Recall | MSG acc | MSG %CM | MSG Recall |
|---|---|---|---|---|---|---|
| MS-GPT | 17.09/27.59 | 53.60/63.49 | 30.65 | 10.22/13.21 | 34.54/43.44 | 14.49 |
| MS-GPT-Base (no LoRA) | 15.87/23.93 | 51.04/62.76 | 24.54 | 9.27/12.75 | 32.97/42.61 | 13.23 |
| Outer-band querying | 9.04/16.61 | 34.80/46.40 | 17.46 | 3.74/5.79 | 22.78/29.60 | 5.96 |
| Single query, kappa = 1.00 | 11.60/17.09 | 43.83/53.60 | 17.58 | 7.97/10.34 | 32.63/40.53 | 10.58 |
| Single query, val-F1 threshold | 13.68/17.83 (t=0.414) | 48.23/55.07 | 18.32 | 7.42/9.69 (t=0.302) | 31.62/38.69 | 9.87 |
| Single query, val-cosine threshold | 13.43/17.34 (t=0.519) | 48.23/54.58 | 17.83 | 6.70/9.06 (t=0.424) | 29.59/36.72 | 9.16 |

Tanimoto top-1/top-10: MS-GPT 0.53/0.61 (NPLIB1), 0.39/0.45 (MSG). Band vs best point query: +2.20/+6.11 NPLIB1,
+1.30/+2.41 MSG. LoRA: +1.22/+3.66 NPLIB1, +0.95/+0.46 MSG.

**Table 4: candidate-pool scaling** (RTX 6000 Ada + 16-core CPU; generation + top-10 postprocessing).

| B | NPLIB1 s/spec | NPLIB1 Top-1 / Top-10 / Recall | MSG s/spec | MSG Top-1 / Top-10 / Recall |
|---|---|---|---|---|
| 100 | 2.60 | 17.09 / 27.59 / 30.65 | 2.80 | 10.22 / 13.21 / 14.49 |
| 200 | 5.57 | 16.61 / 28.82 / 32.23 | 5.42 | 10.40 / 13.84 / 15.67 |
| 500 | 12.26 | 16.85 / 29.79 / 35.53 | 11.73 | 10.67 / 14.70 / 17.44 |
| 1000 | 20.32 | 16.61 / 30.04 / 38.46 | 21.16 | 10.75 / 15.07 / 18.77 |

**Table 5: pretraining scaling** (separate one-epoch MS-GPT-Base run on a filtered ~1B SAFE-GPT corpus; NPLIB1).

| Structures seen | GPU-hours | Top-1 / Top-10 | Tanimoto |
|---|---|---|---|
| 5M | 7.8 | 9.16 / 18.19 | 0.381 / 0.476 |
| 10M | 14.9 | 12.45 / 21.25 | 0.428 / 0.520 |
| 50M | 71.8 | 14.41 / 24.54 | 0.479 / 0.568 |
| 100M | 143.1 | 15.51 / 25.76 | 0.503 / 0.587 |
| 500M | 712.0 | 17.09 / 25.15 | 0.518 / 0.591 |
| 1B | 1422.5 | 17.34 / 25.27 | 0.521 / 0.594 |

Top-10 plateaus at 100M.

**Table 6: formula unknown** (MSG; MIST-CF checkpoint from MassSpecGym, formula top-1 / top-5 accuracy 39.49 /
64.32%; same 100-sample budget split over formulas). MS-GPT 5.38/7.01 with top-1 formula, 6.83/8.58 with top-5
formulas (MS-GPT-Base 5.18/6.57, 6.37/8.04).

**Table 7: pretraining route** (MSG). 50M decontaminated corpus from scratch: Base 8.88/11.55, MS-GPT 8.49/11.44
(LoRA hurts top-1; it cuts spectra with no formula-matched candidate before postprocessing from 42.81% to 27.98%;
postprocessing brings all four models below 1%). SAFE-GPT init + 100M: Base 9.27/12.75, MS-GPT 10.22/13.21.

**Table 8: legacy FRIGID MIST encoders.** NPLIB1: FRIGID v2 25.03/33.37, Base 25.15/37.48, MS-GPT 26.62/42.98.
MSG (17,556 spectra; FRIGID 17,082): FRIGID v2 18.29/22.00, Base 23.66/31.94, MS-GPT 24.81/32.25. Encoder swap
alone moves MSG top-1 from 24.81 to 10.22.

**Posterior fidelity (Figs. 4, 6; approximate bar readings).** Fidelity = best Tanimoto between the oracle
fingerprint and any band query. NPLIB1: low (< 0.5, 39.6% of test) about 0/2, mid (27.4%) about 6/19, high
(>= 0.7, 33.1%) about 45/64. MSG: **low 61.2% of test, about 0/0**; mid (20.8%) about 5/9; high (18.0%) about
51/62. On MassSpecGym essentially all hits come from the 39% of spectra whose posterior is mid or high.

**Case studies (App. D, Table 11).**
- Frequency can lock in a decoy: an NPLIB1 target in the pool with posterior similarity 1.00 (decoy 0.86) loses
  480:178 at B=1000.
- An absent target was replaced by a six-ring plus disconnected CH2 that satisfies the formula (no hard
  connectivity constraint in token generation).
- Low-fidelity MSG case: fidelity 0.192, unrelated prediction (Tanimoto 0.17) with posterior similarity 0.84.
- Radius-2 non-identifiability: an MSG residue permutation has target-decoy Tanimoto 1.00 / 0.91 / 0.77 at radius
  2 / 3 / 4; an NPLIB1 dipeptide reversal 0.78 / 0.57 / 0.48.

## Limitations and caveats

- **v1 numbers were inflated by a leakage-like encoder.** Anything citing 29.76% / 23.91% (v1) is obsolete. v2's
  NPLIB1 and MSG drops (12.7 and 13.7 top-1 points) are the encoder; the decoder's margin over FRIGID shrank to
  about 1 point on MassSpecGym.
- **MIST vFRIGID status elsewhere.** Notes that treat "MIST vFRIGID" as clean (MassSpecGym-in-the-Wild Table 3,
  hit@1 53.76%, not greyed) predate the FRIGID v3 disclosure that its augmentation pool was selected for test
  similarity. That retrieval number deserves the same suspicion.
- **HMDB in pretraining** (UniChem). The released weights are not usable under our rules.
- **The band and LoRA hyperparameters were re-tuned for v2** (band, ranks, group weights, checkpoint at step
  1000), "with reference to validation-set metrics". The band's threshold endpoints span almost [0, 1] on NPLIB1.
- **LoRA is weak evidence.** +0.95 top-1 on MSG with the main corpus, negative with the decontaminated corpus.
- **Frequency ranking.** Top-1 does not improve with B (NPLIB1 17.09 → 16.61 at B=1000) while recall rises; the
  case study shows the frequency verifier preferring a decoy the posterior disfavours.
- **Formula repair** edits wrong-formula outputs into formula-matched structures after generation; how often
  repaired structures are hits is not reported.
- Two benchmarks only; formula known in main results; MSG adduct handling unstated.

## Relevance to CASMI

- **Hardest honest split:** MassSpecGym MCES split, honest 4M-aug encoder, formula known: **10.22% / 13.21%** top-1
  / top-10, recall 14.49% at B=100 and 18.77% at B=1000. With MIST-CF formulas: 6.83 / 8.58. With a decoder corpus
  that excludes Tanimoto >= 0.7 analogs: 8.49 / 11.44. The last is the closest analogue of our "absent from every
  DB" truths, which by construction also lack exact entries in any generator corpus.
- **Leakage and oracle use.** The v1 encoder leaked through similarity-selected augmentation; v2 fixes it. The
  main 100M corpus removes only exact test structures, and MSG accuracy rises steeply with pretraining proximity.
  The formula is a test-time oracle in the headline. The oracle fingerprint is used only to group LoRA training
  examples (training split), not at test time.
- **Reach vs verification.** MS-GPT is reach-limited: on MSG 14.49% of truths are ever generated at B=100, and
  10.22 / 14.49 = 71% of those are top-1. On NPLIB1 the conditional rate is 17.09 / 30.65 = 56%. This mirrors
  toy-synth (rank-1 .917 when found vs .388 overall): the verifier is adequate once the truth is in the pool, and
  the pool is the bottleneck. Recall grows slowly with B (14.49 → 18.77 for 10x samples) and 61% of MSG spectra
  have low-fidelity posteriors with near-zero recovery, so more sampling does not fix reach; the posterior does.
  Its frequency verifier also prefers decoys in some cases.
- **Our ≈ .30 absent-from-DB weight.** If a generator of this class transferred at MSG-like reach (about 15-19%)
  and kept a 60-70% conditional rank-1 against our DB candidates (untested: it was measured only within its own
  pool), the ceiling contribution is roughly .30 x .17 x .65 ≈ .03, above our current writing mechanisms (≤ .02)
  but small. That would need an HMDB-free corpus, our own encoder and calibration. No CASMI-specific evidence.
- **Near isomers.** Radius-2 fingerprint conditioning cannot separate some positional and sequence isomers
  (Tanimoto 1.00 at r=2). These are exactly our confusable near-isomer losses. A fingerprint-conditioned writer
  cannot resolve them; the separation has to come from a spectrum-side verifier (forward fragments) or a richer
  condition.
- **Adoptable ideas, independent of the checkpoint.** (1) Density-calibrated threshold band for querying a
  fingerprint posterior (also usable for retrieval). Note the gain is largest on NPLIB1 (+6.11 top-10) and smaller
  on MSG. (2) Formula-first, frequency-consensus ranking over InChIKey-14 groups as a reranker feature. (3)
  Recoverability-grouped LoRA, weaker evidence in v2.
- **T4 budget.** 2.6-2.8 s per spectrum at B=100 on an RTX 6000 Ada including postprocessing; a T4 would be several
  times slower (not measured).
