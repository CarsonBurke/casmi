# Iona: Scaling Laws for Mass Spectrometry Foundation Models

| | |
|---|---|
| Authors, venue, year | Anonymous. ICLR 2027 Conference Submission 53581 (OpenReview, submitted 18 Sep 2026; revised PDF 18 Nov 2026, which was read here). Reviews at fetch time: ratings 2 (weak reject), 1 (clear reject), 3 (weak accept) |
| Links | [OpenReview forum zNQW5l7c8z](https://openreview.net/forum?id=zNQW5l7c8z); code https://anonymous.4open.science/r/iona-7E82/ (stated). Checkpoints are said to be Apache-2.0 and the corpus CC BY 4.0. Pretraining corpus MSConsensus-100M (Gao et al., 2026; Harvard Dataverse) |
| Full text | [full/iona.md](full/iona.md) |
| Task | pretraining (self-supervised spectrum encoder) and a scaling study, mostly proteomics. Revised App. V adds small-molecule library search and MassSpecGym molecule retrieval |
| Input → output | set of up to 512 (m/z, intensity) peaks → per-peak states and a pooled embedding; m/z enters only through pairwise differences |

## Claim in one paragraph

Iona is a family of five transformer encoders, 25.6 M to 395.5 M parameters. They are pretrained with one recipe
on 100 M consensus peptide MS/MS spectra from PRIDE (MSConsensus-100M) by masked intensity prediction: about half
the peaks have their intensity hidden, and the model predicts how intensity is distributed over the hidden peaks.
The token carries no absolute m/z. Mass enters only as a learned per-head attention bias on Fourier features of
pairwise differences m_i − m_j, so the encoder is translation-invariant in m/z.

Held-out loss follows L(N, D) = A (N/1e10)^−α + B (D/1e10)^−β with α = 0.14 and β = 0.57 (in-sample fit,
one run per size). The fitted compute-optimal size lies beyond 400 M.

Downstream scaling is task-dependent:
- Peptide denoising and synthetic chimera decomposition saturate at 200 M.
- DIA precursor prediction and DDA chimericity improve through 400 M and track pretraining loss (r = −0.98 and
  −0.97).
- Contrastively fine-tuned retrieval is excellent in-distribution but loses badly to binned cosine and GLEAMS
  on external and low-resolution data.

In the revision, the same architecture pretrained on 25.2 M small-molecule spectra (GeMS-A10 + MSnLib 2024 +
MassSpecGym train) beats off-the-shelf DreaMS in spectral library search: MassSpecGym open Hit@1 0.943 vs 0.831.
It reaches MassSpecGym molecule-retrieval Hit@1 21.4 % (formula candidates) / 27.5 % (mass candidates) at 100 M,
with gains levelling off beyond 100 M. The molecule side of that retrieval model is not described.

## Method

**Encoder** (Sec. 3.1, Fig. 5, App. C Table 6).
- Spectrum preprocessing:
  - Intensities are normalised to sum 1 (the spectrum is a pmf over its own peaks).
  - The token embedding is a learned projection of log I_bar_i plus a mask indicator.
  - No m/z in the token, no positional encoding, no precursor token. The precursor is not used in pretraining
    (Sec. 1 contribution 5: "uses no ... precursor information").
- Mass enters only as an attention bias:
  - phi(x) = [sin(2 pi f_k x), cos(2 pi f_k x)] for k = 1..256, with f_k log-spaced from 1e−3 to 190 cycles/Da.
  - b_ij^(h) = MLP_h(phi(Δm_ij)), where MLP_h has 2 layers and 32 hidden units. The bias is added to
    q_i·k_j / sqrt(d_h).
  - The bias network is shared across layers, so each head has one readable function b_h(Δm).
  - Bias network total: 131,592 parameters at 25 M.
- Sizes (layers / hidden / heads / FFN):

  | Model | Layers | Hidden | Heads | FFN |
  |---|---|---|---|---|
  | 25M | 8 | 512 | 8 | 2,048 |
  | 50M | 10 | 640 | 10 | 2,560 |
  | 100M | 13 | 800 | 10 | 3,200 |
  | 200M | 16 | 1,024 | 16 | 4,096 |
  | 400M | 20 | 1,280 | 20 | 5,120 |

  Dropout is 0.1. Input is capped at 512 peaks (92.2 % of corpus spectra fit; median 207 peaks).
- Pooled embedding: a projection of the mean- and max-pooled per-peak outputs (App. E).

**Pretraining objective** (Eq. 3). For the masked set M (about 50 % of peaks; m/z stays visible, only the
intensity embedding is replaced by [M]):
- target q_i = I_i / sum_{j in M} I_j
- prediction p_i = softmax over M of u_i, where u_i is a linear-head logit
- L_MIP = sum_{i in M} q_i log(q_i / p_i), i.e. KL(q || p)

The authors' argument for this objective over DreaMS-style masked m/z: masked m/z is ill-posed because valid
fragments are often absent, whereas masked intensity is well defined because positions stay visible.

**Optimisation.**
- 540,423 steps (3 epochs) at effective batch 512.
- AdamW β = (0.9, 0.95), weight decay 0.01, peak LR 1.3e−4, 2,000 warm-up steps, cosine decay, gradient clip
  1.0.
- Hyperparameters were tuned at 50 M and reused at all sizes.
- 8–32 supercomputer nodes for 2–3 days per model.
- Held-out loss on 1 M spectra; 40 post-warm-up checkpoints in the scaling fit.

**Fine-tuning protocols** (App. E):
- Frozen probe; full fine-tune with the encoder at a lower LR than the head.
- Supervised contrastive (SupCon) "specialisation", temperature 0.002, batches of 64 peptides × 4 replicate
  spectra, two stages.
- A 4.8 M-parameter peptide "student" transformer trained by L2 to the frozen 400 M teacher's normalised
  spectrum embedding (cross-modal peptide → spectrum space).

**Small-molecule variant** (App. V).
- Same architectures and optimiser, pretrained for 100 k steps at batch 512 on 25,247,011 spectra:
  - 23,512,151 GeMS-A10 (the DreaMS pretraining set)
  - 1,561,285 MSnLib 2024 (MS2 and MSn)
  - 173,575 MassSpecGym training-fold spectra (labels not read)
- Contrastive library-search fine-tune: InfoNCE on the MassSpecGym training fold only (194,119 spectra, 22,746
  molecules), 192 molecules × 2 spectra per batch, "with the m/z 1.0 and precursor anchor peaks".
- **Anchor peaks.** Adding a synthetic peak at m/z 1.0 makes every difference to it equal to an absolute m/z,
  and a precursor peak supplies the precursor. So the fine-tuned small-molecule model is not "relative-only" in
  effect. The paper does not discuss this.
- A "+ precursor" molecule-retrieval variant receives the precursor as an absolute mass.
- **Undisclosed molecule side.** How candidate structures are encoded or scored is never described: no
  molecule encoder, fingerprint head or student is given for Table 32.

**Metadata (c).**
- No instrument, collision-energy or adduct input anywhere in pretraining. The corpus carries
  instrument/vendor metadata (Dataverse release) that is not used.
- In the intensity-prediction fine-tune, NCE and precursor charge are embedded per ion slot (App. E).
- Chimericity inputs include precursor m/z, charge and window (Table 27).

**Cross-instrument evidence.**
- Relative-only vs absolute-only matched 25 M ablation (App. S, one seed):
  - Pretraining loss: absolute 0.0658 vs Iona 0.0688 (absolute is better).
  - Under synthetic test-time drift the denoising AUROC change is −0.52 vs −0.06 % at 10 ppm, −2.24 vs −0.25 at
    20 ppm, −6.49 vs −0.94 at 50 ppm and −8.58 vs −1.77 at 100 ppm.
  - Under constant offsets of +0.01 / +0.1 / +0.5 Da it is −7.10 / −12.68 / −15.11 vs 0.00 (Table 25).
- Retrieval transfer (Sec. 4.5, Fig. 3):
  - Low-resolution ion-trap HEK spectra: fine-tuned Iona MAP@R 0.170 vs GLEAMS 0.530 and binned cosine 0.554.
  - High-resolution yeast: 0.600 vs 0.770 / 0.916.
  - Frozen 400 M + ABTT reaches 0.709 on yeast (App. H), but the layer and D were picked on the test set.
- Small-molecule "cross-instrument" library search (Table 30): only library spectra from a different
  instrument type are eligible. Fine-tuned Iona-metabolomics-25M 0.778 vs DreaMS 0.600–0.601 Hit@1.
  Instrument types are not broken down, and timsTOF is not mentioned.

## Data

- **Pretraining (proteomics): MSConsensus-100M.**
  - Full release: 110,209,043 consensus spectra from 1.01 PB of raw data in 1,500 PRIDE repositories.
    Identified spectra sharing a (peptide, charge, fixed mod) key are clustered, and WSBIN emits 5–100 consensus
    spectra per cluster.
  - ML release: 100 M train / 1 M validation / 1 M test (190 GB parquet).
  - These are peptide spectra. No NIST.
- **Pretraining (small molecules):** GeMS-A10 (MassIVE/GNPS user uploads, unlabelled), MSnLib 2024,
  MassSpecGym train fold.
  - No NIST in pretraining.
  - Overlap control: MassSpecGym val/test folds excluded. MSnLib 2024 molecules in MassSpecGym val/test
    removed by first InChIKey block (290,769 spectra). MSnLib 2025 held out entirely.
  - The 20,000 MSnLib 2025 queries come from 16,834 molecules found in neither MassSpecGym nor MSnLib 2024.
  - GeMS-A10 overlap with test molecules "cannot be audited".
  - All of these sources are allowed for us.
- **Downstream:** all proteomics except App. V (Table 7). Overlap of downstream proteomics data with
  MSConsensus source accessions was "not audited for any row".

## Results

**Pretraining scaling** (Sec. 4.1, App. G, Fig. 1).
- Fit: A = 0.05294, B = 0.02878, α = 0.1375, β = 0.5709, log-space R² = 0.9886 over 40 checkpoints (8 per run,
  so correlated).
- Compute is the 6ND proxy, and the fit is in-sample. The data exponent is about 4× the parameter exponent.
- Final held-out loss: 25M 0.0688, 50M 0.0615, 100M 0.0583, 200M 0.0549, 400M 0.0543.
- The 200 → 400 M step is small (0.0006). In Fig. 1 the curves of all sizes nearly converge at the largest
  budgets.

**Downstream scaling ladder** (Table 1; FT = fine-tuned, 3-seed means unless noted).

| Task | Metric | 25M | 50M | 100M | 200M | 400M | Control |
|---|---|---|---|---|---|---|---|
| Denoising, FT | test AUROC | – | 0.936 | 0.943 | 0.946 | 0.945 | from scratch 0.882–0.898 |
| Denoising, FT | loss floor E_N | – | 0.3125 | 0.2955 | 0.2892 | 0.2906 | – |
| Retrieval, contrastive | MAP@R (220k enc.) | – | 0.657 | 0.665 | 0.658 | 0.703 | random init ≈ chance |
| Decomposition, FT | synthetic F1 | 0.851 | 0.879 | 0.896 | 0.913 | 0.913 | random backbone 0.716 |
| Decomposition, FT | HCT116 F1 | 0.657 | 0.692 | 0.701 | 0.757 | 0.767 | random backbone 0.643 |
| DDA chimericity, FT | mean project AUROC | 0.832 | 0.846 | 0.859 | 0.862 | 0.872 | random init 0.727 |
| DIA precursors, FT | bin AP | 0.698 | 0.716 | 0.728 | 0.739 | 0.748 | random init 0.533 |

- Denoising vs pretraining steps S: L(N, S) = E_N + B (S/1e5)^−β with β = 0.46 ± 0.04 and R² = 0.997. A
  10 k-step checkpoint (2 % of pretraining) already recovers most of the gain.
- De novo (Table 2): Iona-50M pretrained vs random init, one epoch on MassIVE-KB, yeast split. AA precision
  0.809 vs 0.547; peptide recall 0.675 vs 0.398.
- Full nine-species mean peptide recall (Table 26): 0.683 vs Casanovo v5 0.620. Iona loses on mouse and
  Ca. Endoloripes AA precision.
- Chimericity vs supervised Casanovo v5.2.0 encoder (Fig. 4): frozen 0.811 vs 0.802; full fine-tune 0.854 vs
  0.820. The 400 M size was chosen post hoc. The frozen sweep is non-monotone (Table 23: 0.714, 0.770, 0.733,
  0.764, 0.811).
- Rescoring:
  - +20,763 PSMs (5.6 %) on 18 unseen HCT116 runs over a shuffled null.
  - Added to the full MS2Rescore pipeline, only +251 to +698 PSMs on the 8-run set (Table 16, 128,211 → 128,909).

**Small-molecule spectrum library search** (Table 30). MassSpecGym test fold: 17,217 queries, 231,104 library
spectra.

| Method | Open Hit@1 | Open MAP | Precursor (±0.01 Da) Hit@1 | Cross-instrument Hit@1 |
|---|---|---|---|---|
| Iona proteomics-25M, zero-shot | 0.316 | 0.065 | 0.790 | 0.167 |
| Iona metabolomics-25M, zero-shot | 0.328 | 0.070 | 0.809 | 0.168 |
| DreaMS (released) | 0.822 | 0.441 | 0.963 | 0.600 |
| DreaMS (MassSpecGym checkpoint) | 0.831 | 0.464 | 0.972 | 0.601 |
| Iona proteomics-25M, fine-tuned | 0.924 | 0.666 | 0.972 | 0.714 |
| Iona metabolomics-25M, fine-tuned | 0.943 | 0.742 | 0.974 | 0.778 |

MSnLib 2025 (Table 31; 20,000 novel-molecule queries, 202,677 library spectra). Open Hit@1 / MAP / precursor
Hit@1:

| Method | Open Hit@1 | Open MAP | Precursor Hit@1 |
|---|---|---|---|
| Iona frozen | 0.399 | 0.056 | 0.707 |
| DreaMS released | 0.935 | 0.483 | 0.955 |
| DreaMS MassSpecGym checkpoint | 0.934 | 0.484 | 0.957 |
| Iona fine-tuned, proteomics init | 0.954 | 0.535 | 0.959 |
| Iona fine-tuned, metabolomics init | 0.963 | 0.553 | 0.966 |

**MassSpecGym molecule retrieval** (Table 32). Test fold, 17,556 spectra, up to 256 candidates; Hit@1 / 5 / 20 in
%. † marks literature values.

| Method | Formula candidates | Mass candidates |
|---|---|---|
| Random† | 3.1 / 11.4 / 27.7 | – |
| MIST† | 9.6 / 22.1 / 41.1 | 14.6 / 34.9 / 59.2 |
| JESTR† | 11.9 / 33.0 / 61.5 | – |
| MSAlign† (formula-free) | – | 16.2 / 35.6 / 59.9 |
| MVP† (uses formula) | 11.1 / 31.1 / 62.0 | 26.4 / 58.9 / 86.9 |
| FLARE†, given true formula | 22.7 / 50.0 / 75.2 | 43.2 / – / – |
| Iona proteomics 25M / 50M / 100M / 200M / 400M | 17.4/37.6/61.8, 17.0/36.5/60.3, 19.0/39.5/62.9, 20.0/40.6/64.9, 18.2/40.0/63.8 | 20.7/41.7/61.7, 20.3/40.9/62.1, 22.6/43.9/64.5, 24.5/46.5/66.3, 23.3/45.7/67.1 |
| Iona metabolomics-25M | 18.3 / 38.9 / 63.1 | 23.2 / 45.3 / 65.5 |
| Iona metabolomics-25M + precursor | 20.5 / 42.8 / 66.2 | 26.2 / 48.0 / 66.4 |
| Iona metabolomics 50M / 100M / 200M / 400M | 19.1/41.1/65.1, 21.4/42.6/67.2, 20.6/43.9/67.0, 20.7/42.2/66.4 | 24.5/46.1/66.1, 27.5/49.9/69.2, 27.2/50.6/69.6, 26.1/50.0/69.8 |

All Iona rows are single-seed; the authors say differences under about 1 point are ties.

**Answers to the brief:**
- (d) DreaMS is compared on library search, off the shelf only, against a fine-tuned Iona. MIST, JESTR, MVP and
  FLARE appear only as literature numbers on molecule retrieval. There is no MS2DeepScore and no spectral
  entropy. ICEBERG / GLACIER are not compared.
- (e) Pretraining loss scales smoothly to 400 M. Downstream:
  - Proteomics real-data tasks improve to 400 M.
  - Denoising and synthetic decomposition saturate at 200 M.
  - Small-molecule molecule retrieval levels off beyond 100 M after 100 k pretraining steps on 25 M spectra.
  - Small-molecule library search was reported at 25 M only.

## Limitations and caveats

- **One run per size; hyperparameters tuned at 50 M only.** The scaling fit uses 8 correlated checkpoints per
  run from single cosine schedules, which is not equivalent to separate runs at each budget. The compute-optimal
  claim is an extrapolation with no IsoFLOP sweep (authors' concession).
- **Test-set selection.**
  - The denoising recipe was picked from a 216-configuration grid on test AUROC (App. J; reviewer 8g4q; the
    authors show validation ranking picks nearly the same config).
  - ABTT layer and D were chosen on test (App. H, "upper bounds").
  - The chimericity size of 400 M was chosen post hoc.
  - Reviewer 8g4q also cites a reported ~0.014 AUROC discrepancy between logged and reloaded checkpoints.
- **Library-search comparison is not like-for-like.** Iona is fine-tuned with InfoNCE on the MassSpecGym train
  fold and tested on the test fold. DreaMS is used off the shelf. DreaMS's own similarity checkpoint was
  fine-tuned on MoNA only, with a triplet loss.
- **Molecule retrieval method undisclosed.** The candidate-structure scorer is not described. Without knowing
  how candidates are encoded, one cannot rule out the canonical-SMILES shortcut that inflated other MassSpecGym
  retrieval numbers (MassSpecGym in the Wild).
- **FLARE comparison mis-framed.** The paper calls FLARE (22.7 %) the only better method "given the true
  formula", but on the formula-candidate track every method implicitly knows the formula, since all candidates
  share it.
- **Relative-only claim does not reach the small-molecule results.** The small-molecule fine-tune adds an m/z
  1.0 anchor and a precursor peak, reintroducing absolute mass. The "+ precursor" variant is better by 2–3
  points Hit@1. The matched ablation shows absolute mass fits pretraining better on clean data.
- **External transfer of the fine-tuned embedding is poor in proteomics** (HEK low-res 0.170 vs binned cosine
  0.554). The authors blame the contrastive recipe; reviewer 8g4q suspects the masked-intensity objective. The
  experiments do not separate these.
- **Reviews.** Reviewers flagged AI-generated presentation and weak motivation for the objective. Ratings were
  2 / 1 / 3 at fetch time. Results are not reproduced by anyone else.

## Relevance to CASMI

- **The objective matches our forward-model target.**
  - Masked intensity distribution over visible peak positions, KL(q || p) over the masked set, is a
    self-supervised version of what our forward model F learns: an intensity distribution over peaks given
    positions.
  - It shows that mass differences alone carry enough to predict where intensity goes (learned bias peaks at
    residue, neutral-loss and isotope Δm).
  - For us, an Iona-style encoder pretrained on GeMS + MSnLib + MassSpecGym + Enveda-180-like data (all
    allowed) is a candidate spectrum trunk for the inverse/joint model. Its relative-Δm attention bias directly
    represents neutral losses, which our fragment-based scorer encodes by enumeration.
  - Extrapolation: if timsTOF calibration differs from Orbitrap training data by a few ppm, a Δm-bias encoder
    degrades much less than absolute-m/z encoders (Table 25: 5–9× less under ppm drift). This bears on the
    hidden-instrument shift. But our formula-annotated pipeline already absorbs calibration by formula matching
    within tolerance, so the gain may be small for us.
- **Scaling evidence for small molecules is thin but informative.**
  - Molecule retrieval saturates by 100 M after 100 k steps on 25 M spectra.
  - Proteomics loss gains from 200 → 400 M are tiny.
  - Prediction for us (extrapolation): with our data (well under 1 M labelled small-molecule spectra; GeMS-scale
    unlabelled data available), encoder size beyond ~100 M will not be where hidden-set weight is lost.
  - It agrees with DreaMS (quality over quantity) and with our analysis that rivals and the candidate prior
    dominate.
- **Library search vs candidate ranking.**
  - Library-search Hit@1 of 0.94 on MassSpecGym says that same-molecule spectrum matching is nearly solved when
    a reference spectrum exists.
  - Molecule retrieval among 256 same-formula candidates is still about 21 % Hit@1. The gap is the
    structure-discrimination problem we face, and pretraining scale does not close it.
- **Pretraining helps under matched conditions.** Random-init controls show large gains: contrastive retrieval
  from scratch stays at chance; de novo peptide recall 0.398 → 0.675. This supports initialising any
  spectrum trunk from self-supervised weights rather than training retrieval from scratch.
- **Do not adopt.**
  - The contrastive spectrum-spectrum fine-tune: it narrows to the training distribution.
  - The relative-only purism: absolute precursor and m/z information helps on small molecules by the paper's
    own Table 32.
  - Better: Δm bias plus absolute m/z plus precursor token, as in DreaMS / Pairwise Attention.
