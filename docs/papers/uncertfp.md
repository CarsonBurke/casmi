# UncertFP: Uncertainty-Aware Multi-View Evidence Fusion for Molecular Fingerprint Prediction from Tandem Mass Spectra

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 Conference Submission32218 (under review; forum created 2026-09-17, revised PDF 2026-11-14). Reviews at fetch time: three "3: Weak acceptance" (one raised during rebuttal) |
| Links | OpenReview https://openreview.net/forum?id=ZqoUV0nMb0 (PDF https://openreview.net/pdf?id=ZqoUV0nMb0, CC BY 4.0). No code link in the paper |
| Full text | [full/uncertfp.md](full/uncertfp.md) (PDF page edition, extraction not certified; reading-list `2026-anonymous-uncertfp-evidential-fingerprint-prediction.pdf`) |
| Task | inverse: spectrum → fingerprint, then candidate retrieval by fingerprint similarity; plus spectrum-level selective prediction |
| Input → output | MS/MS peaks annotated with subformulae + precursor formula + adduct → per-bit Beta(alpha_k, beta_k) over a 1024/2048/4096-bit Morgan fingerprint (mean mu, uncertainty mass u) → candidate score |

## Claim in one paragraph

A MIST-style formula transformer is run three times on three token sequences derived from one spectrum: fragment
subformulae (F), neutral losses precursor minus fragment (N), and pairwise fragment differences (Delta). Each run
emits, per fingerprint bit, a presence probability and a bounded "evidence strength". These are fused per bit with
subjective-logic style rules: reliability-weighted interpolation between summing and averaging evidence, then a
discount when confident views disagree. The result plus a training-frequency prior gives a Beta per bit. Training
is class-weighted BCE + soft-Tanimoto + a margin ranking loss that makes the spectrum's mean uncertainty mass
follow its whole-fingerprint error. Starting from trained MIST or DiffMS encoder checkpoints and fine-tuning,
soft Tanimoto rises by 0.07-0.16 absolute on CANOPUS (NPLIB1), MassSpecGym and SpectraVerse-positive (Table 1). Formula-candidate
Acc@1 rises by 0.7-10.4 points (App. D, Tables 6-8). Candidates are scored by uncertainty-weighted Tanimoto minus a
Beta-sampling standard-deviation penalty.

## Method

**Inputs and views (Sec. 4.1, App. C.2, Table 4, Eq. 30).** MIST preprocessing:
- Duplicate peaks keep the highest intensity. Base-peak normalization, then I_tilde = sqrt(I).
- Peaks outside the precursor mass range and low-intensity peaks are dropped (threshold not stated). The top L_max
  peaks by intensity are kept: **L_max = 10 on MassSpecGym**; all valid peaks on CANOPUS and SpectraVerse-positive.
- Every kept peak carries a subformula vector c_i (MIST annotation; peaks without a subformula are not used).
  Element counts are in the precursor formula's element order, D elements.

The three views, each with a precursor token t_prec (precursor formula + adduct type) appended:
- F: X_F = ((c_i, I_tilde_i)) for i = 1..L_S.
- N: X_N = ((n_i, I_tilde_i)) with n_i = c_prec - c_i, kept only if every component is nonnegative.
- Delta: X_Delta = ((d_ij, J_ij)) for directed pairs with m(c_i) > m(c_j) and d_ij = c_i - c_j nonnegative.
  J_ij = sqrt(I_tilde_i * I_tilde_j). The top L_Delta = 128 pairs by J are kept.

There is no m/z or mass-defect token beyond the formula vectors. A single spectrum per example: no multi-spectrum or
multi-collision-energy handling, and collision energy and instrument are not inputs.

**Encoder.** The "two encoders" are MIST (Goldman 2023) and the DiffMS encoder (Bohde 2025). Both are formula
transformers of the MIST family, trained with different recipes and weights, so this is not two architectures.
One encoder with shared weights processes all three views: (h_v, pi_v) = Phi(X_v) (Eq. 31), where pi_v in (0,1)^K
is the encoder's own fingerprint head.

**Evidence head (App. C.3).** h_v → Linear(256) → LayerNorm → SiLU, then two linear maps:
- evidence pre-activation l_v in R^K;
- reliability score q_v in R^K.

About 2.2M parameters (rebuttal). Evidence strength:

    kappa_{v,k} = kappa_min + min(softplus(l_{v,k}), kappa_max - kappa_min),  kappa_min = 1e-4, kappa_max = 300

Positive and negative evidence (Definition 1): r_{v,k} = kappa_{v,k} * pi_{v,k}, s_{v,k} = kappa_{v,k} * (1 - pi_{v,k}).

Per-view uncertainty mass and mean, with prior mean a_k and prior strength W = 2:

    u_{v,k} = W / (kappa_{v,k} + W)
    mu_{v,k} = (1 - u_{v,k}) * pi_{v,k} + u_{v,k} * a_k

a_k is the training-set frequency of bit k, clipped to [1e-4, 1 - 1e-4] (Eq. 34).

**Fusion (Sec. 4.2, Eqs. 2-6).**
- Weights: lambda_{v,k} = softmax over views of [ q_{v,k} + gamma * log stopgrad(max(1 - u_{v,k}, 1e-8)) ], with gamma = 1.
- Accumulation, interpolating between subjective-logic cumulative fusion and weighted averaging:

      r0_k = (1 - eta) * sum_v r_{v,k} + eta * sum_v lambda_{v,k} * r_{v,k}
      s0_k = (1 - eta) * sum_v s_{v,k} + eta * sum_v lambda_{v,k} * s_{v,k}

  eta is one global learned scalar, eta = 0.2 + 0.7 * sigmoid(xi), with xi initialised to 0.
- Disagreement over the 3 view pairs:

      chi_k = (2 / (|V|(|V|-1))) * sum_{v<v'} |mu_{v,k} - mu_{v',k}| * (1 - u_{v,k}) * (1 - u_{v',k})

- Discount: delta_k = exp(-tau * chi_k), with tau = softplus(zeta) and zeta initialised to 1. Then r_k = delta_k * r0_k
  and s_k = delta_k * s0_k. The discount preserves the r:s ratio and only shrinks total evidence.
- Posterior: alpha_k = r_k + W*a_k and beta_k = s_k + W*(1 - a_k). The prior is added once, after fusion. Then
  mu_k = alpha_k / (alpha_k + beta_k) and u_k = W / (r_k + s_k + W).

Propositions 1-2 (App. B.1-B.2): more disagreement means strictly less evidence, strictly higher u, and mu moving
toward a. As evidence goes to 0, mu goes to a.

**Losses (Sec. 4.3, App. C.5).** L = 1 * L_BCE + 1 * L_sim + 0.1 * L_rank.
- L_BCE = -(1/(|B|K)) sum_n sum_k [ w_k * y_nk * log mu_nk + (1 - y_nk) * log(1 - mu_nk) ].
  Positive-class weight w_k = min(sqrt((1 - a_k)/(a_k + 1e-8)), 20).
- Weighted Tanimoto: Tan(z, b; w) = w.(z*b) / max(w.(z + b - z*b), 1e-8).
  Per-spectrum error e_n = 1 - Tan(mu_n, y_n; 1), and L_sim = mean over the batch of e_n (soft Tanimoto).
- U_n = mean_k u_nk.
- L_rank = mean over pairs P = {(n, n') in batch : e_n > e_n' + 0.05} of max(0, 0.02 - U_n + U_n').
  This trains the spectrum-level uncertainty to rank like the error.

There are **no candidate negatives of any kind**: no in-batch contrast, no same-formula decoys. The training signal is the
truth fingerprint only.

**Candidate scoring (Sec. 4.3, App. B.3-B.4, C.6).** T_u(x) = Tan(mu, g(x); 1 - u), i.e. each bit is weighted by its
evidence share. The full score is R(x) = T_u(x) - lambda_V * sigma_B(x):
- sigma_B(x) is the standard deviation, over B draws rho^(l) ~ prod_k Beta(alpha_k, beta_k) shared by all
  candidates, of Tan(rho^(l), g(x); 1 - u).
- **B and lambda_V are not given anywhere** in the paper or rebuttal.
- Proposition 3 bounds Var <= (1/M^2) sum_k w_k^2 nu_k.

**Training (App. C.4, Table 5).**
- UncertFP starts from the baseline's best encoder checkpoint, or from the released 4096-bit weights, and trains up to
  300 more epochs. Learning rates are 1e-5 (encoder) and 1e-3 (head), Adam, weight decay 1e-7, **seed 1 only**, FP32
  on 4 GPUs.
- Batch size 128 / 256 / 128 for CANOPUS / MSG / SpectraVerse.
- Baselines train for up to 600 / 150 / 600 epochs at LR 7.7e-4 / 7.7e-4 / 3e-4. The MSG baselines use the
  MIST-FRIGID preset (commit 5e53752): warmup 10%, cosine decay, EMA 0.995.
- Checkpoint selection: baselines by validation fingerprint cosine; UncertFP by validation soft Tanimoto.
- Training and inference cost are not reported. Inference is three encoder passes per spectrum plus B Beta draws.

## Data

Table 3 sizes (spectra / formulae / structure IDs / train / val / test):

| Dataset | Spectra | Formulae | Structure IDs | Train | Val | Test |
|---|---|---|---|---|---|---|
| CANOPUS | 8,030 | 4,804 | 7,131 | 6,810 | 401 | 819 |
| MassSpecGym | 231,104 | 17,634 | 28,929 | 194,119 | 19,429 | 17,556 |
| SpectraVerse-positive | 331,834 | 20,680 | 36,789 | 264,864 | 33,686 | 33,284 |

Splits and provenance:
- **CANOPUS** is MIST's positive-ion set, split `canopus_hplus_100_0.tsv`.
  - The paper says its spectra come from GNPS. Our [jestr.md](jestr.md) records this set as NPLIB1, built partly
    from **NIST2020**. **Flag: NIST-containing; forbidden for us.**
  - It is the MIST InChIKey-disjoint split, not MCES.
- **MassSpecGym** uses the official `split.tsv` (MCES >= 10 split). Allowed for us.
- **SpectraVerse-positive** uses the `connectivity_strict.tsv` split. Our reading of the name is an
  InChIKey-connectivity-disjoint split, not MCES; the paper does not define it.
  - SpectraVerse aggregates GNPS, MoNA, MS-DIAL, **HMDB** and MSnLib ([spurious-evals.md](spurious-evals.md)). HMDB is
    now allowed for us (host ruling); flagged for information only.

Candidate sets (App. C.6):
- CANOPUS: PubChem same-formula structures, per the MIST protocol.
- SpectraVerse-positive: the same filtering, built by the authors. The CLM decoy sets of Spectraverse are not used.
- MassSpecGym: official formula ("bonus") candidate sets, at most 256 sharing the formula.

## Results

**Fingerprint prediction (Table 1; soft / binary Tanimoto; "released" = authors' public encoder weights).**

| Method | CANOPUS | MassSpecGym | SpectraVerse-pos |
|---|---|---|---|
| MIST-1024 → UncertFP | 0.28/0.35 → 0.39/0.48 | 0.21/0.26 → 0.33/0.45 | 0.24/0.19 → 0.38/0.31 |
| MIST-2048 → UncertFP | 0.31/0.37 → 0.45/0.50 | 0.22/0.31 → 0.36/0.43 | 0.23/0.20 → 0.35/0.37 |
| MIST-4096 → UncertFP | 0.34/0.43 → 0.48/0.52 | 0.24/0.35 → 0.38/0.49 | 0.27/0.32 → 0.39/0.43 |
| MIST-4096 released → UncertFP | 0.33/0.44 → 0.47/0.51 | 0.23/0.28 → 0.37/0.46 | – |
| DiffMS-1024 → UncertFP | 0.28/0.39 → 0.41/0.46 | 0.29/0.37 → 0.38/0.48 | 0.26/0.30 → 0.41/0.43 |
| DiffMS-2048 → UncertFP | 0.29/0.38 → 0.43/0.49 | 0.31/0.42 → 0.39/0.50 | 0.25/0.27 → 0.40/0.45 |
| DiffMS-4096 → UncertFP | 0.31/0.40 → 0.47/0.51 | 0.35/0.46 → 0.42/0.52 | 0.29/0.37 → 0.44/0.48 |
| DiffMS-4096 released → UncertFP | 0.33/0.45 → 0.47/0.53 | 0.33/0.44 → 0.41/0.53 | – |

**Formula-candidate retrieval, 4096-bit (App. D; Acc@1 / Acc@5 / Acc@20 / MRR).**

| Dataset | Encoder | Baseline | UncertFP |
|---|---|---|---|
| CANOPUS (Table 6) | MIST | 26.25 / 57.39 / 73.75 / 0.40 | 28.82 / 61.90 / 77.17 / 0.44 |
| CANOPUS (Table 6) | DiffMS | 25.89 / 55.31 / 75.09 / 0.39 | 28.21 / 58.24 / 76.80 / 0.42 |
| MassSpecGym (Table 7) | MIST | 28.00 / 43.00 / 60.41 / 0.35 | 38.37 / 57.12 / 68.21 / 0.45 |
| MassSpecGym (Table 7) | MIST released | 26.48 / 43.01 / 60.00 / 0.35 | 34.88 / 53.87 / 69.40 / 0.44 |
| MassSpecGym (Table 7) | DiffMS | 47.96 / 57.01 / 68.39 / 0.53 | 53.34 / 66.97 / 78.20 / 0.60 |
| MassSpecGym (Table 7) | DiffMS released | 47.28 / 56.91 / 68.20 / 0.52 | 52.59 / 66.21 / 78.27 / 0.59 |
| SpectraVerse-pos (Table 8) | MIST | 13.43 / 31.46 / 49.72 / 0.22 | 14.51 / 32.38 / 52.25 / 0.24 |
| SpectraVerse-pos (Table 8) | DiffMS | 12.42 / 31.37 / 50.44 / 0.21 | 13.34 / 32.86 / 52.03 / 0.23 |

The 1024 and 2048-bit rows follow the same pattern. Every Acc@k and MRR entry improves in all 22 pairs.

**Where the retrieval gain comes from (rebuttal to reviewer TnD6; Acc@1, 4096-bit, fingerprints held fixed per row).**

| Model | Score | CANOPUS | MSG | SpectraVerse |
|---|---|---|---|---|
| MIST baseline | cosine | 26.25 | 28.00 | 13.43 |
| UncertFP-MIST | cosine | 27.96 | 35.81 | 14.04 |
| UncertFP-MIST | soft Tanimoto | 27.84 | 35.89 | 14.01 |
| UncertFP-MIST | (1-u)-weighted Tanimoto | 28.69 | 38.14 | 14.45 |
| UncertFP-MIST | full (minus sigma penalty) | 28.82 | 38.37 | 14.51 |
| DiffMS baseline | cosine | 25.89 | 47.96 | 12.42 |
| UncertFP-DiffMS | cosine | 27.72 | 51.34 | 13.12 |
| UncertFP-DiffMS | full | 28.21 | 53.34 | 13.34 |

Most of the gain is the better fingerprint. Relative to soft Tanimoto on the same fingerprints, the (1-u) bit weighting adds 0.1-2.3 points of Acc@1 (DiffMS rows from the rebuttal: 27.59 → 28.08, 51.41 → 53.06, 13.18 → 13.29), and the
sigma penalty 0.05-0.3 points.

**Ablations (App. E-H; MassSpecGym 4096 shown, soft/binary, MIST | DiffMS).**
- Views (Table 14):

  | Setting | MIST | DiffMS |
  |---|---|---|
  | Baseline | 0.24/0.35 | 0.35/0.46 |
  | F only | 0.26/0.37 | 0.37/0.48 |
  | N only | 0.27/0.35 | 0.37/0.47 |
  | Delta only | 0.21/0.37 | 0.38/0.43 |
  | FN | 0.37/0.47 | 0.41/0.50 |
  | FDelta | 0.35/0.43 | 0.40/0.49 |
  | NDelta | 0.35/0.43 | 0.39/0.47 |
  | FNDelta | 0.38/0.49 | 0.42/0.52 |

  On CANOPUS-4096 (Table 2): F 0.36, FN 0.43 and FNDelta 0.48 for MIST.
- Fusion (Table 32):

  | Fusion | MIST | DiffMS |
  |---|---|---|
  | EqualAvg of view probabilities | 0.21/0.34 | 0.31/0.44 |
  | DetFusion (bitwise weights) | 0.29/0.46 | 0.40/0.50 |
  | UncertFP | 0.38/0.49 | 0.42/0.52 |

  EqualAvg falls below the F-only baseline in 15 of 18 configurations.
- Losses (Table 23):

  | Losses | MIST | DiffMS |
  |---|---|---|
  | B | 0.33/0.45 | 0.37/0.48 |
  | S | 0.35/0.43 | 0.38/0.48 |
  | BS | 0.37/0.48 | 0.41/0.51 |
  | BSR | 0.38/0.49 | 0.42/0.52 |

- Discount and eta (Table 41):

  | Setting | MIST | DiffMS |
  |---|---|---|
  | Neither (eta = 0.5, no discount) | 0.33/0.44 | 0.38/0.48 |
  | Discount only | 0.36/0.46 | 0.40/0.50 |
  | Learned eta only | 0.36/0.47 | 0.41/0.51 |
  | Both | 0.38/0.49 | 0.42/0.52 |

- Rebuttal, CANOPUS-4096 MIST, soft/binary:

  | Setting | MIST |
  |---|---|
  | Baseline + 300 more epochs | 0.33/0.41 (slightly worse than 0.34/0.43) |
  | Evidence head on F only | 0.36/0.45 |
  | Single encoder pass over concatenated F+N+Delta tokens ("Self-attention") | 0.41/0.48 |
  | UncertFP | 0.48/0.52 |

  Fusion alternatives (MIST | DiffMS):

  | Fusion | MIST | DiffMS |
  |---|---|---|
  | TMC | 0.42/0.49 | 0.38/0.46 |
  | ECML | 0.40/0.48 | 0.36/0.43 |
  | DBF | 0.44/0.50 | 0.45/0.49 |

  A per-bit eta changes nothing.

**Selective prediction (Sec. 5.3, Figs. 4-6).** Ranking spectra by mean u gives lower 1 - soft risk than ranking by
predictive entropy, and stays below the 95% random band at 25% and 50% coverage, in all 22 configurations.

Rebuttal additions (50% coverage, 4096-bit, risk for CANOPUS / MSG / SpectraVerse):

| Model | Ranking score | MIST | DiffMS |
|---|---|---|---|
| UncertFP | u | 0.43 / 0.52 / 0.51 | 0.44 / 0.48 / 0.47 |
| UncertFP | ConfidNet-style MLP on frozen features | 0.44 / 0.55 / 0.54 | 0.44 / 0.52 / 0.50 |
| UncertFP without L_rank | u | 0.45 / 0.57 / 0.55 | 0.46 / 0.53 / 0.51 |

Other rebuttal results:
- Bit ECE x100, MIST-4096 on CANOPUS / MSG / SpectraVerse: 0.88 / 1.04 / 0.82 for the baseline, 0.79 / 0.97 / 0.72
  for a 5-seed deep ensemble, 0.59 / 0.79 / 0.55 for UncertFP.
- Test-only perturbation of CANOPUS-4096 MIST (soft Tanimoto, mean u in brackets):

  | Perturbation | UncertFP soft (u) | Baseline soft |
  |---|---|---|
  | None | 0.48 (0.12) | 0.34 |
  | Drop 50% of peaks | 0.39 (0.23) | 0.29 |
  | Corrupt 50% of subformulae | 0.36 (0.29) | 0.24 |

**Comparison with the inverse SOTA.** The paper compares only against its own MIST and DiffMS encoders. JESTR, MVP,
FLARE and CSI:FingerID are not run. The MassSpecGym formula-track numbers above are **not comparable** with the
audited leaderboard (Wild Table 3, our [massspecgym-wild.md](massspecgym-wild.md)):

| Wild Table 3 row | HR@1 |
|---|---|
| MIST vMassSpecGym | 9.57 |
| JESTR | 11.82 |
| MVP | 13.96 |
| FLARE | 22.66 |
| MIST vFRIGID (ICEBERG-augmented) | 53.76 |
| MIST vDiffMS (greyed as irreproducible / leak-pattern) | 46.42 |

The caveats below explain why.

## Limitations and caveats

There is no limitations section. Author concessions are in the rebuttal: views that agree confidently on a wrong bit
cannot be detected (R5).

Our doubts:
- **The MassSpecGym baselines are inconsistent with the audit.**
  - The released DiffMS encoder gets 47.28 Acc@1 here. That matches Wild's greyed "MIST vDiffMS" checkpoint (46.42),
    which Wild could not reproduce and which shows a leakage pattern. The authors' own DiffMS-recipe retrains get
    47.5-48.8, i.e. the same regime.
  - Their MIST trained with the MIST-FRIGID preset gets 28.0 HR@1 at soft Tanimoto 0.24. Wild's unaugmented MIST has
    fingerprint Tanimoto 0.262 and HR@1 9.57 on the same candidate sets. Similar fingerprint quality with 3x the
    retrieval is unexplained.
  - Possible causes, none checked by the paper:
    - tie-breaking that inherits the PubChem candidate order, which alone gives 49.98 HR@1;
    - a different or older candidate file;
    - the MIST padding-mask bug in batched inference (Wild Sec. 6.1.1). The paper never mentions MassSpecGym v1.5 or
      the mask fix.
  - The **relative** gains over the same encoder on identical candidates are the paper's evidence. The absolute
    MassSpecGym levels should not be cited.
- **The SMILES-canonicalization shortcut** cannot act here, because candidates are scored by fingerprints computed
  from the parsed structure. The candidate-prior shortcut can act through ties and is not tested; there is no
  constant-spectrum control.
- The MassSpecGym models see **only the top 10 peaks**. Gains may partly reflect recovering information that this
  cap and MIST's single view leave unused. Whether they persist with all peaks on MassSpecGym is not shown, although
  CANOPUS and SpectraVerse use all peaks.
- UncertFP gets up to 300 extra epochs and a different checkpoint metric. The rebuttal control (baseline +300
  epochs, cosine selection) addresses this only on CANOPUS-4096. Single seed throughout, no CIs on retrieval, and the
  hyperparameters (kappa_max, W, eta bounds, L_Delta, lambda_V, B) have no stated selection procedure.
- The Delta view overlaps MIST's own pairwise-difference attention features. The gain of FNDelta over F alone is
  large, and the paper does not explain it mechanistically.
- No reproduction and no code. The extracted text is not certified; the numbers above were checked against page
  images for Tables 3 and 5 and taken from the extraction for the others.

## Answers to the brief's questions

- (a) **Loss and negatives.**
  - The loss is fingerprint-only: class-weighted BCE + soft Tanimoto + a spectrum-level margin ranking loss on
    uncertainty versus error. No InfoNCE, no listwise loss over candidates, no negatives (in-batch, same-formula,
    same-mass or hard-mined).
  - Serving candidates (same-formula PubChem isomers) therefore resemble nothing seen in training. The model only
    learns the truth's bits.
- (b) **What part of the spectrum is read.**
  - Only subformula-annotated peaks; top 10 by intensity on MassSpecGym, all valid peaks elsewhere.
  - sqrt intensity after base-peak normalization; no raw m/z.
  - Neutral losses relative to the precursor, and up to 128 pairwise differences ranked by sqrt(I_i I_j).
  - One spectrum: no multi-CE or multi-spectrum pooling.
- (c) **Conditioning.**
  - The precursor formula (assumed known) and the adduct type, as an appended token.
  - No instrument and no collision energy.
- (d) **Protocol.**
  - MassSpecGym formula track with official candidates, MCES split. No mass track.
  - Not audited against MassSpecGym in the Wild (Wild is not cited; v1.5 is not mentioned), and the absolute levels
    look inflated (above).
  - CANOPUS: InChIKey-disjoint split, NIST-containing. SpectraVerse: connectivity split, PubChem formula candidates,
    not the CLM decoys.
- (e) **Beats MIST/JESTR/MVP/FLARE?**
  - It beats its own MIST and DiffMS encoders on identical candidates in every configuration.
  - It is never compared with JESTR, MVP or FLARE, and its absolute MassSpecGym numbers cannot be placed on the
    audited leaderboard. Its best clean-looking evidence is CANOPUS 26.25 → 28.82 and SpectraVerse 13.43 → 14.51
    Acc@1 for MIST-4096.

## Relevance to CASMI

- **Evidence that one spectrum has more usable views than a peak list.** Adding neutral-loss and fragment-difference
  token sequences, run through the same encoder, is the largest single gain in this paper. The ablation ladder above
  shows FN and FNDelta far above F on every dataset, and a capacity-matched concatenated encoder captures part of it
  (0.41 versus 0.48).
  - For our inverse scorer, this argues for exposing N and Delta explicitly: losses relative to the precursor, and
    formula-annotated pair differences. Relying on attention to rediscover them is weaker.
  - It also argues against truncation. Their MassSpecGym models read 10 peaks; we read the first CE and about 68% of
    the sqrt-intensity weight.
  - The paper does not test whether these gains survive a model that already reads all peaks across all CEs.
    Extrapolation.
- **Bit-level evidence weighting at scoring time is a cheap reranker feature.**
  - Weighting candidate-fingerprint agreement by per-bit confidence (1 - u) gave +0.1 to +2.3 Acc@1 with fingerprints
    held fixed.
  - We could get the same with any per-bit confidence, e.g. a second head or MC-dropout variance, without the whole
    evidential machinery.
  - This targets our observation that not all evidence is informative. It does not address the near-isomer rivals,
    because bits that separate positional isomers are exactly the low-evidence ones that this weighting
    down-weights. Inference.
- **Spectrum-level uncertainty supervised by error ranking** is a usable confidence signal: lower selective risk
  than entropy, and better than a post-hoc MLP. For us it could gate how much the ranker trusts the inverse score
  versus the prior per query.
  - This is the prior-versus-evidence switch our near-isomer analysis needs. Note that u measures total evidence,
    not whether that evidence separates the specific candidates present.
- **What it does not do, which we need.**
  - No training against rivals. A fingerprint model's ceiling on same-formula near-isomers is set by how many
    discriminating bits it gets right. UncertFP improves overall bit recovery, but nothing in its objective
    concentrates on the bits that differ between the truth and its served rivals.
  - A listwise or contrastive objective over our generated near-isomers (see
    [retrieval-loss-tradeoff.md](retrieval-loss-tradeoff.md)) targets that directly. UncertFP's views and the (1-u)
    weighting would be complementary inputs to such a scorer, not a replacement for it.
- **Do not adopt the absolute numbers.** The MassSpecGym levels (MIST 28%, DiffMS 48% HR@1) are inconsistent with
  audited values, and CANOPUS contains NIST spectra. Treat the paper as evidence for relative effects only.
