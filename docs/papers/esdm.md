# ESDM: Efficient Spectrum-Conditioned Molecular Diffusion Models for Molecular Structure Elucidation

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 submission under double-blind review (OpenReview forum tAarud9irD, submitted Sep 2026) |
| Links | https://openreview.net/forum?id=tAarud9irD ; "Our code is available at GitHub" (no link in the anonymised PDF). No arXiv version found (checked 2026-11-19) |
| Full text | [full/esdm.md](full/esdm.md) (PDF, 15 pages, read in full; reading-list `2026-anonymous-esdm-efficient-spectrum-diffusion.pdf`) |
| Task | de novo generation: inference-time acceleration of DiffMS (fewer reverse-diffusion steps + edge-logit correction) |
| Input → output | MS/MS spectrum + formula (DiffMS setting: formula fixes heavy atoms) → DiffMS graph diffusion with a shortened, non-uniform timestep schedule → sampled molecular graphs ranked by frequency |

## Claim in one paragraph

ESDM keeps DiffMS's trained encoder and GraphTransformer denoiser and changes only sampling. It jumps between
non-adjacent timesteps using the closed-form discrete transition Q_{t|s} = alpha_{t|s} I + (1 - alpha_{t|s}) K,
with a quadratic schedule that spends more steps late. It adds a "Sampling Corrector" on predicted edge logits:
temperature scaling, an additive edge-prior bias, logit clipping, applied only below a timestep threshold. On
NPLIB1, 150 samples x 100 quadratic steps reach top-1 7.596% against a reproduced DiffMS 7.098% (100 samples x 500
steps), in 25 h instead of 61.5 h (Table 1). On MassSpecGym, 150 samples x 120 steps give 2.019% against 1.703% in
129.5 h instead of 347.9 h. This is an engineering result about DiffMS's cost; it does not move accuracy beyond
DiffMS-class levels (FRIGID is 25.03% / 18.29%).

## Method

- Base model: official DiffMS framework, "keeping the original GraphTransformer denoiser and training strategy
  unchanged" (Sec. 4.1). An optional Conditional Timestep Tuner (CTT) is trained jointly with the denoising loss
  (L = L_diff + L_tuner) to predict spectrum-conditioned timestep positions; whether the main results use the CTT
  or only the fixed quadratic schedule is not clear (the "TT" rows in Table 2 are MSG only; the text says the
  quadratic schedule is the default).
- Sampling Acceleration (Sec. 3.3): K of T = 500 steps, K about T/8 to T/5. Quadratic schedule u_i = i/K,
  t_i = T (1 - u_i^2). Jump transitions via alpha_{t|s} = alpha_bar_t / alpha_bar_s and
  Q_{t|s} = alpha_{t|s} I + (1 - alpha_{t|s}) K (K = categorical noise prior). Theoretical speed-up T/K.
- Sampling Corrector (Sec. 3.4): E_logits <- E_logits / tau; + lambda P_edge (edge prior); clip to [-c, c];
  applied only for t < t_corr and every n steps. Tuned by Gaussian-process Bayesian optimisation over 20 trials "on
  the CANOPUS dataset ... in test-only mode with 10 generated molecular samples per spectrum", objective Top-1 + 5 x
  Tanimoto (App. A.1). Best: tau = 1.18, lambda = 0.098, c = 20.52, t_corr = 0.10. The wording indicates the
  hyperparameters were tuned on the NPLIB1 test split.
- Ranking: candidates by occurrence frequency over samples (App. A.2), as in DiffMS.
- Hardware: one RTX 2080 Ti (NPLIB1), four RTX 2080 Ti (MassSpecGym).

## Data

- NPLIB1 (canopus_train_export_v2 from DiffMS's Zenodo) and MassSpecGym (msg_preprocessed from DiffMS's Zenodo).
  Inherits DiffMS's training data and the DiffMS decoder pretraining corpus (2.8M structures including HMDB,
  DSSTox, COCONUT, MOSES) and DiffMS's MIST encoder. The DiffMS-released MassSpecGym encoder is the checkpoint
  MassSpecGym-in-the-Wild flags; here the reproduced DiffMS gets 1.703% on MSG, close to DiffMS's published 2.30%,
  not the 20% the flagged encoder gives CoRe-Gen, so the effect of that checkpoint on these numbers is unclear.
- NPLIB1 provenance is disputed (possible NIST spectra; see cluster_denovo.md). No direct NIST use stated.

## Results

Table 1 (* = reproduced by the authors; other baselines copied; "Sample/Step" = samples per spectrum / steps; q(N) =
quadratic schedule with N steps; formula as in DiffMS):

| Dataset | Model | Top-1 Acc | Top-1 Tanimoto | Top-10 Acc | Top-10 Tanimoto | Time | Sample/Step |
|---|---|---|---|---|---|---|---|
| NPLIB1 | Spec2Mol | 0.00% | 0.12 | 0.00% | 0.16 | - | - |
| NPLIB1 | MADGEN | 2.10% | 0.22 | 2.39% | 0.27 | - | - |
| NPLIB1 | MIST + Neuraldecipher | 2.32% | 0.35 | 6.11% | 0.43 | - | - |
| NPLIB1 | MIST + MSNovelist | 5.40% | 0.34 | 11.04% | 0.44 | - | - |
| NPLIB1 | DiffMS* | 7.098% | 0.324 | 13.574% | 0.430 | 61h 30m 39s | 100/500 |
| NPLIB1 | ESDM | 5.600% | 0.318 | 12.204% | 0.420 | 14h 10m 21s | 100/500→q(80) |
| NPLIB1 | ESDM | 6.475% | 0.320 | 15.442% | 0.435 | 16h 17m 28s | 120/500→q(80) |
| NPLIB1 | ESDM | 7.596% | 0.326 | 14.944% | 0.435 | 25h 17m 03s | 150/500→q(100) |
| MSG | SMILES Transformer | 0.00% | 0.03 | 0.00% | 0.10 | - | - |
| MSG | MIST + MSNovelist | 0.00% | 0.06 | 0.00% | 0.15 | - | - |
| MSG | SELFIES Transformer | 0.00% | 0.08 | 0.00% | 0.13 | - | - |
| MSG | Spec2Mol | 0.00% | 0.12 | 0.00% | 0.16 | - | - |
| MSG | MIST + Neuraldecipher | 0.00% | 0.14 | 0.00% | 0.16 | - | - |
| MSG | MADGEN | 1.31% | 0.20 | 1.54% | 0.26 | - | - |
| MSG | DiffMS* | 1.703% | 0.232 | 3.716% | 0.331 | 347h 51m 3s | 100/500 |
| MSG | ESDM | 2.019% | 0.286 | 4.176% | 0.349 | 129h 30m 23s | 150/500→q(120) |

Table 2 (ablations; Top-1 Acc / Top-1 Tanimoto; c(N) = cosine schedule; C = corrector on):

| Dataset | Variant | Top-1 Acc / Tan | Time | Sample/Step | Corrector |
|---|---|---|---|---|---|
| NPLIB1 | fs100 uniform | 5.230% / 0.306 | 14h 14m 40s | 100/u(80) | no |
| NPLIB1 | fs100 quadratic | 5.604% / 0.318 | 14h 10m 21s | 100/q(80) | no |
| NPLIB1 | fs120 quadratic C | 6.475% / 0.320 | 16h 17m 28s | 120/q(80) | yes |
| NPLIB1 | fs150 quadratic C | 7.596% / 0.326 | 25h 17m 03s | 150/q(100) | yes |
| NPLIB1 | fs10 quadratic C | 3.860% / 0.272 | 2h 5m 12s | 10/q(80) | yes |
| NPLIB1 | fs10 quadratic | 2.739% / 0.261 | 1h 59m 15s | 10/q(80) | no |
| NPLIB1 | fs10 cosine C | 3.486% / 0.266 | 2h 15m 17s | 10/c(80) | yes |
| MSG | msg fs10 TT C | 0.293% / 0.190 | 31h 08m 10s | 10/q(80) | yes |
| MSG | msg fs10 TT | 0.280% / 0.189 | 30h 32m 04s | 10/q(80) | no |
| MSG | msg fs10 C | 0.298% / 0.192 | 122h 49m 39s | 10/u(500) | yes |
| MSG | msg fs10 org | 0.295% / 0.197 | 121h 04m 27s | 10/u(500) | no |

## Limitations and caveats

- The headline accuracy gains are not compute- or sample-matched: ESDM's best rows draw 150 samples against
  DiffMS's 100. At equal samples (100/q(80)), ESDM is below DiffMS (5.600% vs 7.098% NPLIB1).
- Corrector hyperparameters were tuned by Bayesian optimisation on the CANOPUS test split ("test-only mode").
- Single runs; differences of 0.3-0.5 points on 803 NPLIB1 spectra are a handful of queries.
- Absolute times are on 2080 Ti GPUs and include DiffMS's overheads; per-spectrum time is about 113 s
  (NPLIB1, 150 samples) and about 27 s (MSG, 17k spectra), still far slower than FRIGID-base or MS-GPT.
- No out-of-distribution, novelty-stratified or natural-product analysis beyond NPLIB1.

## Relevance to CASMI

- **Hardest honest split.** MassSpecGym MCES split: 2.019% top-1, 4.176% top-10 (150 samples). DiffMS-class.
- **Leakage / oracle.** Formula given (heavy-atom count fixed by DiffMS's design). Inherits whatever DiffMS's
  encoder and pretraining corpus carry; test-split hyperparameter tuning on NPLIB1.
- **Does it address our losses?** No. It is a sampler speed-up for a weak generator; it neither reaches unlisted
  truths at a useful rate nor improves verification.
- **Reach vs verification.** Not addressed; ranking is sample frequency.
- **What we could take.** Only the generic point that discrete-diffusion samplers can skip steps with the closed-form
  Q_{t|s} and a late-heavy schedule at modest accuracy cost; relevant only if we ever serve a discrete diffusion
  writer under the T4 budget.
