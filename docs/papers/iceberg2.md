# ICEBERG 2025: Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry

| | |
|---|---|
| Authors, venue, year | Runzhong Wang, Mrunali Manjrekar, …, Samuel Goldman, Connor W. Coley. bioRxiv 10.1101/2025.05.28.656653 v1 (2025); PMC12154671 (preprint) |
| Links | DOI https://doi.org/10.1101/2025.05.28.656653 ; PMC https://pmc.ncbi.nlm.nih.gov/articles/PMC12154671/ ; code https://github.com/coleygroup/ms-pred |
| Full text | [full/iceberg2.md](full/iceberg2.md) |
| Task | forward prediction (molecule → MS/MS) used for candidate ranking; prospective case studies |
| Input → output | molecular graph + adduct (10 types, both polarities) + collision energy (eV) → fragment DAG with intensities at 26 hydrogen-shift / charge-retention-or-migration states per fragment |

## Claim in one paragraph

An upgraded ICEBERG (the two-stage fragment generator + Set Transformer intensity model of
[iceberg.md](iceberg.md)) adds collision-energy conditioning, negative mode, explicit charge-migration
outputs, a spectral-entropy training loss, and a contrastive finetuning stage that pushes the true structure's
predicted spectrum to be closer to the observed spectrum than three decoys (same-formula PubChem isomers and
single-step graph mutants), using Sinkhorn soft ranking. On NIST'20 Orbitrap HCD data, [M+H]+ top-1 retrieval
among PubChem isomers rises from 25.1% (95% CI 23.5-26.7%) to 40.0% (39.2-40.8%) on the random split and from
22.9% to 33.5% on the scaffold split (Results, Fig. 2a-b); about 92% of correct structures are in the top 10
(Abstract). The ablation (Extended Data Table 1) attributes most of the gain to the entropy loss and charge
migration; contrastive finetuning adds little at top-1. Case studies identify several unknowns (verified
with authentic standards) by ranking all PubChem isomers of a SIRIUS-derived formula.

## Method

Generate (Methods, "ICEBERG-Generate"; Extended Data Fig. 1a): unchanged in spirit from v1. It removes atoms
autoregressively, with up to 3 atom-breaking steps and at most 6 bond breakages. Fragments are ranked by
cumulative probability and the top 100 go to Score. DAG labels come from MAGMa: fragments are matched to peaks
(Orbitrap, 5 ppm) allowing ±6 H shifts and both charge-retention and charge-migration forms, and a minimal
spanning tree serves as the label. Training: lr 0.000996, decay 0.7214 per 5,000 steps, dropout 0.2,
16 epochs, 6.2 h on one A5000. Then 3.0 GPU h to predict DAGs for the training set.

Score (Methods "ICEBERG-Score", "Intensity prediction with charge migration"): GNN embeddings of fragments
and root plus instrument parameters feed a Set Transformer. Each fragment gets 13 x 2 = 26 outputs: ±1 H
shift per bond-breaking step (max 6 → 13 states) times two "base" m/z values. These are charge retention
(CRF, [M−B+A]+, adduct kept) and charge migration (CMF, [M−B]+, adduct detached). v1 handled CMF for [M+H]+
only implicitly via H shifts; Na+ and [M−H2O+H]+ adducts need it explicitly.

Collision energy (Methods): CE in eV is encoded with a 64-d sinusoidal positional embedding (32 sin, 32 cos,
base 10,000) and concatenated into both Generate and Score inputs. NCE is converted to eV as
  CE(eV) = NCE * precursor_mz / 500 (Methods Eq. 1).
Spectra are no longer merged across CEs; each (molecule, adduct, CE) is a training example.

Adducts / polarity (Methods): one-hot adduct plus multi-hot chemistry flags (polarity, alkali metal, proton
gain/loss, halogen, loss of H2O or CO2, gain of NH3).

Entropy loss (Methods Eq. 2), replacing v1's cosine loss, with a_m, b_m the normalized intensities at m/z m:
  entropy_loss = (1 / log 4) * sum_m [ a_m * log(2 a_m / (a_m + b_m)) + b_m * log(2 b_m / (a_m + b_m)) ]
This is a Jensen-Shannon-type divergence scaled to [0, 1]. Rationale: it emphasizes low-intensity peaks and
treats intensity prediction like classification. Score training: lr 0.000736, decay 0.825, dropout 0.1,
21 epochs, 9.2 h.

Contrastive finetuning (Methods "Contrastive finetuning", Eq. 3-4; bracketing checked against the PMC MathML):
- Negatives: 50% PubChem structures with the same formula and 50% single-step graph mutations of the true
  molecule. 10 decoys per training sample are pre-generated. Running Generate on them costs 28.1 GPU h.
- Each step scores 1 positive + 3 negatives. Let d_i be the entropy distance (Eq. 2) between the predicted
  spectrum of structure i and the observed spectrum (d_1 = positive). Form the 4x4 matrix D with
  D_ij = d_i − d_j (Eq. 3). Apply Sinkhorn normalisation to −D at temperature tau = 0.05 to get a soft
  doubly-stochastic matrix D_bar. Its top-left entry d_bar_1 in [0, 1] is large when d_1 is the smallest
  distance by a margin.
- Loss (Eq. 4): contrastive_loss = entropy_loss + w * ReLU( −log(d_bar_1 + delta) ), with w = 1 and
  delta = 0.5. The ranking term is a saturating hinge: it is zero once d_bar_1 ≥ 0.5, so it stops pushing
  after the positive is clearly ranked first. The entropy (fit) loss is always kept.
- Finetune: lr 0.0005, decay 0.825, dropout 0.1, 10 epochs, 7.9 h on two A5000s. Only Score is finetuned.

Ranking (Methods "Spectral similarity metric"): candidates are ranked by spectral entropy similarity. In the
case studies the precursor peak is masked and the spectrum renormalized; experimental spectra are denoised and
square-rooted, and only the top 20 peaks are kept. Stepped-CE acquisitions are simulated by predicting at
each energy and summing peaks equal to the 4th decimal. Multi-CE data (5 NCEs) are scored by averaging
similarity over energies.

## Data

- Training/eval: NIST'20 Orbitrap HCD only (FORBIDDEN for us), both polarities, 10 adducts. Filtered to
  C,H,N,O,S,P,F,Cl,Br,I,Si,B,Se,Fe,Co,As,Na,K and < 1,500 Da. 530,640 spectra / 25,541 molecules / 49,164
  molecule-adduct pairs; ESI+ 24,403 molecules, 391,288 spectra; ESI− 10,959 molecules, 139,352 spectra
  (Extended Data Table 2). This is 15x the spectra of v1.
- Split: 8:1:1. "Random" = InChIKeys randomly assigned. "Scaffold" = same scaffold kept in one set. They
  re-use the v1/SCARF positive-mode splits and extend them for negative-only structures (Dataset processing).
- Candidates: PubChem snapshot of January 2024 (116,124,942 SMILES), deduplicated by InChIKey including
  stereo, no salts or disconnected structures (Methods "PubChem candidates generation"). The benchmark
  retrieval uses "a set of candidate isomers from PubChem" (Results). The number of candidates per query
  and the decoy selection rule are deferred to Supplementary S2, which is not in our full text. I could not
  retrieve the supplement (PMC serves it behind a JS challenge). v1 used ≤ 50 same-formula, highest-Tanimoto
  isomers on the same split, but whether v2 keeps the 50 cap is NOT confirmed here.
- No HMDB, NPAtlas or NPASS training use. HMDB is only mentioned as a possible candidate source.

## Results

Main benchmark, NIST'20, [M+H]+, top-1 retrieval among PubChem isomers (Results text; Fig. 2a-b):

| Setting | ICEBERG (Goldman et al. 2024, v1) | ICEBERG (this work) |
|---|---|---|
| Random split | 25.1% (95% CI 23.5-26.7%) | 40.0% (95% CI 39.2-40.8%) |
| Scaffold split | 22.9% (95% CI 22.5-23.3%) | 33.5% (95% CI 33.0-34.0%) |

Top-10 ≈ 92% on [M+H]+ (Abstract; split not stated there, presumably random). Baseline comparisons (CFM-ID,
MetFrag, MassFormer, SCARF, etc.) and all-adduct results are in Fig. 2 and Extended Data Fig. 2. They are
figure only and not transcribed, apart from the text's statement that ICEBERG is best throughout.

Ablation, Extended Data Table 1. NIST'20 random split, retrieval accuracy averaged over all positive and
negative adducts, training seed 1, cumulative additions top to bottom:

| Top-k accuracy | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-6 | Top-7 | Top-8 | Top-9 | Top-10 |
|---|---|---|---|---|---|---|---|---|---|---|
| ICEBERG (Goldman'24) | 0.203 | 0.383 | 0.492 | 0.565 | 0.617 | 0.658 | 0.693 | 0.722 | 0.745 | 0.765 |
| + collision energy | 0.214 | 0.411 | 0.537 | 0.610 | 0.662 | 0.704 | 0.739 | 0.767 | 0.791 | 0.809 |
| + entropy loss | 0.288 | 0.483 | 0.593 | 0.669 | 0.718 | 0.756 | 0.784 | 0.808 | 0.827 | 0.844 |
| + contrastive finetune | 0.294 | 0.498 | 0.611 | 0.680 | 0.729 | 0.757 | 0.785 | 0.806 | 0.826 | 0.842 |
| + x2 batch size | 0.307 | 0.503 | 0.612 | 0.677 | 0.728 | 0.762 | 0.791 | 0.809 | 0.826 | 0.844 |
| + charge migration | 0.335 | 0.543 | 0.658 | 0.730 | 0.774 | 0.811 | 0.842 | 0.865 | 0.880 | 0.892 |

Reading: the entropy loss is the largest step (+7.4 pts top-1). Charge migration adds +2.8. Contrastive
finetuning adds +0.6 top-1 and +1.5 top-2, with top-6 to top-10 flat or slightly down. CE adds +1.1 top-1 but
+4.4 top-10. These are single-seed, order-dependent increments, so effects of about 1 pt are within plausible
noise (the main-text CIs are about ±0.8 pt).

Case studies (Results; all confirmed by RT + MS/MS against an authentic standard). The candidates are all
PubChem isomers of the inferred formula, so these are formula-known, full-isomer-set settings:

| Unknown | Formula (source) | # PubChem candidates | ICEBERG rank of truth |
|---|---|---|---|
| hercynine (PTSD cohort, 198.1238 m/z) | C9H15N3O2 (SIRIUS) | 8,413 | 1 |
| LPC 19:0 (538.3873 m/z) | C27H56NO7P (SIRIUS) | 55 | 2 (chosen over #1 by class knowledge) |
| GABA-Arg (TBM cohort, 260.1717 m/z) | C10H21N5O3 (manual) | 61 | 1 |
| carbendazim (thiophanate methyl degradant, 192.0766 m/z) | written "C_9N_9N_3O_2" in the source, i.e. C9H9N3O2 | 4,790 | 1 |

Other demonstrations: 8 isobaric C-N coupling products from 4 isobaric anilines assigned to 8 LC features by
linear assignment on pairwise entropy similarities. Co-eluting 20c/20d were separated by a predicted
diagnostic fragment at 183.1043 m/z. For W. somnifera withanolide intermediates, an ICEBERG-based ModiFinder
variant proposes 3-8 candidate modification sites per step, always containing the true site ("perfect
recall"), n = 6 steps.

## Limitations and caveats

- Trained and benchmarked only on NIST'20 Orbitrap HCD. QTOF is not covered. All numbers are in-library
  (NIST) and not natural-product focused.
- The candidate-set size and decoy rule for the benchmark are not in the main text (Supplementary S2).
  Retrieval numbers cannot be compared with MassSpecGym's ≤256 candidates without it.
- Three "top-1" figures for different settings are easy to conflate: 0.203 → 0.335 (all adducts, seed 1,
  ablation), 25.1% → 40.0% ([M+H]+, random, 3 seeds), 22.9% → 33.5% ([M+H]+, scaffold). The 0.335 ablation
  endpoint and 33.5% scaffold number coincide numerically but are different settings. The v1 baseline here
  (25.1%) also differs from v1's own paper (NIST20 top-1 0.189; [iceberg.md](iceberg.md) SI Table 4) because
  the data (CE-resolved, more adducts) and possibly the scoring differ.
- The contrastive finetune effect is small and unreplicated (one seed). Its negatives are 50% graph mutants,
  but there is no breakdown of accuracy against mutant-type versus database-type decoys.
- Case studies are selected successes, with no denominator of attempted unknowns. LPC 19:0 was ranked 2nd and
  picked using biological prior knowledge.
- Authors concede (Discussion): ±6 H shifts cover most known rearrangements but are not a general solution. A
  confidence estimator is missing.
- Full-text glitch fixed: Eq. 2-4 had lost their bracketing in conversion; corrected in
  [full/iceberg2.md](full/iceberg2.md) from the PMC MathML.

## Code-verified details (coleygroup/ms-pred e2fc3a9, read 2026-11-19)

From `configs/iceberg/*.yaml` and `src/ms_pred/iceberg/inten_model.py`; code may postdate the paper's runs.
- **Fragment-set attention is present everywhere.** `frag-set-layers: 3` in every Score config; GGNN 4 layers,
  hidden 256. Generate keeps `max-nodes: 100`.
- **Loss differs by dataset.** `loss-fn: entropy` only in the NIST20 configs; the MassSpecGym (msg_all,
  msg_simulation) and NIST23 configs use `cosine`. The entropy-loss ablation (+7.4 top-1) is therefore NIST-only
  and was not adopted as the MassSpecGym default.
- **Contrastive finetuning.** `num-decoys 3`, re-sampled from 10 pre-generated decoys on every item (val
  included); PubChem decoys are uniform with replacement, not similarity-ranked. The ranking distance is
  hard-coded to entropy whatever the fit loss (`inten_model.py:754`; corrected 2026-11-19), the Sinkhorn input is
  |d_i − sorted d_j|, and the offset is 0.5: contr = relu(−log(top1_prob + 0.5)). MassSpecGym configs support
  [M+H]+ and [M+Na]+.
- **MAGMa tolerance in code** is 20 ppm on 50 peaks (`data_scripts/dag/run_magma.sh`), not the 5 ppm above. H shifts
  at inference are bounded by the summed broken bond order. Full audit:
  [ms-pred-code-2026-11](ms-pred-code-2026-11.md).

## Relevance to CASMI

What they do that we do not:
- Ranking-aware finetuning with structure-near negatives. This is the closest published analogue to our open
  problem: their negatives are 50% single-step graph mutations, which resemble our attach/detach/redox/move
  generated near-isomers. We have never trained the forward model against generated structures. Their form is
  fit loss + w * ReLU(−log(soft-rank-1 prob + 0.5)). That is a saturating ranking term added on top of the
  fit loss, not a replacement. Our "joint-rank-mined" head replaced or competed with the likelihood on a
  shared head, and its gradients opposed the likelihood (cosine −0.95 to −0.995). A hinge that switches off
  once the truth leads by a margin could limit that conflict to violated examples. This is a hypothesis; their
  own gain from it is only +0.6 pt top-1 on NIST.
- Entropy (JS-type) spectrum loss. This was their biggest single gain over cosine. Our objective is a
  sqrt-weighted peak-density likelihood, which already rewards placing mass on observed peaks. Its weak
  point is mass predicted on absent peaks, which is penalized only implicitly through normalization.
  JS-type divergence penalizes both directions symmetrically. Their evidence is cosine → entropy, not
  likelihood → entropy, so the transfer to us is uncertain.
- Charge migration: explicit CRF/CMF output pairs. We already have a proton/deprotonation versus adduct-carrier
  axis in the ion vocabulary, so this is likely mostly covered. Check that Na+/K+ precursors can emit protonated
  fragments in our vocabulary.
- Collision energy: continuous eV embedding with NCE → eV conversion (CE = NCE * precursor_mz / 500), and
  per-energy prediction summed for stepped CE. We condition on CE summaries. Their +1.1 top-1 / +4.4 top-10
  from CE suggests CE-resolved prediction matters more for deep ranks than for top-1.
- Ranking similarity at inference: entropy similarity with the precursor peak masked, top-20 peaks. We rank by
  likelihood fused in LambdaRank.

What it predicts for us (extrapolation): the gains from entropy loss and charge migration came on NIST small
molecules with database-isomer candidates. Our failure mode is intensity on shared peaks among scaffold-sharing
NP near-isomers, which is exactly what a ranking term on hard negatives targets. Their small contrastive gain is
weak evidence either way, because NIST database isomers are probably easier than our generated rivals.

Concrete, testable recommendations (in order of cost):
1. Inference-only features (no retraining): render fwd-v2's predicted ion distribution as a spectrum. Add (a)
   entropy similarity with precursor masked and top-20 observed peaks, and (b) fwd_ll recomputed with the
   precursor peak excluded, as LambdaRank features. Evaluate MRR@25 and forward top-1 on the generated-only
   same-formula shortlist (baseline 0.195).
2. Contrastive finetune of fwd-v2 ion head only. Use the likelihood + w * ReLU(−log(d_bar_1 + 0.5))
   (Sinkhorn over 1 truth + 3 negatives, tau = 0.05), with d_i = −spec_ll_i or an entropy distance. Draw
   negatives as 50% our generator's single-edit near-isomers of the training molecule and 50% same-formula
   database isomers from permitted sources. Monitor validation likelihood and shortlist ranking separately,
   since likelihood does not select for ranking in our data. Kill criterion: no gain on generated-only top-1
   with the full pipeline held fixed.
3. Do not use the released ICEBERG weights: they are NIST'20-trained.
