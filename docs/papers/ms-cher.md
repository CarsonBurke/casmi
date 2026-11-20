# MS-CHER: Cost-Aware Hierarchical Evidence Routing for Molecular Retrieval from Mass Spectra

| | |
|---|---|
| Authors, venue, year | Shanjie Ma, Jing Wang, Jianhua Li, Yi Guo, Bin Ji (East China University of Science and Technology), Shiliang Li (East China Normal University). ICLR 2027 submission 31108, **withdrawn** (forum: submitted 17 Sept 2026, modified 11 Nov 2026). The PDF is still the anonymous submission; the names come from the withdrawn forum page. Licence CC BY 4.0. |
| Links | OpenReview https://openreview.net/forum?id=jbM66K0TYe (PDF https://openreview.net/pdf?id=jbM66K0TYe). No code released ("released resources will include...", Reproducibility statement). |
| Full text | [full/ms-cher.md](full/ms-cher.md) (PDF text layer, not certified; equations below were transcribed from the page images) |
| Task | inverse retrieval: two-stage reranking (global contrastive retriever + fragment/peak-substructure evidence rerankers + learned routers) |
| Input → output | MS/MS spectrum + protocol candidate set (MassSpecGym mass or formula candidates) → ranked candidates |

## Claim in one paragraph

Stage-1 is a bi-encoder: the spectrum side is a pretrained DreaMS embedding plus a 1-Da binned spectrum. The molecule side is a graph encoder pretrained with a JEPA-style objective that predicts a masked substructure (branch or ring system) from its context. Stage-1 is trained with a listwise softmax over the benchmark's candidate list and a margin on the 16 hardest candidates. Stage-2 adds two "experts": LOCAL (an optimal-transport soft assignment between peaks and molecular regions) and FRAG (fragments from up to two acyclic single-bond cleavages, matched to peaks and neutral losses at 0.02 Da / 20 ppm and scored by a learned path pooler). Two small routers choose how deep into the Stage-1 list to rerank and which experts to run. The authors present routing as the contribution. On MassSpecGym the full system reaches Hit@1 30.88 (mass) and 23.47 (formula), against 17.92 / 14.67 for Stage-1 alone (Tables 1, 3). Routing cuts expert runtime by 79-82% at about equal accuracy (Table 4, Fig. 4). Almost all of the gain comes from FRAG: Stage-1 + FRAG over all candidates gives 29.55 / 23.12, and LOCAL adds about 1 point (Table 13). The paper's own appendix therefore reads more usefully as follows: a simple enumerated fragment matcher, with a learned scorer and trained listwise over the benchmark candidates, adds +8.5 Hit@1 on same-formula candidates on top of a contrastive retriever. The routing is a cost optimisation of an already cheap step.

## Method

### Molecular encoder pretraining (Sec. 3.2, App. A.1)
- **Target sampling.** Per molecule and per epoch, one connected target region T is chosen by priority (Table 5):
  1. a single-attachment non-core branch relative to the Murcko scaffold;
  2. otherwise a merged ring system;
  3. otherwise a random connected 2-6 atom BFS region;
  4. otherwise the regional loss is skipped.

  The context graph is C = G[V \ T]. Without a valid scaffold, a compact graph-centre region stands in for the core.
- **Prediction.** An online encoder f_theta encodes C. An EMA target encoder f_theta_bar encodes the full G. The predictor is z_T_hat = g_psi(z_C, z_A, z_dE, e_T), built from the context summary, the attachment-atom representation, the cut-bond representation and a target-type embedding. The target is z_T = stopgrad(MeanPool(f_theta_bar(G)[T])). L_target = 1 - cos(z_T_hat, z_T).
- **Full loss** (Eq. 20, Table 6 weights):

  L_pre = L_target + 0.20 L_global + 0.25 L_atom + 0.25 L_bond + 0.05 L_var + 0.01 L_cov

  - L_global predicts the EMA representation pooled over the whole molecule.
  - L_atom and L_bond are cross-entropy reconstruction of 15% masked atoms and bonds.
  - L_var and L_cov are VICReg-style variance and covariance terms on batch-level global predictions.
- **Data and architecture.** Pretraining uses "the filtered molecule set from MassSpecGym v1.5". The filter is not described: whether test analogues are excluded at MCES/Tanimoto level, or only by exact match, is not stated. The encoder architecture (GNN type, depth, width) is not given anywhere in the paper.
- **After pretraining.** The frozen EMA encoder gives atom states H_i.
  - Molecule vector: m_i = MeanPool(H_i).
  - Region tokens: u_{i,v} = L2norm(MeanPool(H_i[R_{i,v}])) (Eq. 4).
- **Ablation** (Table 14, Stage-1 only, MSG mass): the pretrained encoder gives Hit@1 17.92, the same encoder without pretraining 10.70, ChemBERTa-77M-MLM 12.22 and MoLFormer 16.42 (MoLFormer has the best Hit@20, 65.99). Reviewers note that the individual pretraining terms were never ablated.

### Stage-1 global retrieval (Sec. 3.3, App. A.2)
- **Spectrum side.**
  - d_q is a pretrained DreaMS embedding. Which DreaMS checkpoint is used (original GeMS-pretrained, or the v1.5 "data-safe" one) is not stated.
  - b_q is a 1-Da binned spectrum. The intensity transform, m/z range and peak cap are not stated.
  - h_q = L2norm(T_D(d_q) + tanh(alpha) T_B(b_q)), with a learned scalar alpha.
- **Molecule side.** h_i = L2norm(T_M(m_i)).
- **Score.** s_i^G = eta * h_q . h_i, with a learned logit scale eta (Eqs. 5-6).
- **Loss** (Eq. 21):
  - L_list = -log [ exp(s_i*) / sum_{j in C_q} exp(s_j) ], a softmax over the query's full protocol candidate list (about 253 mass / 212 formula candidates on MSG).
  - L_margin = (1/|H_q|) sum_{j in H_q} max(0, m - s_i* + s_j), where H_q is the 16 highest-scoring negatives and m = 0.1.
  - L_G = L_list + 0.2 L_margin.
- **Optimisation.** lr 3e-4, batch 256, at most 20,000 steps (Table 7).

### LOCAL: peak-region optimal transport (Sec. 3.4, App. A.2)
- **Regions.** A deterministic dictionary of overlapping regions: the whole molecule, the core, boundary anchors, non-core branches, ring components and single-atom fallbacks. Regions are kept in priority order up to a capacity, which is not given.
- **Peaks.** Peak tokens p'_{q,u} are "projected representations of peak u". The peak encoder, the peak count and the intensity handling are not described.
- **Matching.**
  - Affinity: A_{i,uv} = p'_{q,u} . u'_{i,v} (Eq. 13). Dustbin row and column are added, as in SuperGlue.
  - Transport plan: P_i = Sinkhorn_eps(A~_i; mu_q, nu_i), with peak and region marginals mu_q and nu_i (Eq. 14). The marginals are not specified; it is unclear whether mu_q is intensity-weighted.
- **Score.**
  - The score is s_i^L = (w_L . t(P_i, A~_i) + b_L) / tau_L (Eq. 15).
  - t is four statistics: matched affinity, matched assignment mass, unmatched peak mass and unmatched region mass.
  - The final readout is therefore a 4-feature linear model.
- **Loss** (Eq. 22): L_L = 0.5 [CE(S, I) + CE(S^T, I)] + 0.5 L_list^L. This combines in-batch bidirectional InfoNCE over the batch spectrum-molecule score matrix with a listwise CE over the query's candidates.
- **Optimisation.** lr 2e-4, batch 8, 1,500 steps.

### FRAG: fragmentation-path matching (Sec. 3.4, App. A.2)
- **Path enumeration.** Paths are at most two successive bond cleavages.
  - Eligible bonds are non-aromatic single bonds outside rings, and each cut must split the current graph into exactly two components. No ring cleavage is allowed.
  - Both components of the first cut are first-step fragments. A second cut inside each gives descendant fragments.
  - Bonds involving heteroatoms or terminal substituents get priority, "followed by stable structural tie-breaking". This implies a cap on the number of paths, but the cap is not given.
- **Matching.** Theoretical fragment masses and neutral-loss masses are matched to observed peaks with |m_obs - m_theo| <= max(0.02 Da, 20 ppm * m_theo) (Eq. 16).
  - Not stated: hydrogen-shift or rearrangement states, which adduct or charge is assumed for fragment ions, and whether precursor-relative neutral losses are matched against peaks or peak differences.
- **Per-fragment descriptors.** Direct fragment-ion support, neutral-loss support, joint evidence, matching coverage, mass accuracy and high-intensity peak support. Intensity therefore enters only through "high-intensity" support features.
- **Aggregation.** Descendant evidence is aggregated within each first-step branch and combined with parent evidence and "acquisition information". The content of that acquisition information (collision energy? instrument?) is not specified.
- **Score.** s_i^F = F_cand(TopPathPool{ F_path(x_{i,p}, Pool{x_{i,p,c}}_c) }_p) (Eq. 17).
- **Loss** (Eq. 23): L_F = -log [ exp(s_i*^F) / sum_{j in C_q^F} exp(s_j^F) ], a listwise CE over the candidates with valid FRAG evidence.
- **Optimisation.** lr 2e-4, batch 4, 1,500 steps.
- **Validity.** A candidate with no eligible bonds or no paths has v^F = 0 and keeps only its global score.

### Fusion (Eq. 18)
- Global scores are z-standardised over all candidates of the query.
- Expert scores are standardised over the evaluated candidates, using query moments shrunk toward Train-OOF reference moments with a pseudocount of 4.
- S_i = s~_i^G + 1[rho_q(i) <= K_q] * sum_e a_{q,e} v^e_{q,i} beta_e s~_i^e.
- The fusion weights beta_e are selected on a validation "selection" subset.

### Routing (Sec. 3.4, App. A.3)
- **Scope router.**
  - It scores each Stage-1 position: l_{q,r} = H_s(C_s(f_{q,r}) + Q_s(c_q) + mean_j C_s(f_{q,j})), with p_q = masked softmax over positions (Eq. 7).
  - Candidate features are 5-dim, the query vector is 27-dim, and the MLPs are 128-wide (Table 8).
  - It is trained by cross-entropy on the true candidate's Stage-1 position.
  - K_q is the shortest prefix with cumulative probability >= gamma (Eq. 8).
- **Evidence router.**
  - Target utility, with U = 1/rank over the full candidate set: phi_{q,e}(K) = 0.5 [U({e};K) - U(empty;K) + U(E;K) - U(E\{e};K)] (Eq. 9).
  - Each expert has its own MLP (61 -> 256 -> 128 -> 1) that regresses phi with SmoothL1 from pre-execution state: query features, Stage-1 ranking statistics, prefix statistics and evidence availability.
  - Expert e is activated when phi_hat - lambda_e * C~_{q,e}(K_q) >= delta_e. Here C~ is the measured per-pair cost times the number of eligible pairs, normalised by N_q(c_L + c_F) (Eqs. 11-12).
- **Training data for the routers.** Counterfactual rankings come from 5-fold molecule-grouped out-of-fold expert scores on the training split. The final experts are refit on the full training split.
- **Operating point.** gamma, lambda_e and delta_e are picked on a separate validation "calibration" subset: the lowest-cost policy that loses at most 0.25 pt Hit@1/MRR and 0.5 pt Hit@5 against Full-Eval.

### Answers to the lead's questions
- **(a) Losses and negatives.**
  - Every scoring component is trained listwise against the benchmark's own candidate list. Stage-1 additionally gets a hinge on the 16 hardest candidates, and LOCAL additionally gets in-batch bidirectional InfoNCE.
  - Training negatives are therefore the MassSpecGym same-mass (mass setting) or same-formula (formula setting) PubChem candidates: exactly the distribution met at test on MassSpecGym. Whether separate models are trained per setting is implied ("router settings identical for mass and formula") but not stated for Stage-1 and the experts.
  - No same-scaffold or generated near-isomer negatives are used. Near rivals appear only where PubChem candidate lists contain them.
  - On SpectraVerse and NPLIB1 the models are applied zero-shot. There the candidate lists are about 7-12x larger, so serving candidates no longer match training.
- **(b) What is read from the spectrum.**
  - Stage-1 reads a DreaMS embedding (DreaMS itself reads the top 60-100 peaks; see [dreams.md](dreams.md)) plus a 1-Da binned vector.
  - LOCAL reads peak tokens, with the count and intensity handling unspecified.
  - FRAG reads peak m/z at 0.02 Da / 20 ppm, with intensity only through "high-intensity peak support".
  - Each spectrum is scored on its own. No multi-spectrum or multi-CE merging is described.
- **(c) Conditioning.** There is no explicit adduct or instrument conditioning. FRAG mixes in unspecified "acquisition information". The figure examples are all [M+H]+. How [M+Na]+ spectra (present in MassSpecGym) are handled in FRAG mass matching is not stated.
- **(d) Protocol.**
  - The paper states it follows "the leakage-aware protocol of MassSpecGym v1.5": no ground-truth formula in the mass setting, and formula-dependent methods (MIST, FLARE) reported only in the formula setting.
  - The split is the MassSpecGym MCES split, implied by the standard benchmark but not restated. Candidates are MassSpecGym's (Table 9: average 252.85 mass and 212.06 formula candidates).
  - 95% bootstrap CIs come from 20,000 resamples (Tables 10-12), with no seeds.
  - No spectrum-blind (structure-only) control is run, although the MSG candidate-prior shortcut is still unfixed in v1.5 ([spurious-evals.md](spurious-evals.md), [massspecgym-wild.md](massspecgym-wild.md) Sec. 5.2).
  - Two possible leaks are not discussed: whether the "filtered" molecule-pretraining set excludes test analogues, and whether the DreaMS checkpoint is the data-safe one.
- **(e) Does it beat the inverse baselines?**
  - **MSG formula track, own re-run.** 23.47 Hit@1 vs FLARE 22.21. The CIs are [22.84, 24.10] and [21.60, 22.82], barely disjoint. FLARE's own paper and the Wild audit give FLARE 22.66 (Wild Table 3), so the margin over FLARE is about 0.8 pt, effectively a tie. MS-CHER is clearly above JESTR, MVP and MIST (12.50 / 11.33 / 10.53).
  - **MSG mass track.** 30.88 vs MVP 12.23 and JESTR 11.87, in a column where formula-reading methods are excluded. For the clean mass-track reference: Wild Table 2 gives data-safe MIST + MIST-CF 26.64, so MS-CHER is about 4 pt above it.
  - **Against forward and simulation methods** on the corrected formula track (Wild Table 3): MIST vFRIGID 53.76, FRIGID 45.27 and ICEBERG 36.18 are all far above MS-CHER's 23.47. The paper compares against none of them.

## Data

- **Training.** MassSpecGym v1.5 train split: 231,104 spectra and 28,936 structures in the full dataset (Table 9). Molecular pretraining uses the "filtered molecule set from MassSpecGym v1.5", presumably the MassSpecGym pretraining molecule pool; the filter is not described. DreaMS is pretrained on GeMS (MassIVE).
- **Zero-shot evaluation sets** (no retraining):
  - **SpectraVerse:** 488,797 spectra, 44,304 structures; average candidates 3,075.41 (mass) and 1,440.05 (formula).
  - **NPLIB1:** 8,203 spectra, 7,130 structures; complete untruncated formula candidate lists, average 2,207.70; no mass setting.
  - Table 9 counts are whole datasets. The paper reports no overlap removal against the MSG training molecules; reviewer cbVR raised this.
- **Data flags:**
  - **NIST: NPLIB1 is partly NIST20-derived** (see [jestr.md](jestr.md)). It is used only for evaluation here, but NIST is forbidden for us, so do not reuse that benchmark's data.
  - **SpectraVerse contains HMDB spectra** ([spurious-evals.md](spurious-evals.md)). HMDB is now allowed for us (host ruling); this is noted for information only.
  - No other NIST or proprietary library use. The training data is MassSpecGym only.

## Results

### Table 1 / Table 10: MassSpecGym (Hit@k and MRR, %; baselines re-run by the authors under the same candidate sets)

| Method | mass H@1 | H@5 | H@20 | MRR | formula H@1 | H@5 | H@20 | MRR |
|---|---|---|---|---|---|---|---|---|
| Random | 0.43 | 1.94 | 8.06 | 2.43 | 3.02 | 11.44 | 27.96 | 8.40 |
| FFN | 1.56 | 7.29 | 21.54 | 5.76 | 4.85 | 14.51 | 30.54 | 10.57 |
| DeepSets | 1.65 | 6.45 | 19.96 | 5.46 | 4.55 | 14.75 | 30.15 | 10.41 |
| DeepSets + Fourier | 3.49 | 11.45 | 27.34 | 8.65 | 5.86 | 15.64 | 34.40 | 11.91 |
| JESTR | 11.87 | 27.96 | 51.23 | 20.77 | 12.50 | 32.27 | 57.60 | 22.77 |
| MVP (BinnedSpec mass / FormSpec formula) | 12.23 | 29.27 | 50.97 | 21.24 | 11.33 | 31.43 | 62.30 | 22.05 |
| MIST | – | – | – | – | 10.53 | 24.66 | 47.04 | 18.35 |
| FLARE | – | – | – | – | 22.21 | 49.95 | 75.12 | 35.32 |
| **MS-CHER** | **30.88** | **59.90** | **81.82** | **44.36** | **23.47** | **51.54** | **75.90** | **36.69** |

The 95% CI for MS-CHER Hit@1 is [30.20, 31.58] (mass) and [22.84, 24.10] (formula) (Table 10).

### Table 3 + Table 13: where the gain comes from (MassSpecGym; experts applied to all valid candidates unless routed)

| Setting | Config | H@1 | H@5 | H@20 | MRR |
|---|---|---|---|---|---|
| Mass | Stage-1 | 17.92 | 42.50 | 65.77 | 29.71 |
| Mass | + LOCAL | 18.82 | 44.76 | 67.32 | 30.42 |
| Mass | + FRAG | 29.55 | 58.36 | 81.44 | 43.01 |
| Mass | Full-Eval (both) | 30.50 | 60.14 | 82.60 | 44.30 |
| Mass | MS-CHER (routed) | 30.88 | 59.90 | 81.82 | 44.36 |
| Formula | Stage-1 | 14.67 | 35.47 | 59.83 | 25.18 |
| Formula | + LOCAL | 15.47 | 36.11 | 60.57 | 25.98 |
| Formula | + FRAG | 23.12 | 51.07 | 76.16 | 36.32 |
| Formula | Full-Eval (both) | 23.70 | 51.77 | 76.92 | 36.99 |
| Formula | MS-CHER (routed) | 23.47 | 51.54 | 75.90 | 36.69 |

FRAG accounts for +11.6 (mass) and +8.5 (formula) Hit@1 over Stage-1. LOCAL alone adds +0.9 / +0.8, and LOCAL on top of FRAG adds +0.95 / +0.58.

### Table 4: routing ablation (MassSpecGym; relative runtime normalised to Full-Eval; evidence seconds per query)

| Setting | Variant | H@1 | H@5 | H@20 | MRR | Rel. runtime | Evidence s/query |
|---|---|---|---|---|---|---|---|
| Mass | w/o Scope Router | 29.89 | 58.72 | 81.62 | 43.29 | 0.2502 | 0.2085 |
| Mass | w/o Evidence Router | 30.71 | 60.13 | 82.22 | 44.38 | 0.5405 | 0.4504 |
| Mass | Full-Eval | 30.50 | 60.14 | 82.60 | 44.30 | 1.0000 | 0.8334 |
| Mass | MS-CHER | 30.88 | 59.90 | 81.82 | 44.36 | 0.2076 | 0.1730 |
| Formula | w/o Scope Router | 23.07 | 51.10 | 76.34 | 36.32 | 0.2140 | 0.0954 |
| Formula | w/o Evidence Router | 23.15 | 51.62 | 76.46 | 37.36 | 0.7988 | 0.3561 |
| Formula | Full-Eval | 23.70 | 51.77 | 76.92 | 36.99 | 1.0000 | 0.4458 |
| Formula | MS-CHER | 23.47 | 51.54 | 75.90 | 36.69 | 0.1760 | 0.0785 |

- **Absolute cost.** Exhaustive evidence costs 0.83 s per query (mass, about 253 candidates) and 0.45 s per query (formula), measured on 2x RTX 4090. That is about 3.3 ms (mass) and 2.1 ms (formula) per candidate for LOCAL + FRAG together.
- **What is timed.** The runtime covers only LOCAL/FRAG execution. Stage-1, routing and fusion are excluded (Sec. 4.1, App. A.4).
- **What routing buys.** It saves about 0.65 s and 0.37 s per query.
- **Missing baselines.** No fixed-top-K or Stage-1-margin truncation baseline is reported. All three reviewers asked for one.

### Table 2 / Table 11: SpectraVerse, zero-shot (Hit@1 / Hit@5 / Hit@20 / MRR)

| Method | mass | formula |
|---|---|---|
| DeepSets + Fourier | 19.25 / 31.78 / 47.21 / 25.92 | 19.41 / 32.93 / 48.73 / 26.53 |
| JESTR | 3.03 / 7.80 / 19.76 / 6.62 | 3.30 / 8.88 / 21.94 / 7.32 |
| MVP | 6.98 / 19.56 / 35.75 / 13.67 | 3.04 / 11.76 / 28.46 / 8.38 |
| MIST | – | **31.17** / 39.18 / 46.75 / 35.16 |
| FLARE | – | 16.65 / 37.71 / 56.29 / 26.68 |
| MS-CHER | **29.37 / 50.79 / 66.11 / 39.42** | 29.67 / **49.91 / 66.52 / 39.36** |

The rows that are hard to interpret:
- JESTR and MVP collapse to roughly random-level-plus while DeepSets + Fourier jumps to 19%. This suggests the contrastive baselines transfer badly or were run poorly at 1,440-3,075 candidates. The paper does not explain it.
- MIST wins formula Hit@1.

Random, FFN and DeepSets rows are in Table 11.

### Table 12: NPLIB1, formula, zero-shot, full candidate lists (about 2,208 per query)

| Method | H@1 | H@5 | H@20 | MRR |
|---|---|---|---|---|
| DeepSets + Fourier | 10.74 | 24.05 | 38.10 | 17.39 |
| JESTR | 8.42 | 25.76 | 43.96 | 17.06 |
| MVP | 13.43 | 36.63 | 61.42 | 24.97 |
| MIST | **35.41** | 59.83 | 76.68 | 46.61 |
| FLARE | 31.38 | **70.45** | **88.64** | **48.55** |
| MS-CHER | 32.36 | 62.39 | 81.68 | 46.11 |

Random, FFN and DeepSets rows are in Table 12. On NPLIB1 (natural products) MS-CHER is beaten by MIST at Hit@1 and by FLARE on everything else. The CIs are wide: [29.18, 35.53] for MS-CHER Hit@1. These JESTR numbers are not comparable with JESTR's own NPLIB1 table, which used a different candidate protocol and NPLIB1 training ([jestr.md](jestr.md)).

### Figures
- Fig. 5 shows three cherry-picked rank recoveries (209 -> 1, 152 -> 1, 14 -> 1).
- In all of them the Stage-1 top-1 rival has Tanimoto 0.04-0.23 to the truth. These are far rivals, not near-isomers.
- In the NPLIB1 example (1-nitropyrene), the routed top-2 to top-4 are nitropyrene positional isomers (Tanimoto 0.42-0.73) that were also ranked below the truth. That is the only near-isomer evidence in the paper, and it is a single example.
- Figs. 6-7 show per-query expert choices. There, adding the "wrong" expert worsens rank (for example 1 -> 6/4/7 in case a), which motivates routing.

## Limitations and caveats

- **Author concessions.** Calibration tolerances do not guarantee test performance (App. A.3). Runtime excludes Stage-1 and routing.
- **Reviews.** All three reviews rated it reject (1, 2, 2), and the authors withdrew. The points:
  1. The paper is very hard to read: symbols undefined, and L_aux, the context graph and the routing training are relegated to the appendix (XG98).
  2. The central routing claim lacks simple matched-compute baselines (fixed top-K FRAG reranking, Stage-1-margin truncation, FRAG-only), and FRAG alone nearly matches Full-Eval (cbVR, jtPV).
  3. Stage-1 uses DreaMS features that the baselines do not, so the gain over baselines is not attributable to the design (cbVR).
  4. There is no overlap audit between SpectraVerse/NPLIB1 and the training data (cbVR).
  5. Pretraining objectives are not individually ablated (jtPV).
  6. End-to-end latency, memory and training cost are not reported (cbVR).
- **Our own doubts:**
  - **Architecture unspecified.** The molecular encoder's architecture, the LOCAL peak encoder, the FRAG path cap, the FRAG feature list in numbers and the "acquisition information" are all unspecified, so the method cannot be reproduced from the text. No code is released.
  - **Possible pretraining leakage.** If the "filtered" molecule set is the MSG 4M pool with only exact-match test removal, the JEPA encoder has seen near analogues of test molecules (the Wild Sec. 4.1 pattern).
  - **Shortcut not controlled.** Every model is trained listwise on MSG PubChem candidate lists, which is precisely the setting where the spectrum-blind structure prior is learnable (13.8% formula Hit@1 for a structure-only MPNN per spurious-evals). There is no masked-spectrum control, so part of Stage-1's 14.67 could be prior.
  - **Zero-shot comparisons.** Baselines on SpectraVerse/NPLIB1 are evaluated zero-shot from MSG training too, but the JESTR/MVP collapse there is unexplained.
  - **Overlap.** NPLIB1 and SpectraVerse share GNPS/MoNA sources with MassSpecGym. Without overlap removal, the zero-shot numbers may include training molecules.
  - **No near-rival stratification.** The paper's motivation is "subtle structural differences", but no result is broken down by candidate similarity to the truth. Its examples are far-rival corrections.
  - **Statistics.** Single run, no seeds. CIs are bootstrap over queries only.

## Relevance to CASMI

- **Main finding.** On same-formula candidates, explicit fragment-mass matching from enumerated acyclic cleavages adds +8.5 Hit@1 and +11 MRR over a strong contrastive retriever (Table 13). The detail that makes it learnable: a learned path pooler over per-fragment match descriptors, trained listwise against the actual candidate list. This is the same evidence type as our forward model F, which is far richer: <=3-bond cuts including ring bonds, H shifts -3..3, water losses, a learned intensity model.
  - The paper supports the view that the fragment-explanation channel carries most of the discriminative information that pooled embeddings miss.
  - It does not show that it separates near-isomers. Its examples are far rivals.
- **Training against serving rivals.** The paper's training recipe is the thing we lack. Every scorer is trained listwise (softmax over the full candidate list, plus a hinge on the 16 hardest) against the candidates it will rank at test.
  - Our F is trained by positives-only likelihood and never sees rivals; no scorer of ours is trained on the generated near-isomers that make up 75% of serving rivals.
  - The cheap adoption is a FRAG-style listwise head over F's per-candidate fragment-match statistics (explained intensity fraction, matched-peak coverage, neutral-loss support, mass error, top-peak support), trained on our own serving candidate sets including generated isomers. MS-CHER's Table 13 is indirect evidence that such a head adds much on top of an embedding retriever.
  - Extrapolation: the gain on our near-isomer rivals will be much smaller than +8.5. Two candidates differing by substituent position produce the same 1-2-cut fragment masses, so a mass-only matcher cannot separate them. Only intensity patterns and rearrangement-specific ions could, and MS-CHER's FRAG does not model intensity beyond a "high-intensity support" flag.
- **Weaker than F in structure.** Their fragment generator is weaker than F's: no ring cleavage, no H shifts, at most 2 cuts, a 0.02 Da / 20 ppm window. Natural products, which are ring-rich glycosides and polycyclics, depend on ring cleavage. This matches their NPLIB1 result, where MS-CHER drops behind MIST and FLARE. That attribution is our inference.
- **Do not adopt the routing.** At our scale (MRR@25 over hundreds of candidates, offline inference), expert cost is not binding, and the paper's own Full-Eval is as accurate as routed. The useful part is the Eq. 9 counterfactual-utility idea, as a diagnostic: per query, measure the marginal reciprocal-rank gain of each scorer, computed out-of-fold. That diagnostic tells where each of our scorers helps or hurts. Figs. 6-7 show that adding an expert can demote a correct top-1 (1 -> 6). Fusion should be gated or learned per query rather than a fixed linear sum: an argument for the learned ranker, but trained against serving rivals.
- **Score standardisation.** Per-query z-scoring of expert scores, shrunk toward out-of-fold reference moments (pseudocount 4), is a cheap, sound fix for fusing scores whose scale varies with candidate-set size. It is relevant to our ranker if it consumes raw scorer outputs.
- **JEPA region pretraining.** It gives a large Stage-1 gain over no pretraining (17.92 vs 10.70) and beats ChemBERTa and MoLFormer as the molecule tower (Table 14). If our inverse tower uses an untrained or fingerprint molecule encoder, a substructure-predictive pretraining on our allowed structure DB (PubChem/COCONUT/LOTUS) is a plausible upgrade. The masked-branch target in particular aligns with "which substituent sits where". The magnitude may partly reflect test-analogue exposure (see caveats).
- **Where it sits overall.** On the clean formula track it ties FLARE and is far below forward/simulation-based methods (ICEBERG 36.18, MIST vFRIGID 53.76; Wild Table 3). It does not change the picture that forward-model evidence plus simulated-spectrum augmentation is the strongest route.
