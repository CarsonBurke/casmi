# MARASON: Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning

| | |
|---|---|
| Authors, venue, year | Wang et al. (Coley group, MIT; equal-contribution first authors; author list not in the fetched text, check arXiv); ICML 2025; arXiv 2502.17874v2 |
| Links | arXiv https://arxiv.org/abs/2502.17874 (v2 HTML: https://arxiv.org/html/2502.17874v2); code https://github.com/coleygroup/ms-pred |
| Full text | [full/marason.md](full/marason.md) |
| Task | forward prediction (MS/MS simulation) with retrieval augmentation, evaluated by candidate retrieval |
| Input → output | target molecule + adduct + collision energy + retrieved most-similar training molecule and its spectra → per-fragment intensities (binned 0.1 Da for evaluation) |

## Claim in one paragraph

MARASON adds retrieval augmentation to ICEBERG-Score. It retrieves the training molecule most similar
to the target by Morgan Tanimoto similarity, plus up to three of that molecule's spectra at the nearest
collision energies. Both molecules are fragmented into ICEBERG-Generate DAGs. Reference peaks are
annotated onto reference fragments. A learned neural graph matcher (nested GNN plus softmax) aligns
reference fragments to target fragments. Each target fragment's intensity is then predicted from its
own embedding, the aligned reference embedding, the aligned reference intensities and the match
scores. In the fetched v2, NIST'20 top-1 retrieval (random split, positive adducts, 50 candidates)
rises to 0.278 ± 0.002. ICEBERG reaches 0.189 ± 0.012 and ICEBERG with collision energy 0.202 ± 0.009
(Table 1). The abstract rounds this to "28% top-1 accuracy ... over the non-retrieval state-of-the-art
accuracy of 19%". On the MassSpecGym formula-known retrieval it gets 0.3403 vs FraGNNet 0.3193
(Table 2). Naive RAG (concatenating the reference spectrum) slightly hurts (Table 3).

## Method

**Base model (Sec. 3.1).**
- **ICEBERG-Generate.** Autoregressive atom/bond removal produces a fragmentation DAG.
- **ICEBERG-Score.** A GNN plus a set transformer predicts per-fragment intensities with "up to ± 6
  hydrogen shifts". m/z values are exact from fragment formulas.
- **Where RAG enters.** Only the scoring stage is modified. A pretrained ICEBERG-Generate fragments
  both the target and the reference.

**Retrieval (Sec. 3.2.1).**
- **Database.** The training set only, "to mitigate concerns about data leakage".
- **Match.** One reference structure: the top Morgan-fingerprint Tanimoto match, excluding entries
  with a different adduct or instrument type. Code (2026-11-19): entries with an *identical* fingerprint
  (Jaccard 0: self, other CEs, stereoisomers) are excluded; retrieval runs per candidate at inference; reference
  peaks are read from 0.1 Da bins; CE never excludes ([ms-pred-code-2026-11](ms-pred-code-2026-11.md) 1.7).
- **Spectra.** Up to three of the reference's spectra with the collision energies closest to the
  target's. Retrieval therefore needs collision-energy labels.

**Reference peak annotation (Sec. 3.2.2).** Each reference fragment F_r_j gets the intensities of
peaks within 20 ppm of F_r_j + n*m_H, n = −6..+6, giving a 13-dim vector. That vector is concatenated
with the reference and target CEs and encoded by a set transformer per CE. The embeddings are
average-pooled over the three CEs to give T_r.

**Matching (Sec. 3.3).**
- **Fixed-metric baselines.** Tanimoto affinity between fragments, solved by Hungarian linear
  assignment (Eq. 2). Alternatively, a quadratic assignment with DAG edge affinities solved by RRWM
  (Eq. 3).
- **Neural graph matching, fragment level.** A shared GNN_frag embeds M, F_i and M − F_i. These are
  concatenated with the number of broken bonds, the fragment formula and the formula difference
  ("neutral losses"), then passed through an MLP to give H and H_r.
- **Neural graph matching, DAG level.** H_bar = H + GNN_fwd(H, G) + GNN_rev(H, G^-1) (Eq. 4), applied
  over the top-down and reversed DAGs.
- **Match matrix.** m_bar_ij = cosine(h_bar_i, h_bar_r_j) (Eq. 5) and X_bar = softmax-matching(M_bar)
  (Eq. 6). The softmax is continuous and trained end to end. Sinkhorn was tested; softmax was chosen
  for about 100-fragment DAGs.

**Intensity prediction (Sec. 3.4).**
- **Match score.** s_i = sum_j x_bar_ij * m_bar_ij.
- **Input (Eq. 7).** [H, X_bar H_r, X_bar T_r, s, Tanimoto(M, M_r)], fed to a set transformer over
  fragments, then attention and an MLP. Matching aggregates many-to-one.
- **Separate encoders.** The best variant uses separate (not shared) GNNs for the matching embeddings
  and the intensity embeddings (Table 3).
- **Not specified.** The training loss is not stated in the text; it is presumably inherited from
  ICEBERG-Score. Model sizes are not reported.

**Inference cost.** Each spectrum needs ICEBERG-Generate on both target and reference, a nearest-
neighbour search over the training library, and matching. No speed numbers are reported.

## Data

- **NIST'20 (forbidden for us).** 530,640 HCD spectra, 25,541 structures, 80/10/10 split.
- **Splits.** Random (InChIKey) and Murcko scaffold, with test sets kept consistent with ICEBERG
  (Goldman et al. 2024).
- **Preprocessing differences.** Spectra are not CE-averaged (unlike the original ICEBERG data), and
  negative adducts are included in training (Sec. 4.1.1).
- **NPLIB1.** Excluded because most spectra lack CE labels.
- **NIST retrieval candidates (Sec. 4.1.2).** Per test molecule, up to 49 isomeric decoys with the
  highest Tanimoto similarity to the truth, plus the truth: 50 structures, ranked by cosine. The
  section is titled "Retrieval from PubChem Candidates". The decoys are isomers, i.e. same formula.
- **Evaluation binning.** 0.1 Da bins, 15,000 dims, molecules up to 1,500 Da.
- **MassSpecGym (Sec. 4.2.3).** MARASON was retrained from scratch on MassSpecGym. Spectra without CE
  labels got pseudo-labels "using a NIST-pretrained model", so NIST-derived information enters the
  MassSpecGym run through the CE labels. That is forbidden-data use by our rules. (The MassSpecGym configs at
  e2fc3a9 train on `msg_simulation`, observed CEs only; the paper-era labels file is not in the repo.)
- **MassSpecGym protocol.** Table 2 is "with known chemical formula", i.e. same-formula candidates, up
  to 256 under MassSpecGym's protocol (the cap is not restated in this paper). Baselines are "quoted
  from Bushuiev et al.", the MassSpecGym paper. Whether the evaluation uses the simulation-challenge
  subset or the full test is not stated. Since CE pseudo-labelling was needed, it may include
  CE-unlabelled spectra; that is my inference.
- **Other forbidden sources.** No NPAtlas, NPASS or HMDB use is mentioned.

## Results

**NIST'20 retrieval, random split, positive adducts, Table 1.** 50 candidates (49 isomer decoys + truth);
mean ± 95% CI over 3 seeds. Baselines come from the ICEBERG benchmark.

| Model | Top-1 | Top-2 | Top-3 | Top-5 | Top-10 |
|---|---|---|---|---|---|
| 3DMolMS | 0.055 ± 0.003 | 0.105 ± 0.000 | 0.146 ± 0.005 | 0.225 ± 0.009 | 0.394 ± 0.008 |
| FixedVocab | 0.172 ± 0.004 | 0.304 ± 0.004 | 0.399 ± 0.002 | 0.522 ± 0.012 | 0.688 ± 0.006 |
| NEIMS (FFN) | 0.105 ± 0.003 | 0.243 ± 0.012 | 0.324 ± 0.013 | 0.440 ± 0.014 | 0.607 ± 0.005 |
| NEIMS (GNN) | 0.175 ± 0.005 | 0.305 ± 0.003 | 0.398 ± 0.002 | 0.515 ± 0.005 | 0.687 ± 0.005 |
| MassFormer | 0.191 ± 0.008 | 0.328 ± 0.006 | 0.422 ± 0.004 | 0.550 ± 0.005 | 0.716 ± 0.003 |
| SCARF | 0.187 ± 0.008 | 0.321 ± 0.006 | 0.417 ± 0.007 | 0.541 ± 0.009 | 0.708 ± 0.009 |
| ICEBERG | 0.189 ± 0.012 | 0.375 ± 0.005 | 0.489 ± 0.007 | 0.623 ± 0.004 | 0.770 ± 0.002 |
| ICEBERG (w/ CE) | 0.202 ± 0.009 | 0.399 ± 0.008 | 0.513 ± 0.008 | 0.639 ± 0.010 | 0.793 ± 0.007 |
| MARASON | 0.278 ± 0.002 | 0.455 ± 0.004 | 0.562 ± 0.009 | 0.685 ± 0.004 | 0.827 ± 0.004 |

**Scaffold split, positive adducts, Table 5.** Single seed, no CIs. Graff-MS 0.142, MassFormer 0.178,
ICEBERG 0.206, MARASON 0.283 top-1. MARASON's top-10 is 0.853.

**[M+H]+ only, random split, Table 6.** MARASON 0.331 ± 0.002, ICEBERG (w/ CE) 0.270 ± 0.016, ICEBERG
0.251 ± 0.016, MassFormer 0.252 ± 0.001, FraGNNet 0.238 (quoted, no CI), Graff-MS 0.211 ± 0.004. The
ICEBERG top-3 cell reads "0.576 ± 0.0060.718" in the arXiv HTML itself; this is a source typo, not a
conversion error.

**MassSpecGym, formula known, Table 2.** Up to 256 same-formula candidates; 99.9% bootstrap CIs; seed 1.

| Model | Top-1 | Top-5 | Top-20 |
|---|---|---|---|
| NEIMS (FFN) | 0.0762 (0.0677-0.0854) | 0.2270 (0.2132-0.2412) | 0.4412 (0.4251-0.4575) |
| NEIMS (GNN) | 0.0363 (0.0305-0.0429) | 0.1355 (0.1246-0.1468) | 0.3377 (0.3226-0.3537) |
| FraGNNet | 0.3193 (0.3040-0.3350) | 0.6320 (0.6164-0.6476) | 0.8270 (0.8145-0.8393) |
| MARASON | 0.3403 (0.3286-0.3520) | 0.6404 (0.6277-0.6519) | 0.8539 (0.8448-0.8624) |

GLACIER's Table 1 lists ICEBERG 2.0 at 44.35 on the same formula challenge, so MARASON is no longer
state of the art there (see [glacier.md](glacier.md)).

**Spectral cosine on NIST'20, 0.1 Da bins (Table 7; Fig. 3).**

| Model | Random | Scaffold |
|---|---|---|
| Retrieved spectrum used as the prediction | 0.359 | 0.334 |
| ICEBERG | 0.727 ± 0.002 | 0.699 |
| ICEBERG (w/ CE) | 0.735 ± 0.005 | 0.711 |
| MARASON | 0.765 ± 0.002 | 0.725 |

**RAG strategy ablation, Table 3.** Cosine similarity, random split, seed 1.

| Base model | RAG strategy | Cosine |
|---|---|---|
| Shared GNN | No RAG | 0.739 |
| Shared GNN | Concatenated reference spectrum | 0.737 (−0.3%) |
| Shared GNN | Hungarian | 0.746 |
| Shared GNN | RRWM | 0.742 |
| Shared GNN | NGM, Sinkhorn | 0.749 |
| Shared GNN | NGM, Softmax | 0.753 |
| Separate GNNs | NGM, Sinkhorn | 0.753 |
| Separate GNNs | NGM, Softmax | 0.757 (+2.4%) |

**Gain by reference similarity, Table 4.** Cosine by Tanimoto bin of the retrieved reference, MARASON
vs no-RAG.

| Reference Tanimoto | MARASON | No RAG |
|---|---|---|
| (0.1, 0.2] | 0.550 | 0.566 |
| (0.2, 0.3] | 0.614 | 0.611 |
| (0.3, 0.4] | 0.690 | 0.682 |
| (0.4, 0.5] | 0.741 | 0.727 |
| (0.5, 0.6] | 0.789 | 0.768 |
| (0.8, 0.9] | 0.805 | 0.759 |
| (0.9, 1.0] | 0.824 | 0.784 |

RAG hurts below 0.2 and helps clearly above 0.3. The authors suggest falling back to no-RAG when the
Tanimoto similarity is 0.2 or less.

## Limitations and caveats

- **Version discrepancy.** The fetched v2 says "28%" in the abstract and Sec. 1, and the table value is
  0.278. The proceedings reportedly say 27%; that is not verifiable from this text. Sec. 4.2.2 says
  "improves the top-1 retrieval accuracy upon ICEBERG from 18.7% to 27.8%", but Table 1 lists ICEBERG
  at 0.189 (0.187 is SCARF). The fair non-RAG comparator is ICEBERG with CE at 0.202, so the RAG gain
  is about +7.6 points, not +9.
- **Where the gain comes from.** It depends on a close neighbour in the training library (Table 4).
  The random split benefits most; scaffold top-1 still improves (0.206 to 0.283, single seed). The
  cosine gain from RAG alone is small: 0.739 to 0.757 in Table 3, part of which is the encoder split.
- **Seeds and rigour.** MassSpecGym is single seed; scaffold retrieval is single seed with no CI.
- **CE dependence.** Retrieval and inference need collision energies. MassSpecGym CEs were
  pseudo-labelled by a NIST-pretrained model, so the MassSpecGym result is not NIST-free in the strict
  sense.
- **Weak decoys.** NIST retrieval uses only 49 Tanimoto-nearest isomers.
- **Cost.** Inference runs ICEBERG-Generate twice per candidate, plus matching; no timing is reported.
- **Unclear training details.** Exactly what the training loss is, and how the reference is chosen
  during training (self-exclusion), are not spelled out beyond "retrieval database = training set".

## Relevance to CASMI

What it does that forward-v2 does not:
- **Conditioning on a measured neighbour.** It conditions the forward intensity prediction on a
  measured spectrum of the nearest library neighbour, aligned at the fragment level.
- **Contrast with our pipeline.** Our retrieval and analog evidence enters only as separate ranker
  features fused by LambdaRank, never inside the forward model.
- **Fragment alignment.** MARASON's mechanism transfers neighbour peak intensities to aligned target
  fragments. Matching survives m/z offsets because it is fragment-based, not peak-based.

What it predicts for us:
- **The neighbour is shared by all candidates.** In CASMI most top candidates are same-formula
  near-isomers, often sharing the truth's scaffold. The nearest library neighbour for the truth is then
  likely also the nearest neighbour for its rivals. A RAG-conditioned forward model would inject nearly
  the same reference intensities into every candidate's prediction.
- **Rival favouritism.** Discrimination would come only from differences in fragment alignment. A rival
  that is structurally closer to the reference than the truth may be favoured.
- **No evidence either way.** Their evidence is spectral cosine and 49-isomer retrieval with one
  reference per target; it says nothing about this failure mode. Our generated near-isomers are
  exactly the case where references are shared, and candidates that are nearer the library could be
  over-rewarded.
- **Neighbour availability.** Natural-product unknowns often lack a close (Tanimoto > 0.3) neighbour
  in permitted libraries. Table 4 says RAG then gives nothing or hurts.

Concrete, testable recommendation (cheap first):
1. **Measure availability.** On our validation folds, compute the Tanimoto similarity of each truth
   to its nearest permitted-library neighbour with a spectrum at a matching adduct and CE. If the
   fraction above 0.3 is small, stop.
2. **Prototype as a feature.** Otherwise, build a fragment-aligned analog score rather than a new
   forward model. For each candidate, map the reference's annotated peaks onto candidate fragments
   (formula and H-shift match, as in their Sec. 3.2.2). Score agreement between the query spectrum and
   those transferred intensities, then add it as a ranker feature.
3. **Evaluate on the hard slice.** Use same-formula and generated-only top-1 so that shared-reference
   bias shows up.
4. **Forward-model integration.** Only consider it if the feature adds signal after fusion.
5. **Collision energies.** Our data has incomplete CEs too, and their CE-nearest selection assumes
   labelled CEs. Any CE imputation must use permitted models only (no NIST-pretrained imputer).
