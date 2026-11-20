# ActiveMS: From Static Ranking to Active Planning: Feedback-Conditioned Candidate Verification for Molecule Identification with Neural Spectrum Prediction

| | |
|---|---|
| Authors, venue, year | Xin Zhao, Yumin Liu, Weichu Zheng, Xiaokang Yang, Yaohui Jin, Yanyan Xu (Shanghai Jiao Tong University; names visible on OpenReview after withdrawal). ICLR 2027 submission, withdrawn after reviews (ratings 2, 1, 1). 2026 |
| Links | OpenReview https://openreview.net/forum?id=0MvcBVlsZD (PDF https://openreview.net/pdf?id=0MvcBVlsZD). No code (promised "upon acceptance") |
| Full text | [full/activems.md](full/activems.md) |
| Task | Sequential candidate verification (active search) on top of a frozen forward model; benchmark |
| Input → output | Observed MS/MS at 3 CEs + same-formula candidate set (up to 1,024) + frozen forward-model predictions + similarity feedback from candidates already "verified" → next batch of 4 candidates to verify |

## Claim in one paragraph

A forward model (MassFormer or ICEBERG) ranks same-formula candidates by spectral-entropy agreement
between predicted and observed spectra. The paper asks what to do after the top-4 fail: in the lab,
each failed verification (buy a standard, measure it) also returns how similar that candidate's real
spectrum is to the target's. ActiveMS propagates that feedback to unverified candidates through the
"in silico spectral geometry", i.e. the similarity between candidates' *predicted* spectra. A GP over
residuals (feedback minus initial score) or a small learned attention model (FCP) re-ranks the rest.
On a benchmark where the feedback is simulated by CFM-ID 4.0 (not measured), mean verification rounds
drop 38-52% for FCP and S@R16 rises, e.g. ICEBERG on SpectraVerse 87.15 → 93.68%, MassFormer
50.95 → 77.70% (Table 2). The method is not a forward model; it is a post-hoc listwise reranker
that uses the forward model's candidate-candidate geometry.

## Method

**Problem (Sec. 2).** Query q: experimental spectra S_q = {(S_j, e_j)}, j = 1..J_q (J_q = 3 here),
candidate set C_q of up to 1,024 same-formula structures containing the target m*. Each round the
planner picks a batch B_t of B = 4 unverified candidates; verification returns y_q(m) in [0,1] for each
(similarity of candidate's spectrum to the target's), and success if m* is in the batch. Budget
R_max = 64 rounds. Objective: minimise mean rounds to hit m*.

**Forward prediction (Sec. 2.2, App. D.1).** Frozen predictor f_sp(m, e). Per-CE score
s_j(q, m) = entropy_similarity(S_j, f_sp(m, e_j)); initial score s_0(q, m) = mean_j s_j(q, m).
Spectra on 15,000 bins over m/z 0-1,500 (0.1 Da). MassFormer keeps its 100 highest bins; ICEBERG keeps
up to 100 highest predicted peaks before binning. For candidate-candidate geometry, binned intensities
are sqrt-transformed and L2-normalised; geometry similarity is cosine (Greedy, FCP) or an RBF on
Euclidean distance (GP). Static ranking = sort by s_0.

**Feedback Greedy (Sec. 3.1, baseline).** k_sim(m_i, m_j) = mean over CEs of sim(S_hat(m_i,e),
S_hat(m_j,e)). g_t(m) = sum_v k_sim(m, m_v) y(m_v) / (sum_v k_sim(m, m_v) + eps).
a_t(m) = (1 - alpha) s_0(q,m) + alpha g_t(m), alpha = 0.75.

**ActiveMS-GP (Sec. 3.2).** Prior mean s_0; GP on residuals r(m_v) = y(m_v) - s_0(q, m_v).
Kernel k(m_i, m_j) = mean over CEs of exp(-d_e(i,j)^2 / (2 l^2)), d_e = Euclidean distance between
normalised binned predicted spectra; l = c_l * median positive pairwise distance (c_l = 1 or 2).
Acquisition = posterior mean: mu_t(m) = s_0(q,m) + K_mV (K_VV + sigma_n^2 I)^-1 r_V, sigma_n 0.10-0.25.
A "batch-correlation threshold" (0.98 or 1.00, Table 11) is mentioned only in the table; its exact rule
is not described (presumably it skips near-duplicate candidates within a batch).

**ActiveMS-FCP (Sec. 3.3, App. B).** A small amortised neural posterior over candidates.
- Candidate encoder f_cand on 12 scalar features: the 3 per-CE scores and s_0, their 4 standardized
  values across C_q, and std/range/max/min of the 3 per-CE scores. No structure input at all.
- Feedback encoder: h_fb(m_v) = f_fb(h_mv, y(m_v), r(m_v)).
- Pair features x(m, m_v): per-CE cosine similarities rho_e between predicted spectra of m and m_v, their
  mean/min/max; s_0(m), s_0(m_v) and difference; y(m_v), r(m_v); rho_bar*y(m_v), rho_bar*r(m_v).
- Shared pair encoder emits per-head logits eta^(k) and values v^(k) (4 heads x 16 dims); softmax over
  verified candidates, weighted sum, concatenation → h_obs(m,t) (64-d).
- Global context: mean+max pools of h_m over C_q and of h_fb over verified, plus log K, verified
  fraction, normalized CEs.
- Fusion MLP → linear correction Delta(m). Score z(m) = s0_std(q,m)/tau + Delta(m); tau learned in
  [0.1, 10] init 1; correction head zero-initialised so the untrained model equals static ranking.
  Acquisition = softmax of z over unverified candidates.
- All MLPs: 2 layers, hidden 64, SiLU, dropout 0.1.
- Loss: L = -log p_theta(m* | F_q, H_{t-1}) + lambda_res L_res. The CE term is a listwise softmax over
  all unverified candidates (every non-target is a negative; no sampling). L_res = feedback-weighted
  Smooth-L1 (beta 0.1) on tanh-head predictions of residuals r(m) for unverified non-target candidates,
  weights w(m) = 1 + 2 y(m); lambda_res 0.1-0.2.
- Training data: histories H_{t-1} for rounds 2-16 with m* not yet found, from three rollout sources:
  static-ranking rollouts, greedy rollouts of a model trained on those, Gumbel-top-B stochastic rollouts
  of a second model; deduplicated by (q, V_{t-1}); final model trained from scratch on the union.
  12,000 training states per epoch (8,000 for NIST/ICEBERG), AdamW, early stopping on an internal
  validation set; states resampled per epoch balancing round ranges 2-4, 5-8, 9-16.
- Cross-fitting: for FCP training, the forward model is trained on one molecule-disjoint half of the
  training split and predicts for the other half, so training-time scores have test-like error.

**Forward predictors (App. D.1).** MassFormer (PCQM4Mv2-pretrained graph init, Adam, batch 128,
lr 1.4e-4) and ICEBERG ("follows its fragment-generation, intensity-prediction, and contrastive
fine-tuning procedure"; batch 32; lr 9.96e-4 generation, 7.36e-4 intensity), retrained per benchmark,
checkpoint by min validation loss. Which ICEBERG version is ambiguous: both Goldman 2024 and Wang 2025
(ICEBERG 2.0) are cited, and contrastive finetuning is an ICEBERG 2.0 element.

## Data

**ActiveMS Bench (Sec. 4, App. C).**
- Sources: SpectraVerse 1.0.2 (Gupta et al. 2026, harmonised public libraries) and **NIST20/NIST23
  (forbidden for us)**. The two are separate benchmarks.
- Queries: positive Orbitrap [M+H]+ with scalar NCE; spectra grouped by acquisition conditions and
  InChIKey-14; need >= 3 distinct CEs; the CE triple closest to NCE 20/30/40 is chosen, one spectrum each.
- Candidates (C.2): up to 512 PubChem same-formula decoys chosen by *highest* ECFP4 Tanimoto to the
  target; up to 256 decoys from an S4 chemical language model (trained on each benchmark's structures,
  filtered to the formula), again top by Tanimoto; then up to 255 uniformly sampled from the remaining
  generated pool; neutral, single-component, deduplicated by InChIKey-14; queries with < 128 candidates
  dropped. Average 770-845 candidates (Table 1).
- Splits (C.3): SpectraVerse component split: graph edges where MCES < 10 or ECFP4 Tanimoto >= 0.7,
  components assigned whole, 80/10/10 balanced by MW and heavy atoms. NIST temporal: NIST20 train,
  NIST23-new molecules with max Tanimoto < 0.7 to train, split into val/test by components.
- Sizes (Table 1): SpectraVerse 7,161 / 895 / 895 queries (one per molecule, 3 spectra each);
  NIST 18,994 / 6,673 / 6,674 queries.
- Feedback: CFM-ID 4.0 spectra of both candidate and target, entropy similarity averaged over three
  energy channels. Experimental feedback was infeasible: in NIST23, the largest same-formula group of
  Orbitrap [M+H]+ structures with >= 3 CEs outside training has only 29 structures (C.5).
- Feedback diagnostics (Table 10, test queries, target excluded): per-query Spearman between feedback
  and normalised MCES similarity, mean 0.208 (SpectraVerse, 895 queries; positive in 86.48%) and 0.276
  (NIST, 6,671; 92.88%); with ECFP4 0.194 / 0.249. Top-5% enrichment in MCES similarity 0.081 / 0.103.
  Within the top-5% by feedback, 24.24% / 20.62% of candidates are at or below the query-median MCES
  similarity.

## Results

All numbers: test split, same-formula candidate sets as above, R_max = 64, B = 4. MVR = mean rounds;
S@Rr = % of queries hit within r rounds (S@R4 = top-16 under static ranking, since 4 rounds x 4);
R@P90 = rounds to reach 90% coverage. FCP and Random are five-seed means.

**Static forward-model retrieval (Sec. 5.1).** Top-4 hit rate of the static ranking: MassFormer
11.17% (SpectraVerse) / 19.07% (NIST); ICEBERG 55.75% / 42.81%. Top-1 is not reported.

**Table 2 (main).**

| Benchmark | Method | MF MVR | MF S@R4 | MF S@R16 | MF R@P90 | ICE MVR | ICE S@R4 | ICE S@R16 | ICE R@P90 |
|---|---|---|---|---|---|---|---|---|---|
| SpectraVerse | Random | 50.56 | 2.41 | 10.86 | > 64 | 50.56 | 2.41 | 10.86 | > 64 |
| SpectraVerse | Static Ranking | 24.88 | 27.49 | 50.95 | > 64 | 8.44 | 73.74 | 87.15 | 29 |
| SpectraVerse | Feedback Greedy | 18.66 | 33.85 | 63.46 | 64 | 5.48 | 77.88 | 91.73 | 13 |
| SpectraVerse | ActiveMS-GP | 14.78 | 35.87 | 72.07 | 42 | 4.49 | 80.67 | 93.18 | 10 |
| SpectraVerse | ActiveMS-FCP | 11.89 | 39.33 | 77.70 | 30 | 4.37 | 82.46 | 93.68 | 9 |
| NIST | Random | 49.90 | 2.92 | 11.82 | > 64 | 49.90 | 2.92 | 11.82 | > 64 |
| NIST | Static Ranking | 15.40 | 42.36 | 70.90 | 52 | 7.06 | 69.49 | 88.63 | 19 |
| NIST | Feedback Greedy | 12.87 | 47.00 | 76.10 | 40 | 6.16 | 72.40 | 90.73 | 15 |
| NIST | ActiveMS-GP | 9.70 | 52.02 | 83.19 | 25 | 4.71 | 76.40 | 93.90 | 10 |
| NIST | ActiveMS-FCP | 8.69 | 54.02 | 85.99 | 22 | 4.35 | 78.07 | 94.97 | 9 |

Seed std for FCP: 0.14-0.32 pp S@R4, 0.35-0.63 pp S@R16, 0.11-0.23 rounds MVR; paired molecule-level
bootstrap (10,000) gives positive 95% CIs for both planners vs static in all four settings (A.1).
Figure 3 (coverage vs round, log x): with MassFormer FCP reaches 98.2% by round 64 vs 82.2%
(SpectraVerse) and 92.6% (NIST) for static; with ICEBERG both planners exceed 99%. The figure's
y-axis is non-linear (ticks 60/80/90/95/98/100, unexplained; a reviewer flagged it) and its lower
limit clips the round-4 values, so read numbers from Table 2, not the plot. Round 1 is the same
static top-4 for all planners.

**Table 3 / Table 5 (FCP ablations).** Single-source rollouts lose little (NIST MF MVR 8.75-9.28 vs
8.69; SpectraVerse MF 13.03-13.22 vs 11.89). Zeroed geometry (set all rho inputs to 0 at inference)
collapses to static ranking: NIST MF S@R16 70.90 (= static), ICE 88.95; SpectraVerse MF 50.79 (static
50.95), ICE 86.97 (static 87.15).

**Table 4 / Table 6 (shuffled feedback across verified candidates).** Performance returns to static:
NIST MF MVR 15.35 (static 15.40), ICE 6.76 (7.06); SpectraVerse MF 24.05 (24.88), ICE 8.39 (8.44).

**Table 7 (GP kernels, PM acquisition).** Cosine, RBF, Matern-1/2, 3/2, 5/2 all beat static; e.g.
SpectraVerse ICE MVR 5.03 / 4.49 / 4.58 / 4.47 / 4.42; NIST MF MVR 10.15 / 9.70 / 9.42 / 9.60 / 9.65.

**Table 8 (GP acquisition).** TS / EI / PI / PM / UCB. UCB best everywhere: SpectraVerse ICE MVR 4.18,
S@R16 94.75 (better than FCP's 4.37 / 93.68); SpectraVerse MF MVR 14.19; NIST MF 9.47; NIST ICE 4.64.
TS and EI are far worse than PM (e.g. SpectraVerse ICE TS MVR 17.62, EI 9.24), i.e. exploration hurts.

**Table 9 (Greedy sensitivity on the test set, "descriptive").** alpha = 1 (feedback only, drop s_0)
falls below static on S@R4 everywhere (e.g. NIST ICE MVR 12.39 vs static 7.06); alpha 0.75 best; cosine
vs entropy propagation similar.

**Comparison with ICEBERG 2.0 / GLACIER.** None. No MassSpecGym numbers; no GLACIER or ICEBERG 2.0
reported as such; static retrieval is reported only as top-4 over ~780 same-formula candidates
including CLM-generated decoys, which matches no published protocol.

**Inference cost.** Not reported. FCP is tiny (64-d MLPs over scalar features, O(K * |V|) pairs);
geometry needs K x K x 3 predicted-spectrum similarities per query (K ~ 800), cached.

## Explicit answers

- (a) Fragment support: not a forward model. The predictors used are MassFormer (no fragments, binned
  output) and ICEBERG (fragment DAG from bond breaking, learned generation); feedback simulator CFM-ID 4.0
  (combinatorial enumeration). ActiveMS itself sees only binned predicted spectra and scores.
- (b) Intensity: inherited from the predictors and their losses; ActiveMS uses entropy similarity for
  scoring and sqrt-intensity, L2-normalised cosine / RBF for geometry. FCP loss is listwise CE over
  candidates plus a weighted Smooth-L1 residual auxiliary.
- (c) Multi-CE: three CEs per query (nearest NCE 20/30/40); s_0 is the unweighted mean of per-CE
  entropy similarities; kernels averaged over CEs; FCP sees the per-CE scores and per-CE pair
  similarities separately plus their dispersion.
- (d) Instrument: none; Orbitrap [M+H]+ only in both benchmarks.
- (e) Discriminative training against candidates: FCP is trained listwise (softmax over all unverified
  same-formula candidates, cross-entropy on the target), but on 12 score features and pair features
  only, not on structure. ICEBERG's own contrastive finetuning is used as published. The forward models
  are frozen.
- (f) No MassSpecGym; NIST20/23 used (forbidden for us) alongside SpectraVerse. No comparison to ICEBERG
  2.0 or GLACIER on a comparable protocol; nothing to compare.

## What it reveals about forward-model error structure

The GP's premise (Sec. 3.2) is that "candidates with similar predicted spectra have correlated
residuals", r(m) = y(m) - s_0(q,m). Strictly, r mixes two different quantities: y is CFM-ID(candidate)
vs CFM-ID(target) similarity, s_0 is predicted(candidate) vs *observed* target similarity. So r is not
the forward model's own error; it is the disagreement between two similarity estimates, one of which
is a simulator vs simulator comparison. Three findings still bear on error structure:

1. Geometry is necessary (Tables 3, 5): with the predicted-spectrum geometry zeroed, FCP equals static
   ranking; with feedback shuffled, likewise (Tables 4, 6). The gain comes entirely from correlation
   of the feedback signal with predicted-spectrum neighbourhoods.
2. The structural signal in spectral similarity among same-formula candidates is weak (Table 10:
   Spearman 0.21-0.28 with MCES; one in five top-5% feedback candidates is structurally below median).
   This is CFM-ID vs CFM-ID, so real spectra may differ, but it says that "high spectral similarity
   implies structural neighbour" is a graded, noisy relation even with a deterministic simulator.
3. Gains are much larger with the weak predictor (MassFormer S@R16 +26.8 pp SpectraVerse) than with
   ICEBERG (+6.5 pp), consistent with the residual being mostly a smooth function over the
   predicted-spectrum space when the predictor is poor (systematic, neighbour-shared errors) and less
   so when it is good.

There is no measurement in the paper of forward-model residual correlation on real spectra (e.g.
correlation of s_0 errors between candidates with similar predicted spectra against an oracle score).

## Limitations and caveats

Author concessions: feedback is simulated by CFM-ID, not measured; candidate sets always contain the
target (no stopping rule); real-feedback planning is left open (Conclusion).

Reviewer critiques (OpenReview; ratings 2, 1, 1; no author response; withdrawn):
- No validation with measured feedback: FCP is trained and tested on the same CFM-ID feedback, and
  Table 10 checks correlation with structure, not with experimental similarity (R2, R3). R3 warns that
  the cross-attention model may overfit to simulator-specific feedback.
- FCP is not uniformly better than GP: GP-UCB beats FCP on SpectraVerse/ICEBERG MVR (4.18 vs 4.37) and
  S@R16 (94.75 vs 93.68); the main table uses the weaker GP-PM (R2).
- Practicality: assumes you know when identification is reached; "identification" needs orthogonal
  evidence; near-identical compounds give indistinguishable spectra; three different spectral
  similarity measures (entropy, cosine, Euclidean) with no motivation; spectrum-to-structure
  (inverse) methods not discussed; limited novelty over standard active search (R3).
- Requests for code, multiple seeds/splits, and structure-based kernels (Tanimoto GP on Morgan
  fingerprints) (R1).

My own doubts:
- The feedback oracle is self-consistent in a way reality is not: CFM-ID(target) is a clean
  deterministic spectrum, and CFM-ID similarity among same-formula isomers depends on CFM-ID's
  fragmentation rules, which share structure with the predictors' fragment logic (ICEBERG and CFM-ID
  both break bonds), so feedback may correlate with predicted-spectrum geometry more than experimental
  similarity would.
- Decoys are the most Tanimoto-similar PubChem and CLM structures plus random generated ones, so a large
  share of the 780 candidates are easy; the 87% ICEBERG S@R16 static baseline reflects that mix.
- Hyperparameters differ per setting (Table 11) and the selection set is not stated; Table 9 is
  explicitly a test-set grid.
- FCP seeds vary only planner training; the forward models are single runs, and the NIST/SpectraVerse
  predictors are retrained by the authors with no check against published numbers.
- The S@R4 metric is top-16 under static ranking; top-1 or MRR are not given, so the static forward
  results cannot be compared with any retrieval paper.

## Relevance to CASMI

What applies: we have no verification loop, so the planning problem itself does not transfer. Three
pieces do.

1. **Candidate-set geometry as a listwise correction.** The paper's evidence (geometry ablation) is
   that information in the K x K matrix of predicted-spectrum similarities, combined with any signal
   about some candidates, moves the ranking. In our setting the analogous signal is not lab feedback
   but other scorers (inverse fingerprint score, analog matches, a prior) on some candidates. A
   listwise reranker that sees predicted-spectrum similarity among the candidates could, for example,
   discount a rival whose high forward score is shared by many near-identical predicted spectra (the
   forward model cannot separate them) and spread inverse-model evidence across forward neighbours.
   This is an extrapolation; the paper tests only lab-feedback propagation.
2. **Zero-initialised residual correction on a static prior.** FCP's design (static score / learned
   temperature + zero-init correction, trained listwise with CE over all same-formula candidates) is
   a clean template for a ranker that starts as the forward model and learns only what the context adds.
   It is trained against all candidates in the set, which is what our scorers lack (no scorer is trained
   against serving rivals). FCP's features are scores only; ours could include structure.
3. **Cross-fitting.** Training the downstream model on forward predictions from a model that did not see
   those molecules, so training-time score errors match test-time errors. Our ranker features from F on
   its own training molecules would otherwise be optimistic; this is the standard remedy and the paper
   applies it explicitly.

What it says about our forward model: ICEBERG top-4 over ~780 same-formula candidates (MCES split,
Orbitrap, 3 CEs, half the decoys from a CLM) is 55.75% on SpectraVerse, MassFormer 11.17% (Sec. 5.1).
Generated decoys are part of the set, as in our serving rivals, though the protocol (top-4, random +
most-similar decoys, Orbitrap) differs from ours, so these numbers are not comparable with our RR .35.
They do support that a fragment-based forward model with contrastive finetuning is far ahead of a
binned graph transformer on same-formula candidate sets that include generated isomers.

What it predicts for us (extrapolation): the Table 10 numbers (feedback vs MCES Spearman 0.21-0.28,
even simulator to simulator) are consistent with our observation that many same-formula rivals are
not separable by spectra; spectral similarity is only loosely tied to structural distance among
isomers, so mid/far-Tanimoto rivals with high spectral similarity to the truth exist in numbers. The
paper's per-CE scores averaged with equal weight and top-100 peak truncation are the same kind of
evidence truncation we flagged in our own scorer; it does not test alternatives.

What we could do better: use measured spectral similarity among library spectra (allowed libraries)
to calibrate how predicted-spectrum geometry relates to real-spectrum geometry before trusting
propagation; and use structure (fingerprints, MCES to other candidates) alongside predicted-spectrum
geometry, which reviewer R1 asked for and the paper never tests.
