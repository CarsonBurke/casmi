# Separability Is Not Alignability: Representations for Spectrum-to-Molecule Retrieval

| | |
|---|---|
| Authors, venue, year | Karol Musielinski, Fanurs Chi-En Teh, Takahiko Koyama, Artur Dubrawski (CMU Auton Lab, U. Warsaw, Keio); NeurIPS 2026 workshop "Representations for the Physical Sciences"; arXiv v1 27 Oct 2026 (only version as of 2026-11-19); CC BY 4.0 |
| Links | arXiv 2610.37979 (https://arxiv.org/abs/2610.37979, HTML v1); code https://github.com/autonlab/msms-retrieval |
| Full text | [full/separability-alignability.md](full/separability-alignability.md) (verified arXiv HTML edition, references removed) |
| Task | inverse retrieval (audit of frozen-encoder alignment; improved contrastive baselines; simulated-spectrum pretraining) |
| Input → output | MS/MS spectrum (top 100 peaks + precursor, ion condition) → cosine or MaxSim score against a frozen MoLFormer embedding of each candidate SMILES → ranked MassSpecGym mass-based candidate list |

## Claim in one paragraph

The paper audits the "align two frozen foundation models" route to spectrum-to-molecule retrieval (MSAlign:
DreaMS spectrum encoder + frozen MoLFormer/ChemBERTa with small adapters) on MassSpecGym v1.5, MCES split,
mass-based candidate lists. Four findings. (1) Separability (same-molecule spectra cluster together) does not
imply alignability (between-molecule geometry matches the molecule tower): their own cross-condition JEPA encoder
(MS-JEPA) clusters molecules far better than DreaMS (silhouette +0.49 vs +0.28) yet retrieves worst when frozen
(MRR 0.121 vs 0.227; Table 3). A proposition shows such predictive objectives fix identity but not the metric.
(2) Cross-modal agreement between any spectrum and any molecule representation is low (mutual-kNN at most 0.099;
Fig. 3). (3) MSAlign's candidate-list InfoNCE learns a spectrum-independent prior over the benchmark's decoys:
a blind scorer that never sees the query spectrum recovers 52-66% of the model's gain over random (Table 4).
(4) What helps is paired data: end-to-end training makes spectrum pretraining nearly irrelevant (fresh encoder
0.232 MRR vs 0.243-0.255 pretrained), while pretraining on 98.2M simulated spectra (GLACIER + FraGNNet) of
5.88M leakage-filtered molecules doubles a fresh encoder's MRR to 0.463 (R@1 0.334) with MaxSim scoring, and
candidate negatives on top give 0.566 MRR / 0.425 R@1 (Table 1 right), part of which is again blind prior.

## Method

### Setting and score (Sec. 2, App. B.5)

- Frozen alignment: spectrum encoder f(s, a), molecule encoder g(m), adapters u, v into R^d.
  Score rho(s, m) = (1/tau) * <normalize(u(f(s,a))), normalize(v(g(m)))> (Eq. 1).
- MSAlign adapters as reproduced: Linear -> 2048, LayerNorm, GELU, dropout 0.2, Linear -> 1024, l2-normalize.
  Learned temperature, log-parameterized, init tau = 0.07, lr 1e-2, clamp tau >= 0.01.
- Spectrum adapter input = encoder output (1024-d DreaMS, 768-d MS-JEPA) concatenated with 128-d embeddings of
  conditions the encoder did not see: adduct + collision energy for DreaMS; CE + instrument for MS-JEPA variant (B);
  none for MS-JEPA (A). CE embedding: sin/cos at 16 log-spaced frequencies 0.01-10 rad/eV, validity bit, 2-layer MLP.
  Adduct and instrument are learned embeddings.
- Molecule towers: MoLFormer-XL-both-10pct (global vector = mean over attended tokens) and ChemBERTa-zinc-base-v1
  (<s> state), both 768-d, frozen, eval mode, read RDKit canonical isomeric SMILES.
- Trainable parameters with frozen encoders: 8.42M (DreaMS), 7.35M (MS-JEPA A), 7.90M (B).

### Spectrum encoders (Table 2, App. B.2-B.4, B.6)

| | DreaMS (reproduced) | MS-JEPA | fresh encoder |
|---|---|---|---|
| Blocks / width / heads / MLP | 7 / 1024 / 8 / 4096 | 8 / 768 / 12 / 3072 | same as MS-JEPA |
| Parameters | 95.5M | 64.1M trunk; 87.7M with aggregator (A) | 87.7M |
| Peaks | 60 (SSL), 100 (contrastive) | 100 | 100 |
| m/z encoding | fixed Fourier | fixed Fourier of m/z and neutral loss | as MS-JEPA |
| Conditioning | none in encoder | FiLM gains from adduct, charge, polarity | as MS-JEPA |
| Objective | masked m/z, then contrastive | JEPA cosine to EMA target | InfoNCE to MoLFormer |
| Data | GeMS-A10, ~24M spectra | MSG train, 175,536 spectra | MSG train, 194,119 spectra |

MS-JEPA / fresh encoder tokenization (App. B.2):
- Tokens: learned [CLS] + register tokens, the precursor (intensity set to 1.1), and the 100 most intense fragment
  peaks normalized to the base peak.
- Mass branch: fixed Fourier features of fragment m/z and of precursor-minus-fragment mass (12,000 features; periods
  1-1000 Da and 0.1-999.9 mDa), each through a shared mass MLP to 256-d.
- Intensity branch: four transforms (identity, square root, log, fraction of total fragment intensity) mapped to
  128-d. LayerNorm + linear fuse to a 768-d token plus a token-type embedding.
- 8 pre-norm blocks, layer scale 0.01, stochastic depth up to 0.1. Each block learns a per-head attention bias from
  pairwise mass differences (Fourier at 16 periods, 1 mDa-1 kDa), intensities and token types.
- FiLM: adduct, charge, polarity embeddings (128-d) scale each block's attention and MLP residuals by (1 + gamma);
  gain layer zero-initialized; conditions dropped (identity gain) with p = 0.1.

MS-JEPA objective (Sec. 3, Eq. 2, App. B.3):
- L_JEPA = E_m E_(C,t) [ 1 - cos( h_psi( Agg_{i in C}( f_theta(s_i, a_i), a_i ), a_t ), sg[ f_xi(s_t, a_t) ] ) ].
  f_xi is an EMA of f_theta (momentum 0.996 -> 1, cosine). Context C = 1 spectrum, or 3 when the molecule has >= 4
  condition groups; target from a different condition group (adduct, instrument family, CE).
- Aggregator: 22.0M params, 3 transformer blocks with a pooling token over context representations concatenated
  with their source conditions. Predictor: 3.7M params, two residual MLP blocks (width 1024) FiLM-modulated by the
  full target condition (adduct, charge, polarity, instrument, Fourier CE).
- Data: 16,294 eligible training molecules, 175,536 spectra ([M+H]+ and [M+Na]+), 5,510 with 3-context episodes.
- Training: AdamW 2e-4, 8-epoch warmup, cosine to 1e-6, layer-wise lr decay 0.9 (x0.5 more on the peak encoder),
  weight decay 0.04 -> 0.40, 160 epochs x 64 steps, 256 episodes/step, 4 A100, < 1 h. Checkpoint chosen by
  validation prediction MRR (true target among 64).
- Retrieval variants: (A) aggregator applied to one spectrum (K = 1) with its full source condition, adapter gets no
  conditions; (B) adapter gets the [CLS] token plus CE and instrument.

DreaMS retraining to remove test contamination (App. B.6): the released DreaMS contrastive stage uses MoNA, which
is a source of MassSpecGym spectra (so test spectra can be in it). Both stages are rerun:
- SSL on GeMS-A10 with the released configuration (8 H100, step 71,288).
- Contrastive stage on the MassSpecGym training fold only: Adam 3e-6, 32 anchors/step, cosine triplet margin 0.1,
  positives share InChIKey-14, negatives within 0.05 Da neutral mass, 100 peaks, 25,000 steps (step 24,000 used).
  Anchors restricted to [M+H]+ so mass-window negatives cannot be separated by adduct.
- Retrieval pads to the training peak budget because the released attention does not mask padded keys (the
  MIST padding-mask class of bug flagged by MassSpecGym in the Wild, here worked around).

### Losses (App. I, Eq. 4)

Per-GPU batch of n = 64 pairs; molecules compared by InChIKey-14; N_i = {i} plus every j with a different molecule.
- In-batch: L_batch = -(1/n) sum_i log( exp rho(s_i, m_i) / sum_{j in N_i} exp rho(s_i, m_j) ). One direction
  (spectrum -> molecule), same-molecule batch entries masked.
- Candidate: L_cand = -E[ log( exp rho(s, m*) / sum_{m' in K_128(s)} exp rho(s, m') ) ], K_128 = the truth plus 127
  molecules drawn uniformly without replacement from the query's official MassSpecGym mass-based list (<= 256),
  redrawn every step.
- Population optimum (Eq. 3/5): with negatives from proposal r, rho* = log p(m)/r(m) + log p(s|m)/p(s) + c(s).
  In-batch r = p (library marginal), so the prior term vanishes and rho estimates PMI. Candidate lists have r = q
  (decoy distribution) != p, so the model also learns A(m) = log p(m)/q(m), "is this a library compound or a decoy",
  which needs no spectrum.

Fine-grained MaxSim (App. B.4): spectrum side S(s) = global vector + last-layer precursor and fragment tokens
(<= 100), each with adapter conditions appended and passed through the spectrum adapter; molecule side T(m) =
MoLFormer last-layer token states (minus BOS/EOS/PAD/MASK, keeping UNK), each through the molecule adapter.
rho(s, m) = (1 / (tau |S(s)|)) * sum_{u in S(s)} max_{v in T(m)} <u, v>. Spectrum-to-molecule direction only
(FLARE uses both directions with atoms). Molecule tokens are SMILES tokens, not atoms.

### Shared training recipe (App. D)

- One spectrum per training molecule per epoch; 4 GPUs x 64 = 256 per step; 97 steps/epoch, 100 epochs (9,700 steps).
- Augmentation: drop each peak with p = 0.2 (keep >= 1), intensity x exp(0.3 eps), m/z x (1 + 5e-6 eps), eps ~ N(0,1);
  precursor untouched. Then top-k peaks, base-peak normalization.
- AdamW, adapters lr 1e-4, encoders 5e-6 to 5e-5 (pretrained) or 1e-4 (fresh), weight decay 0.02, 5% warmup,
  cosine to zero, clip 1, bf16 autocast with fp32 scores. Checkpoint chosen by validation MRR on official lists
  every 200 steps.

### Simulated-spectrum pretraining recipe (Sec. 6, App. J, App. K)

Molecule pool:
1. Pool MOSES, COCONUT, DSSTox, HMDB, MassSpecGym's 3.92M PubChem candidate structures and the 2.50M data-safe
   pretraining set of MassSpecGym in the Wild: 7,627,340 distinct canonical isomeric SMILES.
2. Remove, in order: same 2D connectivity as any MassSpecGym molecule (65,410); same Morgan or RDKit fingerprint as a
   test molecule (1,734); cannot form [M+H]+/[M+Na]+ or unstable on LC time scale (350,568; rules exclude no MSG
   molecule); not proven to be at MCES >= 10 from every test molecule (265,749; lower bounds or exact myopic MCES).
3. 6,943,879 remaining + 28,929 MassSpecGym molecules = 6.19M (InChIKey-14). Non-MSG molecules are hash-split
   98/1/1 and only the train part is used (6,064,935).
4. Drop every validation or test query and every molecule appearing in any validation/test mass- or formula-based
   candidate list: 187,223 molecules, 3.48M spectra (including 1,798 MSG training molecules).
5. Final: 5,877,712 molecules, 98.2M spectra (52.1M GLACIER, 46.1M FraGNNet).

Simulators:
- GLACIER: the authors' released non-contrastive checkpoint, "reported as trained on the official MassSpecGym split".
  Our GLACIER note flags that whether the MSG model touches NIST is not stated in the GLACIER paper.
- FraGNNet: retrained by these authors on the MassSpecGym training fold.
- Both simulate [M+H]+ only, at eight normalized collision energies (the medians of equal-count bins of training
  [M+H]+ NCE). Two simulators with different errors are used as domain randomization.

Sim-to-real corrections:
- GLACIER predicts sqrt intensities and its spectra are too flat: square them, drop peaks below 6.1e-4 of base peak
  (floor fit to real peak counts on energy-matched validation pairs). Mean peaks: 27.9 GLACIER, 29.9 FraGNNet,
  31.5 measured.
- Pool molecules are heavier than MSG: reweight sampling by 25-Da precursor bins (1-Wasserstein to measured precursor
  masses 38.4/34.7 Da -> 0.94 Da; bins absent from measured data, nearly all > 1000 Da, get zero weight). Each
  simulator gets half the sampling probability.
- Exact simulated m/z blurred by the same augmentation as real spectra (peak dropout 0.2, log-normal intensity
  sigma 0.3, 5 ppm jitter).
- Left uncorrected: one adduct, one instrument, eight energies, no noise or contaminant peaks.

Schedule: 46,000 steps of 256 simulated spectra (11.8M spectrum draws, i.e. about 12% of the 98.2M corpus seen
once; our arithmetic), shared optimizer, warmup + cosine over those steps; measured-validation every 2,000 steps
picks the checkpoint. That checkpoint initializes encoder, adapters and temperature; fine-tuning on the 25k measured
training molecules uses a fresh optimizer and schedule. Separate pretraining runs for global and MaxSim scoring.
In-batch negatives throughout pretraining; simulated pairs share identity when they share a store molecule.

## Data

- MassSpecGym v1.5, official MCES split: 194,119 / 19,429 / 17,556 train / val / test spectra from 25,046 / 3,386 /
  3,170 molecules (2,998 test InChIKey-14 blocks). Official mass-based lists including the truth, 12-256
  candidates (median 256); 66 invalid candidate entries dropped. Formula lists used only for the leakage audit.
- GeMS-A10 (~24M unlabeled spectra) for DreaMS SSL.
- Simulation pool includes HMDB and COCONUT (both allowed for us now; information only). The 2.50M Wild set contains
  HMDB. No NIST use by these authors; the GLACIER checkpoint's NIST status is unstated upstream (see glacier.md).
- Instruments in MSG: Orbitrap and QTOF; adducts [M+H]+ and [M+Na]+.

## Results

All numbers: MassSpecGym v1.5 test fold, MCES split, mass-based candidate lists (formula not given), MRR and
Recall@1; random MRR 0.024. One seed (42). 95% bootstrap CIs over test molecules in the appendix.

Frozen-geometry panel (Table 3; frozen encoders, in-batch MoLFormer adapter):

| Metric | DreaMS SSL | DreaMS contr. | MS-JEPA (agg) | MS-JEPA [CLS] |
|---|---|---|---|---|
| Same-molecule silhouette | +0.141 | +0.282 | +0.490 | +0.381 |
| kNN purity@10, normalized | 0.683 | 0.782 | 0.905 | 0.881 |
| Alignment (mean sq. same-molecule distance, lower better) | 0.510 | 0.448 | 0.142 | 0.277 |
| cos-Tanimoto Pearson (mass-only null 0.370) | 0.626 | 0.661 | 0.548 | - |
| Mutual-kNN to MoLFormer, k=10 | 0.091 | 0.090 | 0.033 | 0.037 |
| Linear CKA to MoLFormer | 0.265 | 0.209 | 0.260 | 0.241 |
| Frozen retrieval MRR | 0.227 | 0.227 | 0.121 | 0.170 |

Fig. 1(e) plots silhouette against mutual-kNN: the points run from upper left (DreaMS) to lower right (MS-JEPA), MRR
falling as separability rises. Fig. 3 (heat map, 9 representations, 2,994 test molecules): molecule-molecule
mutual-kNN 0.11-0.29 (Morgan-MiniMol 0.285, Morgan-MoLFormer 0.276); every spectrum-molecule pair <= 0.099; DreaMS
SSL vs contrastive 0.372; spectral entropy similarity with no learning reaches 0.076 against Morgan, 79% of DreaMS
SSL's 0.096. CKA gives a different ordering than mutual-kNN.

Adding a molecule-tower alignment term (VA-VAE style: cosine registration "mcos" + pairwise-similarity matching
"mdms"; App. H): MS-JEPA frozen MRR 0.105 -> 0.150 -> 0.192 (control, +mcos, +mdms); DreaMS 0.227 -> 0.230 (n.s.),
though DreaMS CKA to MoLFormer rises 0.203 -> 0.455. Alignment terms reduce silhouette.

Cosine-Tanimoto (App. F, Fig. 2): under DreaMS's similarity-balanced pair sampling the precursor-mass-only Fourier
null scores 0.370; under uniform pairs everything is 0.185-0.228 and the mass null 0.189. Fig. 2's bottom row shows
uniform pairs concentrate below Tanimoto 0.3.

Spectrum-blind control (Table 1 left / Table 4; frozen DreaMS contrastive; blind = rank each list by the expected
score over training spectra, using neither query spectrum nor its conditions):

| Tower | Negatives | MRR | Blind delta_0 (blind - random) | Spectral margin delta_s (full - blind) |
|---|---|---|---|---|
| ChemBERTa | in-batch | 0.147 | -0.004 | 0.127 |
| ChemBERTa | candidate | 0.211 | +0.122 | 0.064 |
| MoLFormer | in-batch | 0.227 | -0.006 | 0.209 |
| MoLFormer | candidate | 0.303 | +0.144 | 0.135 |

Candidate training raises blind MRR by 0.151 [0.125, 0.178] (MoLFormer) while full MRR rises 0.077; the spectral
margin falls by 0.074. Blind gain = 0.52 [0.45, 0.59] (MoLFormer) and 0.66 (ChemBERTa) of full MRR above random.

JESTR's candidate penalty reproduced (Table 5, App. I.1): published recipe JESTR-NR MRR 0.230, blind 0.118; the
penalty changes full MRR -0.004 and blind +0.005 (9 runs; "small and inconsistent"). JESTR-NR's blind 0.129 comes
94% from 153 molecules with >= 20 spectra; molecule-averaged blind MRR 0.043. With a simplified recipe the penalty
adds +0.056 blind and +0.013 full MRR; with w = 0.58 and decoys in the positives' BatchNorm batch, +0.068 blind /
+0.020 full. The penalty gradient was only 0.0059 of the InfoNCE gradient in the published recipe.

End-to-end and fresh encoders, real data only (Table 6a): DreaMS contrastive unfrozen 0.255 MRR / 0.144 R@1 (best
lr) vs 0.227 frozen; MS-JEPA (A) 0.243 / 0.128; MS-JEPA (B) 0.257 / 0.143 (not validation-selected); fresh encoder
0.232 / 0.124. Training longer on real data overfits: training loss falls from ln 64 to 0.02-0.07 and validation
peaks early; test shows no gain past 100 epochs.

Improved baselines (Table 1 right; MoLFormer frozen, end-to-end spectrum encoder):

| Training | Score | fresh MRR | fresh R@1 | MS-JEPA-init MRR | MS-JEPA-init R@1 |
|---|---|---|---|---|---|
| real | global | 0.232 | 0.124 | 0.243 | 0.128 |
| real | MaxSim | 0.241 | 0.130 | 0.234 | 0.129 |
| sim -> real | global | 0.369 | 0.229 | 0.374 | 0.238 |
| sim -> real | MaxSim | 0.463 | 0.334 | 0.476 | 0.341 |
| sim -> real | MaxSim + candidate negatives | 0.566 | 0.425 | 0.542 | 0.400 |

One-change deltas (Table 6b, MRR, 95% CI): sim pretraining with global scoring +0.137 [0.117, 0.157] (fresh);
MaxSim after sim +0.094 [0.075, 0.116]; MaxSim on real only +0.010 (n.s.); candidate negatives +0.103 [0.080,
0.128] full but +0.070 [0.057, 0.085] blind (blind MRR 0.013 -> 0.083). Simulated only, no measured fine-tuning:
global 0.236 / 0.140 (fresh), MaxSim 0.347 / 0.251, so simulated-only MaxSim already beats every real-only model;
sim-only global has higher R@1 but lower R@20 (-0.067) than real-only. Fine-tuning on measured spectra adds
0.114-0.132 MRR.

Inference cost: not reported. MaxSim runs MoLFormer token states on the fly for every candidate.

## Explicit answers

(a) Loss and negatives. InfoNCE (one direction, learned temperature) on cosine or MaxSim scores. Negatives: in-batch
(different InChIKey-14) for all pretraining and the main baselines; "candidate" = 127 uniform draws from the
query's official MSG mass-based list (PubChem structures within a mass window, not same-formula, not hard-mined).
DreaMS's contrastive stage uses triplets with negatives within 0.05 Da. Serving candidates (MSG mass lists) resemble
the candidate negatives exactly (same lists, same procedure), and the paper's point is that this match lets the
model learn the list's decoy prior. Simulated pretraining removes every val/test list member from the corpus, so it
does not see serving decoys.

(b) Spectrum read. Top 100 peaks by intensity plus the precursor, base-peak normalized, four intensity transforms
in parallel (identity, sqrt, log, fraction of total), fragment m/z and neutral loss as Fourier features. DreaMS SSL
reads 60 peaks. One spectrum per query; no multi-CE merging at retrieval. MS-JEPA's aggregator can pool up to 3
spectra from different conditions, but retrieval uses K = 1.

(c) Conditioning. MS-JEPA/fresh encoder: FiLM from adduct, charge, polarity. CE (Fourier) and instrument enter the
JEPA aggregator/predictor, and the adapter in variant (B). DreaMS: adduct and CE at the adapter. Simulated spectra
are [M+H]+ only, 8 NCEs, one simulated instrument.

(d) Protocol. MassSpecGym v1.5 (canonicalized SMILES, so the Wild canonicalization shortcut is closed), official
MCES split, mass-based track (formula not used anywhere in scoring, so the Wild Sec. 4.3 formula-leak rule is
respected). Sim corpus: simulators trained on the train fold only, structures filtered by connectivity, fingerprint
identity and proven MCES >= 10 to test, plus removal of all val/test list members: stricter than the Wild
recommendations. The decoy-prior shortcut the Wild audit left open is measured here with a spectrum-blind control.
Remaining caveat: the GLACIER checkpoint's training data is taken on its authors' word.

(e) Comparison. No MIST, MVP or FLARE runs. JESTR is retrained in-paper on the same protocol: JESTR-NR 0.230 MRR vs
the paper's fresh sim-pretrained MaxSim 0.463 (no candidate negatives). Against published clean mass-track R@1:
JESTR 15.13 (MSG leaderboard, v1 data), MIST + data-safe MIST-CF formula 26.64 (Wild Table 2), vs 33.4 here
(sim -> real MaxSim, in-batch) and 42.5 with candidate negatives. FLARE's 43.15 and MVP's mass-track numbers use
the true formula and are invalid on this track. Formula-track numbers (FLARE 22.66, MIST vFRIGID 53.76, ICEBERG
36.18) are a different, easier-candidate setting and not comparable. On this evidence it is the strongest leak-free
mass-track contrastive result we have notes for, with the caveat of one seed and a decoy-prior share in the
candidate-trained number.

## Limitations and caveats

Author concessions:
- One training seed; CIs cover test sampling only.
- The blind control does not isolate the prior term alone (the expected score also contains average PMI); the
  independence idealization behind Eq. 5 does not hold exactly for query-dependent lists.
- Simulated spectra keep sim-to-real gaps (one adduct, one instrument, no noise).

Our doubts:
- Only MRR and R@1 are tabulated; R@5/R@20 mostly absent, so comparison with HR@20 tables is limited.
- Rank ties favor the truth (rank = 1 + strictly higher). Reported as rare (<= 4 of 17,556 spectra per run).
- MaxSim gets separate pretraining runs from global scoring, so "MaxSim gains only after sim pretraining" compares
  two differently pretrained models; still a fair one-change comparison on the scorer.
- The sim-pretraining gain is from 5.9M molecules vs 25k; no curve over corpus size, simulator choice (GLACIER vs
  FraGNNet alone) or number of CEs, so which part of the recipe matters is unknown.
- The simulators were trained on MSG spectra, the same domain as the test set. Gains under a domain shift
  (different instrument, natural products) are untested.
- MS-JEPA is a fresh, small-data design; "pretraining is irrelevant" is shown for spectrum-only SSL at this scale, not
  for all spectrum pretraining.
- Workshop paper, first version, no peer review visible.

## Relevance to CASMI

What the paper shows that bears on our facts:
- **Training against serving rivals has a cost the paper measures.** Our facts say no scorer is trained against the
  rivals it meets at serving, and 75% of serving rivals are generated near-isomers. Eq. 3/5 says that candidate-list
  InfoNCE learns log p(m)/q(m) on top of the spectrum PMI. With our rivals, q is "generated near-isomer" and p is
  "DB compound", so training on serving-like rivals would partly learn "is this a DB structure", which needs no
  spectrum. That prior helps when the truth is in the DB and hurts when the truth is a generated structure (the
  novel-compound case the target design wants to cover). Inference: keep the PMI term (in-batch or simulated
  negatives) and the DB-vs-generated prior as separate, separately calibrated terms. Every candidate-trained scorer
  should report a spectrum-blind control (rank by E_s[rho(s, m)] over training spectra); this is cheap with our
  stores.
- **Simulated paired data is the largest lever measured here.** On a leak-free MCES split, 98M spectra from two
  simulators doubled a fresh encoder's MRR, and simulated-only MaxSim (0.347) beat every real-only model.
  Extrapolation: our forward model F and any ICEBERG/GLACIER-class simulator could generate spectra for the
  COCONUT/LOTUS/PubChem structures in our candidate DB to pretrain the inverse tower. Also, unlike this paper, we
  could include generated near-isomers, so the inverse model sees PMI supervision on exactly the rivals it meets
  (in-batch over simulated pairs gives r = p over the simulated pool, avoiding the decoy-prior term). Untested here:
  whether simulated near-isomer spectra carry enough differential signal; F's own measured near-isomer failure (RR
  .35, losing at mid/far Tanimoto) suggests simulator errors there would be learned too.
- **Fine-grained (token-level) scoring needs data.** MaxSim adds nothing on 25k real molecules and +0.094-0.10 MRR
  after simulated pretraining. If we build peak-to-substructure late interaction, expect it to pay only with a large
  paired corpus.
- **Sim-to-real recipe details worth copying:** square GLACIER sqrt intensities and apply a base-peak floor fit to
  real peak counts; reweight the simulated pool by precursor-mass bins to match the target mass distribution; blur
  exact m/z with the same augmentation as real data; two simulators as domain randomization; strict MCES-proven
  test exclusion plus removal of all evaluation candidate-list members.
- **Spectrum reading.** Top-100 peaks, base-peak normalized, four intensity transforms in parallel. This lets the
  model choose its intensity weighting instead of fixing sqrt. Bears on our truncation fact (one scorer reads the
  first CE and ~68% of sqrt-intensity weight): this paper also reads one spectrum, so it does not test multi-CE;
  the MS-JEPA aggregator (set transformer over spectra with their conditions) is one ready design for pooling
  several CEs, unevaluated for retrieval.
- **Spectrum SSL pretraining.** Retrained DreaMS adds about +0.02 MRR over a fresh encoder once trained end-to-end;
  a cross-condition JEPA encoder separates molecules best and retrieves worst frozen. Prediction for us: spending
  compute on spectrum-only pretraining is low value next to simulated paired data. Clustering quality (silhouette,
  purity) is not a proxy for retrieval quality and should not be used as a model-selection diagnostic.
- **Diagnostics caution.** Cosine-Tanimoto correlations under similarity-balanced sampling are inflated, and a
  precursor-mass-only representation gets 0.37. Any "embedding tracks Tanimoto" diagnostic we use should be run on
  same-formula pairs or with a mass null.
- **Near-isomers.** The paper notes some isomers give near-identical spectra (one source of non-bijectivity) but
  does not quantify it on its candidate sets. Our replicate-fidelity finding is consistent with its argument that
  the spectrum-to-molecule map is lossy, which is the case where a prior term is needed; the paper's point is to
  measure that term rather than let it enter unseen.
