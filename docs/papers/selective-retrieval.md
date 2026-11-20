# Selective retrieval: When should we trust the annotation? Selective prediction for molecular structure retrieval from mass spectra

| | |
|---|---|
| Authors, venue, year | Jürgens, De Waele, Rakhshaninejad, Waegeman (Ghent University, University of Antwerp); arXiv 2603.10950 v2, 10 Aug 2026 (v1 11 Mar 2026) |
| Links | https://arxiv.org/abs/2603.10950 (v2 HTML https://arxiv.org/html/2603.10950v2); code https://github.com/mkjuergens/Selective-MSMS; Zenodo 10.5281/zenodo.19108280 |
| Full text | [full/selective-retrieval.md](full/selective-retrieval.md) (source-audited HTML edition of v2; equations as LaTeX source) |
| Task | inverse retrieval: uncertainty quantification, selective prediction, risk control |
| Input → output | MS/MS spectrum + candidate set → ranked candidates plus a scalar confidence; abstain if the confidence is below a calibrated threshold |

## Claim in one paragraph

A spectrum-to-fingerprint retriever ranks MassSpecGym formula candidates. The question is which scalar best predicts
whether its top-k hit is correct. The paper compares about a dozen scores:
- first-order retrieval scores: max softmax probability, score gap;
- second-order uncertainties from ensembles, MC dropout and Laplace, at the fingerprint-bit level and the retrieval
  level;
- distance-based OOD scores;
- candidate-set size.
It uses risk-coverage curves (relAURC) and then calibrates an abstention threshold with distribution-free selective
risk control (SGR). Its main result: scores defined at the retrieval level dominate (the softmax distribution over
candidates: its entropy, its max, rank variance). Bit-level fingerprint uncertainty and embedding-distance OOD scores
are near random (relAURC about .9-.98, where 1 is random), even though those are the usual uncertainty tools.
For top-1 the best single score is the retrieval-level total entropy of the averaged softmax for the MLP (relAURC
.347, Table 3) and max softmax for the transformer (.356; its entropy is .365, Table 4). For the MLP at top-20, rank
variance across ensemble members is best (.322). Logistic combination of all features does not help top-1 but helps
top-5/20 (Table 8).

## Method

### Base retrievers (Sec. 4.1, App. B)

- **MLP**:
  - input: the spectrum binned at 0.1 Da (10,050 dims);
  - three fully connected layers of width 1024 with GeLU, LayerNorm and dropout 0.3;
  - output: a sigmoid over 4096 Morgan bits (radius 2).
- **Transformer**: top peaks as tokens with sinusoidal m/z and intensity encodings; same fingerprint output.
- **Losses** (two variants):
  - focal loss on bits, gamma = 2, lr 3e-4;
  - listwise ranking loss over the candidate set (the De Waele et al. retrieval-loss paper; see
    [retrieval-loss-tradeoff.md](retrieval-loss-tradeoff.md)):
    l(x) = -log softmax_T(cos(theta(x), c_true)) over j in C(x), with
    softmax_T(s_j) = exp(s_j / T) / sum_k exp(s_k / T) and T = 0.003, lr 1e-4.
- Training: Adam, batch 64, gradient clip 1.0, up to 50 epochs, model selected by validation Hit@20.
- **Second-order posteriors**:
  - Deep Ensemble of S = 5 members (seeds 42-46);
  - MC Dropout with S = 50 passes;
  - last-layer diagonal Laplace with S = 50 samples.

### Confidence scores (Sec. 3)

With candidate scores s_j = cos(theta, c_j) and p_j = softmax_T(s)_j:

- conf = max_j p_j (maximum softmax probability).
- gap = s_(1) - s_(2), on pre-softmax scores.
- Retrieval-level entropy decomposition over the S posterior samples p^(r):
  - total = -H(mean_r p^(r));
  - aleatoric = -mean_r H(p^(r));
  - epistemic = total - aleatoric (mutual information, sign-flipped so higher means more confident).
- Bit-level decomposition: the same total/aleatoric/epistemic split computed per Bernoulli fingerprint bit and summed
  over bits.
- Rank variance: variance of candidate ranks across the S samples, over the top-K set.
- Distance-based: kNN distance (k = 100) and Mahalanobis distance of the 1024-dim penultimate embedding to the
  training set.
- |C|: candidate-set size.

### Evaluation

- Loss per query: l_k = 1 if the truth is not in the top k (k = 1, 5, 20).
- AURC = area under the risk-coverage curve. relAURC = (AURC - AURC_oracle) / (AURC_random - AURC_oracle), so 0 is
  the oracle and 1 is random abstention.
- SGR (selection with guaranteed risk, Geifman and El-Yaniv): binary search on the threshold with a Clopper-Pearson
  upper bound, delta = 0.001. The test set is split into calibration and evaluation halves.

## Data

- MassSpecGym, MCES split: 194,119 train / 19,429 validation / 17,556 test spectra.
- Candidates: formula-matched MassSpecGym candidates, capped at 256 (the "bonus" track), truth always included.
  App. Table 9 also has uncapped formula pools (59% of pools exceed 256; some exceed 20,000) and the mass-based
  capped set.
- No NIST. MassSpecGym includes GNPS-derived records (allowed for us).

## Results

### Retrieval accuracy (Table 2, Hit@1 / 5 / 20, %, formula ≤ 256)

| Model | Hit@1 | Hit@5 | Hit@20 |
|---|---|---|---|
| MLP focal, Deep Ensemble | 11.43 | 23.80 | 42.36 |
| MLP ranking, Deep Ensemble aggregate | 13.12 | 27.29 | 47.57 |
| Transformer, average single member | 14.77 | 31.28 | 52.69 |
| Transformer, Deep Ensemble aggregate | 17.44 | 35.64 | 57.02 |

These are weak retrievers next to the inverse SOTA on the same bonus protocol (FLARE 22.66 formula HR@1; see
[retrieval-loss-tradeoff.md](retrieval-loss-tradeoff.md) and [massspecgym-leaderboard.md](massspecgym-leaderboard.md)),
and far below forward-model retrieval (ICEBERG 2.0 44.35%, GLACIER 48.49% formula top-1;
[glacier.md](glacier.md), Table 1 there). The paper does not claim accuracy; it studies confidence.

### Which score predicts correctness (Table 3, MLP ranking Deep Ensemble, relAURC, lower is better)

| Score | l1 | l5 | l20 |
|---|---|---|---|
| conf (max softmax) | .366 | .406 | .498 |
| gap | .439 | .576 | .696 |
| retrieval total | **.347** | .323 | .359 |
| retrieval aleatoric | .364 | .351 | .407 |
| retrieval epistemic | .438 | .455 | .485 |
| rank variance K=1 | .473 | .448 | .469 |
| rank variance K=5 | .498 | .373 | **.322** |
| rank variance K=20 | .524 | .410 | .324 |
| bit total | .917 | .927 | .911 |
| bit epistemic | .939 | .957 | .971 |
| kNN distance | .985 | .915 | .929 |
| Mahalanobis | .977 | .928 | .893 |
| abs(C) | .548 | .453 | .390 |

Transformer (Tables 4/6), relAURC l1 / l5 / l20:
- conf .356 / .367 / .420;
- gap .384 / .513 / .606;
- retrieval total .365 / .317 / .320;
- retrieval aleatoric .377 / .342 / .369;
- retrieval epistemic .501 / .542 / .591;
- bit-level scores about .91-.97;
- abs(C) .634 / .549 / .484.

Other results:

- **Raw AURC for l1, MLP (Fig. 3):** random .872, oracle .602, retrieval total .696, conf .720, gap .750.
- **Candidate-set size (Fig. 4):**
  - pools with |C| < 256: random .813, oracle .506, conf .604;
  - pools at the cap |C| = 256: random .930, oracle .744, conf .854, gap .867.
  Large pools are harder, and every score moves toward random there.
- **Spearman correlations between scores:**
  - retrieval total vs conf .84;
  - retrieval total vs aleatoric .95;
  - gap vs conf .69;
  - bit-level vs retrieval-level ≤ .16.
  Bit uncertainty measures something unrelated to ranking correctness.
- **Risk control (Fig. 5, MLP, SGR at target risk r* = 0.5):** guaranteed coverage 11.3% (Hit@1), 37.3% (Hit@5),
  86.5% (Hit@20).
- **Risk control, transformer (Table 7):** at r* = 0.5, 18.25% / 55.80% / 99.97%; at r* = 0.2, 5.14% / 14.99% /
  42.48%.
- **Feature combination (Table 8):** logistic regression (COSMIC-like) on these features:
  - s_(1), gap, the boundary gap at rank K, log|C|, conf, entropy, rank variance, the uncertainties;
  - fingerprint cardinalities, precursor m/z, peak count.
  The model is fit on the validation fold, with features at T = 0.003. Delta = relAURC(best single) -
  relAURC(combination), so positive favours the combination:
  - MLP: K1 .347 vs .362 (-0.014); K5 .323 vs .306 (+0.017); K20 .322 (rank variance K=5) vs .277 (+0.045);
  - transformer: K1 .356 (conf) vs .363 (-0.007); K5 .317 vs .297 (+0.019); K20 .320 vs .275 (+0.044).
  So the combination is slightly worse at top-1 and better at larger K.
- **Temperature (Fig. 11):** the softmax used for scoring has its best relAURC near the training T for Hit@1. Larger
  K prefers a higher T, that is, a flatter distribution that weighs more of the list.
- **Candidate regimes (Tables 9-10), Hit@1 / 5 / 20:**
  - MLP formula, paired-capped: 13.19 / 27.64 / 47.68;
  - MLP formula, uncapped: 11.53 / 22.97 / 40.09;
  - transformer formula, capped: 17.82 / 35.93 / 56.88;
  - transformer formula, uncapped: 14.74 / 28.77 / 47.65;
  - MLP mass, capped: 14.06 / 27.65 / 45.22.
  Retrieval total stays the best score in all regimes. With mass candidates the relAURCs are weaker (.479 / .459 /
  .531) and |C| becomes uninformative (about .97-1.02).
- **Inference cost:** the first-order scores need one forward pass. Ensembles cost S passes (5 to 50). No timings
  are given.

## Limitations and caveats

Author concessions:
- one benchmark (MassSpecGym), with the truth always in the candidate set;
- weak base models;
- test-set halves reused for calibration;
- SGR guarantees hold only under exchangeability.

My doubts:
- With S = 5 ensemble members, epistemic estimates are noisy. Part of the weakness of the epistemic scores may come
  from that, not from the concept.
- The distance-based OOD scores are computed in a penultimate space trained for bit prediction. They do not show that
  OOD signals are useless in a retrieval-trained joint embedding.
- Truncating at 256 candidates changes difficulty in a way the paper shows matters (Fig. 4). Our windows are uncapped
  and contain generated near-isomers, a regime they do not test.
- The relAURC values are for one retriever family. Rankings between scores may differ for a forward-model
  likelihood, whose score scale is not a cosine with fixed temperature.

## Relevance to CASMI

What the paper shows:
- For a candidate-ranking scorer, the best per-query predictor of top-1 correctness is the shape of its own
  normalized distribution over the candidate list: the entropy, or the max probability, of softmax_T(scores). The
  pre-softmax top-two gap is clearly worse for top-k with k > 1. Fingerprint-bit uncertainty and embedding-space
  novelty are near useless.
- Every signal weakens in big candidate pools.

Inference for us:
- **Arbitrating two scorers per query** (for example forward F versus the inverse model):
  - convert each scorer's scores over the same candidate window into a distribution at a temperature fitted on
    validation for top-1 NLL;
  - compute entropy and max-p per scorer per query;
  - gate or weight with a small logistic model on the per-scorer entropies, max-p, log|C| and the agreement between
    the two top-1s.
  Table 8 predicts the gate helps more for MRR@25-style lists (K > 1) than for top-1 alone. MRR@25 rewards ranks 2-25,
  so a gate is worth testing; the paper does not test two-scorer arbitration.
  - Their temperature result (Fig. 11) says the best calibration temperature depends on K. For MRR, fit T on MRR,
    not on top-1.
- **Ensemble disagreement:** rank variance across members (or between two scorers) is a strong top-20 signal
  (.322-.324). Disagreement between F and the inverse model over the top-25 ranks is a natural analogue. That is an
  extrapolation.
- **Near-isomers:** 75% of our serving rivals are generated near-isomers. Near-isomers make the distribution flat
  where no scorer can separate them. Extrapolating Fig. 4, confidence signals will compress toward random in exactly
  those windows. Low entropy is then a good marker for "trust the scorer". High entropy over a near-isomer cluster
  tells us to fall back to a prior (database occurrence, source frequency). It does not tell us which scorer to
  believe. Entropy should be computed over structure clusters as well as over candidates, so that a mass spread over
  indistinguishable isomers is not read as scorer uncertainty. That is our design idea, not the paper's.
- **What not to adopt:** bit-level fingerprint uncertainty or kNN/Mahalanobis distance as gating features. The
  evidence here says they carry almost no information about ranking correctness (Spearman ≤ .16 with the retrieval
  scores; relAURC ≥ .89).
