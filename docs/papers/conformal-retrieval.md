# Conformal retrieval: Reliable Molecular Retrieval from Mass Spectra using Conformal Prediction

| | |
|---|---|
| Authors, venue, year | Rakhshaninejad, De Waele, Jürgens, Waegeman (Ghent University, University of Antwerp); bioRxiv v1, 16 Mar 2026, CC BY 4.0; published in J. Chem. Inf. Model. 2026 (doi 10.1021/acs.jcim.6c00727, not obtained) |
| Links | DOI 10.64898/2026.03.12.711424 (bioRxiv); code https://github.com/moranej/ms-cp |
| Full text | [full/conformal-retrieval.md](full/conformal-retrieval.md) (main + supplement, PDF edition of bioRxiv v1) |
| Task | inverse retrieval: set-valued prediction with coverage guarantees |
| Input → output | MS/MS spectrum + candidate set + softmax scores → prediction set of candidates that contains the truth with probability ≥ 1 - alpha |

## Claim in one paragraph

Split conformal prediction is wrapped around a fingerprint-retrieval MLP on MassSpecGym to return candidate sets with
90% coverage. When calibration and test are exchangeable and the model generalizes (random split, S1), sets are tiny:
1.5-3.1 candidates, 2-4% of the list. Under the structure-disjoint MCES split (S2, S3), top-1 falls to about 10%, the
softmax goes flat, and every nonconformity score must keep over 80% of the candidates to hold coverage (Table 3).
Coverage drops below target when calibration and test molecule clusters differ (S3). Among the conditioning variables
for group-conditional (Mondrian-style) conformal prediction, the model's own max softmax probability is the best
difficulty proxy: lowest coverage gap (MACG) across groups in almost every setting. Precursor mass, candidate-set size
and candidate-set similarity are worse.

## Method

### Retriever (Sec. 2.1)

- The same MLP family as [selective-retrieval.md](selective-retrieval.md) and the De Waele et al. loss paper
  ([retrieval-loss-tradeoff.md](retrieval-loss-tradeoff.md)): binned spectrum → predicted fingerprint f(x).
- Score: s(x, c) = cos(f(x), phi(c)), with phi(c) the binary candidate fingerprint.
- Training: listwise rank cross-entropy with temperature scaling and dropout.
- Probabilities: pi(c | x) = softmax over A(x) of s(x, c). Eq. 5 shows no temperature at inference; whether the
  training temperature is reused is not stated in the text I read.

### Nonconformity scores (Sec. 2.3)

- LAC: r(x, c) = 1 - pi(c | x).
- APS: cumulative softmax mass of all candidates ranked at or above c (deterministic version, no randomization).
- RAPS: APS plus a penalty lambda × max(0, rank(c) - k_reg). lambda is chosen from {.001, .01, .1, .2, .5}, with k_reg
  tuned on 1,000 held-out calibration samples.
- Split-conformal threshold: q = the ceil((n+1)(1-alpha))/n empirical quantile of calibration scores. The set is
  C(x) = {c : r(x, c) ≤ q}, with 1 - alpha = 0.9.

### Conditional variants (Sec. 2.4)

Conditioning variables:
- precursor mass;
- candidate-set size |A(x)|;
- max softmax probability;
- mean pairwise Tanimoto within the candidate set (candidate-set similarity).
The softmax gap is dropped because its Spearman correlation with max softmax is .98.

Two ways to form groups:
- **CCCP (cluster-conditional CP):** agglomerative clustering of the calibration data on one conditioning variable
  into G ∈ {10, 20, 30, 40, 50} groups. A separate threshold is set per group, and a test point uses its group's
  threshold.
- **CCP-NN:** the threshold comes from the K ∈ {100, ..., 500} calibration points nearest in the conditioning
  variable.

Metrics:
- coverage;
- average set size and average relative size |C(x)| / |A(x)|;
- MACG = mean over groups of |coverage_g - (1 - alpha)|.

## Data

MassSpecGym: 231,104 spectra. The paper says 31,602 unique structures; MassSpecGym's own count is 28,929. Candidates
are mass-based, up to 256 per query, with the truth included.

Scenarios (Table 1):
- **S1:** random IID split of all spectra (train 73.6%). Molecules leak across splits.
- **S2:** train/validation are the cluster-disjoint MCES folds. Calibration and test are a random split of the MCES
  test fold, so they are exchangeable with each other but novel to the model.
- **S3:** the same model as S2, but calibration and test are cluster-disjoint from each other.

No NIST.

## Results

### Retrieval baseline (Table 2)

| Scenario | Top-1 | Top-5 | Top-20 | Avg rank | Avg cands | Avg max softmax | Avg softmax gap |
|---|---|---|---|---|---|---|---|
| S1 | .871 | .929 | .964 | 3.66 | 211.59 | .724 | .673 |
| S2 | .100 | .204 | .403 | 61.67 | 168.17 | .306 | .188 |
| S3 | .101 | .202 | .386 | 63.92 | 167.54 | .307 | .194 |

The S1 numbers reflect leakage under a random split, not retrieval skill. S2/S3 top-1 of .10 with mass candidates is
far below the mass-track inverse SOTA on MassSpecGym (MIST with MIST-CF 26.64%; MVP reports 36.0; see
[massspecgym-leaderboard.md](massspecgym-leaderboard.md)). It is also below forward-model retrieval (GLACIER 69.69%,
ICEBERG 2.0 63.95%; [glacier.md](glacier.md)). Protocols differ in detail, since their S2/S3 test is a part of the
MCES test fold.

### Marginal CP at 1 - alpha = 0.9 (Table 3: coverage, average set size, relative size %)

| Scenario | LAC | APS | RAPS |
|---|---|---|---|
| S1 | .901, 1.6, 2.1 | .900, 1.5, 1.7 | .917, 3.1, 3.5 |
| S2 | .899, 132.9, 82.3 | .898, 134.9, 81.1 | .902, 125.8, 83.2 |
| S3 | .884, 130.5, 81.8 | .881, 132.8, 80.6 | .895, 127.0, 82.3 |

Coverage holds in S1/S2 and fails in S3 (about .88-.895). RAPS is the most robust to the shift.

### Conditioning variables (Sec. 3.3-3.5, figures and Table S1)

- **Correlations (S1):**
  - set size vs precursor mass -.50;
  - set size vs max softmax -.02;
  - max softmax vs mass -.26.
  In S2/S3, set size vs max softmax is -.17.
- **Max softmax gives the lowest MACG almost everywhere:**
  - S1, CCCP, G = 10: LAC and APS .009. Sets are 6.2 candidates (4.4%) for LAC and 54.5 candidates (25.3%) for APS.
    RAPS has MACG .049 with 9.1 candidates (7.1%).
  - S3: CCCP .028 / .030 / .056 and CCP-NN .035 / .024 / .030 (LAC / APS / RAPS).
- **Other variables are worse:**
  - candidate-set similarity is worst (S1 APS .153; S3 APS .093);
  - precursor mass: S1 .015 / .020, S3 .053-.070;
  - candidate-set size: S3 .065-.069.
- **CCCP versus CCP-NN:** CCCP is better when calibration matches test; CCP-NN is better under shift. G = 10 is best
  among the cluster counts.
- **Cost of conditioning:** conditional CP enlarges the sets in S1. Table S1 (mean conditional coverage) shows CCP-NN
  overcovers in S1 (about .96).

Inference cost: conformal calibration is a quantile over stored scores; it needs no extra model passes.

## Limitations and caveats

Author concessions:
- the scenarios are controlled extremes;
- a weak retriever (they note JESTR and MVP are stronger);
- MassSpecGym cannot cover all real shifts;
- the guarantees are marginal and need exchangeability, which S3 breaks.

My doubts:
- The S1 split leaks molecules, so its tiny sets say nothing about novel compounds.
- The structure count (31,602) does not match MassSpecGym (28,929), and the split proportions in S2/S3 are not fully
  specified.
- Only one retriever. Conditional coverage is measured over groups built from the same variable used to condition,
  which favours that variable somewhat.
- There is no comparison of set size against a simple "keep top-k" baseline at equal coverage in S2/S3.

## Relevance to CASMI

What the paper shows:
- A scorer's own normalized confidence (max softmax over the candidate list) is the best available grouping variable
  for "how hard is this query". It beats exogenous properties like precursor mass, candidate count or candidate-set
  similarity.
- When the scorer fails to generalize, the softmax goes flat (mean max .31 vs .72) and no post-hoc calibration
  recovers a useful set.

Inference for us:
- **Arbitration between two scorers per query.** The relevant per-query signal is each scorer's max-p (or entropy,
  per [selective-retrieval.md](selective-retrieval.md)) over the same candidate window, at a calibrated temperature.
  A Mondrian-style calibration on max-p bins (G about 10) can give per-bin estimates of P(top-1 correct) for each
  scorer. Then pick or weight the scorer whose binned reliability is higher for that query. This uses calibration
  data where both scorers rank the same windows, which our validation folds provide. The paper does not test
  two-scorer arbitration; it only shows max-p is the most informative difficulty variable for one scorer.
- **Shift matters.** The S3 coverage loss shows calibration fitted on one structure distribution does not transfer to
  another. The hidden set is NP on timsTOF. Calibration and gating fitted on MassSpecGym-like or drug-like validation
  data will be miscalibrated for it. Fit on the closest data we have (NP examples, competition-labelled spectra) and
  prefer CCP-NN-style local calibration, which degrades less under shift.
- **Candidate-set similarity is a poor difficulty proxy.** Near-isomer-dense windows (ours) might look hard by
  Tanimoto, but per this paper the scorer's own flatness says more. That is an extrapolation, since their candidate
  sets are database mass windows, not generated isomers.
- **Prediction sets for MRR@25.** Conformal sets at 90% coverage in the novel-structure regime keep over 80% of
  candidates, so they are not usable as a filter before a second scorer. Prefer soft gating to hard set-based pruning.
