---
date: 2026-11-19
line: legacy
arm: toy-synth-the-f-world-search-and-verification-against-a
status: legacy
result: unknown
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 14288 at b2b89c7b
---
### toy-synth: the F-world, search and verification against a known simulator (2026-11-19, completed; red-teamed)

**Question** (lead redirect of toy T-C). Make the real forward model F (f0) the simulator, and its spectra of real
NP structures the truths. That gives an exact verifier. Do ranking and search reach the world's identifiability
ceiling when verification is perfect? This separates "the scorer is wrong" from "the search or writer fails" on the
never-listed line (w0 reach 0/65; verifier-guided editing killed at real F RR .379 < .5, 21421).

**World W(N)** (`casmi.one.fworld`).
- Truth G and each real acquisition give F's item distribution (f0 step 4737, EMA).
- A world spectrum is N ions: Binomial(N, .2) of them are uniform noise ions, and the rest are drawn from F's items,
  merged per m/z with one Gaussian centroid error at F's width. The 128 heaviest peaks are kept, with w = n/N.
- The verifier is F's likelihood with a constant noise gate and zero offset, which is the world's Bayes rule
  (unit-tested against the direct formula).
- Calibration: real replicate cosine median .98 (q25 .90; riken .82). The F-world reaches .93 at N = 300, so the
  realistic N is 300 or more.
- Rows: 686 clean-z queries, each truth plus:
  - **near:** arm A's written structures, 141,859, the rows 21421 read. They are mostly far from the truth: median
    Morgan Tanimoto .21, and 97% below .45 (shard-0 queries).
  - **bucket:** up to 255 DB same-formula rivals, 125,544.

**R1, ceiling on fixed lists** (RR@25; every row read through one path):

| set | real f0@4737 | real f0@23067 | world N=10 | N=30 | N=100 | N=300 |
|---|---|---|---|---|---|---|
| near | .382 | .410 | .871 | .962 | .988 | .998 |
| bucket | .705 | .723 | .982 | .996 | .998 | 1.0 |

- In the F-world, A's written rivals separate almost always at realistic N. Predicted .75 [.5, .9]; the outcome was
  well above it.
- This says the rivals are far and f0 is decisive on them. It does not say whether reality's channel separates them.
  The real .38 is either F's error or a narrower real channel; R1 cannot tell which.

**R1b, stability.**
- A verifier 18k steps later in the same run (f0@23067) judging the f0@4737 world: near RR .953 at N = 300, bucket
  .999. Predicted .65.
- In reality the later checkpoint gains +.03 (.382 to .410; predicted .40).
- Stability holds on far rivals only. On search-pool rivals, the two checkpoints disagree (one says rival >= truth,
  the other not) on this share of rivals, by Tanimoto to the truth (R2's shard-0 pool, 855k rivals):

  | Tanimoto band | < .3 | .3-.45 | .45-.6 | .6-.8 | >= .8 |
  |---|---|---|---|---|---|
  | disagreement | .002 | .022 | .070 | .121 | .112 |

- So R1b does not show that f0's near-isomer distinctions are stable. Checkpoint variance at close Tanimoto is large,
  and ensembling may help there. The pre-registered "systematic, not fixed by ensembling" reading is withdrawn.

**R2, search under the exact verifier** (`casmi.one.fsearch`).
- Queries: 120 clean-z queries whose truth A never wrote.
- World: N = 300, one replicate.
- Start: A's top 8 by the verifier.
- Moves: formula-preserving one-edit isomers (`casmi.generate.isomers`); beam 8 (best-so-far), depth 6, about 8k
  products a query.
- Final list: visited plus A's written set, ranked by the guide.
- Truth, list and product scores all go through `Verifier` (8664425). Before, the truth and near rows came from the
  fread read; 10 of 120 truths moved by more than .01 nats (max .95), changing 3 queries' miss category.

| guide | reach r1 | r6 | RR | RR if found | found first | misses with a rival >= truth |
|---|---|---|---|---|---|---|
| greedy Tanimoto beam ("oracle") | .158 | .483 | - | - | - | - |
| random | .158 | .158 | - | - | - | - |
| exact verifier | .158 | .450 | .388 | .917 | .81 | .045 (3/66) |
| cross verifier (f0@23067, R2x) | .150 | .400 | .153 | .605 | .29 | .26 |

- The "oracle" is a greedy beam on Tanimoto to the truth: a heuristic, not a bound on reach. Exact reach is .93 of
  it, and 52 of the exact arm's 54 hits are also its hits.
- Round 1 (.158) is the one-edit reach of A's top 8.
- The random arm freezes, because its fixed random scores keep the same beam, so it measures round 1 only.
- Predictions missed upward: verifier .12, oracle .25.

**R2x/R2sel, an imperfect verifier.**
- With the cross verifier guiding and ranking, RR falls from .388 to .153 (D = .235, the pre-registered "between"
  band). Reach falls only from .45 to .40.
- R2sel rescores the exact arm's visited set with the cross verifier (shard 0, 60 queries): RR if found .659,
  against .641 when the cross verifier ranks its own pool. The guide selecting its own errors is small here.
- Pool against list, size-matched (shard 0; per query, 20 draws of as many pool rivals as its near list has, about
  221): the share of queries with any rival >= the truth under the cross verifier is .24 in the pool against .05 in
  the near list (about 4.8x). Under the exact verifier it is .054 against 0.
- Pool rivals are harder than list rivals even within one Tanimoto band (below .3: cross .004 in the pool, .0001 in
  the list). Why the pool is harder is not identified.

**Verdict** (scope: the F-world, clean-z, one replicate, 120 queries, A's starts, the isomer move set, beam 8 /
depth 6):
1. **Both search and verification lose; reach is the larger loss here.**
   - Under the exact verifier, the RR lost to truths not reached is .917 to .388.
   - Replacing the exact verifier by a same-run checkpoint costs .388 to .153.
   - Ranking is not the problem under exact verification: found truths are first 81% of the time, and 3 of 66 misses
     have a rival >= the truth.
   - The 21421 kill holds for f0 as a verifier. It does not refute verifier-guided editing as a design, but this toy
     cannot price that design in reality.
2. **Verifier quality must be measured on search pools.** A verifier at .953 on A's fixed list keeps 40% of the
   search's RR. Its per-query error rate in a size-matched search pool is about 4.8x its rate on the list. Use
   `fsearch rescore` on a search pool as the verifier metric, not fixed-list RR.
3. **R1 does not decide between F's error and the real channel** as the cause of the real .38. The channel-ceiling
   alternative stays open; toy-observe's replicate measurements are the evidence for the real channel.

**Design decisions this changes** (from the pre-registered rules):
- **R2 rule** (verifier reach >= .7x oracle, so "fund F fidelity"): it is replaced by "fund both". Move-set and search
  reach are the larger loss (.53 of RR). Verifier fidelity is the second (.235), and is measured on search pools.
  Since the oracle is a heuristic, .93 is not a reach-efficiency claim.
- **R1b rule** ("systematic; neither more training nor ensembling fixes it"): withdrawn. Stability holds on far
  rivals only. Checkpoint ensembles or disagreement penalties remain candidates for close rivals.
- **R2sel rule** (<= .7, so "list size, not selection"): only the "not mainly selection" half stands. The split
  between pool size and pool hardness is unresolved.

**Not done:**
- the learner test (training the one trunk's ranker or writer on F-world spectra against this ceiling);
- a rule world with rearrangements and H transfer (redirect item 2);
- a reach bound (exhaustive or wider search) to replace the greedy oracle.

**Cost** (measured against predictions):
- synth 35 s and 4.2 GB (3 predicted).
- R1 reads: 4.56M instances at 8.7k/s, 5.1 GB.
- CPU arms: about 48 CPU-min each (50 predicted).
- Verifier arms: rounds of 3-5 min under load, CPU expansion and GPU scoring in series (not pipelined). Each needed
  2-3 x 12-14 min slices, against 9-14 GPU-min predicted. The killed slices left no usage record.
- Rescore: 856k rows, 595 s, 407 GPU-s. The lists: 26k rows, 30 s each.
- Anon peak about 7-8 GB in every `Verifier` job (5 predicted), even with 150k graphs resident: localised to the
  Verifier/loader path, not removed.

**Code and evidence:**
- Code: `src/casmi/one/{fworld,fsearch}.py`, `tests/test_one_{fworld,fsearch}.py` (branch `toy-synth`).
- Evidence: `data/tmp/toys_20261119/synth/`:
  - `NOTES.md` (predictions, outcomes, costs);
  - `w1*/r1*.{json,parquet}`;
  - `r2*/report.json`;
  - `r2_bands.json` (bands, size-matched);
  - `r2sel/rescore_0.json`, `r2*/rescore_lists.json`.

#### Calibrated provenance requirement and diagnostic reliability

Prediction before the simulated posterior run. The earlier curve used several scales of a shifted Gumbel
score. Here the logit is the Gumbel density ratio induced by the controlled signal. For a roster with a
uniform source prior, it is the model's exact Bayesian posterior. Match the same physical query loss and
within-provenance scores, retain deterministic Sobol draws and tie rules, and report each exact mix24
witness. The calibration model is a symmetric simulation, so it is not a claim about calibration of real
source detectors. Expect native break-even near .85–.90 AUC, with worse results for at least one absence
extreme. Estimate .004 CPU-h (minimum .002 for projected cache reads and rank counts), 0 GPU-s and .63 GiB
peak RSS (minimum .36). Plot the saved views with system Matplotlib.

Prediction before the calibration replay. The strongest held-source head should remain below the requirement,
and its probability calibration should vary under public witness reweighting. Add AUC by acquisition source,
multiclass NLL and Brier, and ten-bin top-origin reliability with probability mass and effective sample size.
Keep the archived fitted recipe and verify its frozen RR before exporting calibration. A distinct source
holdout also purges training formulas equal to or one CH2 step from a test-source formula, keeping all other
element counts fixed. This is an explicitly defined homolog sensitivity for the source detector only. Expect
comparable or lower AUC. Do not score its downstream RR as formula-family held out because the within-source
ranker uses the archived exact-formula split. Estimate .011 CPU-h (minimum .005 for cached features and 55
linear head fits), .76 GiB RSS (minimum .37 GiB) and 0 GPU-s. No test-fold recalibration.

**Calibrated requirement.** Add a known location shift to the true source's otherwise independent standard
Gumbel observation. The choose-two AUC is the logistic function of the shift. Under a uniform prior over
available origins, a source's posterior logit is the Gumbel log-density ratio. Given observation z and shift
d, it equals −(exp(d)−1)×exp(−z) up to a constant shared across origins. Combine this posterior with the
frozen within-origin probabilities and score exact occupied slots. The curve is conditional on this
simulated signal and reference prior. It does not calibrate a real source head under a private mix.

| Pairwise AUC | Uniform gain | Native judge gain | 9.7% absent witness gain | 39.5% absent witness gain |
| ---: | ---: | ---: | ---: | ---: |
| .60 | −.1304 | −.0916 | −.0997 | −.1147 |
| .70 | −.0935 | −.0584 | −.0681 | −.0916 |
| .80 | −.0417 | −.0090 | −.0215 | −.0592 |
| .85 | −.0093 | +.0223 | +.0082 | −.0387 |
| .90 | +.0269 | +.0587 | +.0421 | −.0162 |
| .95 | +.0699 | +.1020 | +.0829 | +.0106 |

The first positive tested grid point is .85 on the judge and low-absence witness, .90 for uniform, and .95
at the high-absence witness. The figure's band gives the range across all 12 saved absence-extremizing
witnesses. Frozen reader probabilities, score slots and panel membership are preserved. [Requirement plot](data/tmp/rerank_20261119/calibrated_requirement.png) ·
[Exact grid](data/tmp/rerank_20261119/calibrated_requirement.csv) · [Compute receipt](data/tmp/rerank_20261119/calibrated_requirement_usage.json)

**Held-source AUC and calibration.** The original exact-formula outputs reproduce query RR. A stricter
source-head replay removes exact formulas and one CH2 homolog on either side of a held-out source formula,
preserving all other element counts. This scope guards the provenance head against immediate formula
homologs. The within-origin ranker stays frozen, so the homolog replay reports source discrimination and
reliability only. AUC averages truth-versus-other-provenance pairs within multisource queries. Source
strata below are uniformly weighted within each panel.

| Held-source and homolog-purged inputs | Uniform pooled | e180 (627) | NP (248) | Pub (1339) |
| --- | ---: | ---: | ---: | ---: |
| Counts control | .343 | .136 | .632 | .386 |
| Acquisition metadata | .383 | .136 | .376 | .500 |
| DreaMS bag mean | .452 | .118 | .647 | .572 |
| Frozen score summaries | .676 | .461 | .778 | .758 |
| Combined | .638 | .323 | .689 | .775 |

The strongest judge-weighted homolog-purged head is the score-summary arm at .715 AUC. At the exact
low/high-absence weights it gets .655/.706, below the .85/.95 first-positive simulation grid.
Its confidence, observed top-provenance accuracy, equal-width ten-bin ECE and multiclass NLL by witness
are in the calibration ledger. For the archived exact-formula held-source score-summary head they are
.614/.506/.126/1.047 on the judge, .617/.432/.187/1.357 at 9.7% absent, and .632/.552/.120/1.233
at 39.5% absent. The detector is overconfident under each of these mix weights. These calibration statistics condition on
listed multisource queries. The bins record their weight and the summary records effective sample size. Both readouts use the original softmax with no
test-fold calibration. Truth class and panel identity enter only the splits and diagnostics.

A new verifier needs stronger evidence that a candidate from one provenance explains the measured
spectrum better than its competitors, with discrimination and reliability that transfer across independent
acquisition sources and homologs. The measured score summaries have the strongest transfer here, and the
observed AUC gaps at the two absence witnesses are about .20 and .24 against the first-positive grid.
AUC thresholds depend on the assumed error law and confidence. Actual fixed-list MRR under the same
witnesses remains the deciding metric. The existing evidence does not clear that gate.
[Calibration by reader, source and witness](data/tmp/rerank_20261119/source_calibration.csv) ·
[Calibration bins](data/tmp/rerank_20261119/source_calibration_bins.csv) ·
[Fit and compute receipt](data/tmp/rerank_20261119/source_calibration_usage.json)

The simulation takes 512 deterministic draws over 2,750 query bags. It used 7.92 process CPU-s, .672 GiB
RSS and .453 GiB scope anon. The .63 GiB RSS estimate understated the file-backed working set. The
calibration replay used 19.45 process CPU-s and .744 GiB RSS (.544 GiB scope anon). Both stages reused
existing score or embedding caches and used zero GPU-s.

**Provenance closeout.** The best transferred source detector scored .714 native AUC and cost .051 MRR versus the incumbent on source-and-formula holdout. Under the simulated .70-AUC posterior, losses were .058 native and .068–.092 on the two shown absence witnesses. These results close the source detector route for the current reader. The completed results above are the final provenance reads.
