# What the best possible CASMI 2026 solution looks like, component by component

This document describes the ideal solution and how far we currently are from it. Numbers marked **[V]** were checked against the artifacts cited next to them. Numbers marked **[I]** are inferences or estimates. Anything that relied on `board_poststrat_w1.json` class shares has been removed: that fit is unreliable, because its top 20 queries carry 0.469 of the weight, and a few single-query cells from other instruments with no collision energy dominate it.

## The gem: what the optimum is, in absolute terms

The section below replaces a first draft that a history red-team (2026-12-09) took apart. That draft claimed "discriminative combiners are the flaw; a pure generative likelihood plus a tiny prior transfers better". The board record contradicts it.

### What the record says **[V]** unless marked

- **Board order:** the stack v13 .529, v8 .526, v7-fix .518, Bayesian/SpecUni-led v12-Grand .515/.518 and v9.1 .518, v10.6 .492, zero-LightGBM v22.1 .293.
- **Confounds:** serving failures and immaturity (7 of the last 15 submissions never scored). Even so, no likelihood-led system has beaten the stack.
- **Prior/popularity features help on the board:** v7-nopop scored .502 against v7-fix .518. Removing them hurts.
- **Failed forward-model work:**
  - contrastive same-formula training v1 regressed on all 5 panels and memorised the fit bags (`2026-12-01_forward-v5_contrastive-v1.md:6`);
  - fragment-isotope plug-ins on frozen v6b were NO-GO (`2026-12-07_forward_track-a1-evidence-repair.md:46`). Those were plug-ins, not retraining.
- **Mask probes can't recover the latent class prevalence** (`2026-11-29_board-anatomy_score-probe-design.md:130`). So "fit pi(class) to probes" is out.
- **Evidence I used in the first draft that doesn't hold:**
  - the step-0 v10 calibration numbers (.117 vs .465; p_absent AUC .54) come from an untrained, stale-head posterior, so they say nothing about combiners;
  - w1_c1 .479 came from a C1-off gate, so it isn't a C1 recall gap;
  - dividing generated candidates by q(s|bag) is wrong maths. Each key is a structure scored by p(bag|s) * pi(s), and what's missing is a prior over unseen chemistry, pi(s|C3);
  - "C1 near 100% automatically" is wrong: the reviewer reports a same-formula rival beating a real replicate in .326 of e180 cases [unverified].

### The gem, corrected

The target object is unchanged: rank keys by the posterior marginal, which maximises expected RR. Approximating it well looks like this:

    log p(key | bag) = logsumexp over s in key of [ sum_e w_e(regime) * log L_e(bag | s)  +  log pi(s) ]  - log Z

1. **The likelihood is a product of experts, not one model.**
   - Experts: forward models (v6b and successors), a C1 replicate kernel, and the multi-engine physics scorers.
   - Each is calibrated out-of-fold, and the weights depend on regime (instrument/CE/polarity/NP vs med-chem). One temperature is already disproven: the right forward weight is .99 in one regime and .40 in another (v36).
   - A "stack" with few, regime-indexed, out-of-fold weights on likelihood-meaningful experts **is** this object. The north_star "single unified model" is a means, not the target. It is justified only where training end to end beats a calibrated product of experts on board-tracking panels, and it hasn't yet.
2. **The prior pi(s) = pi(class) * pi(s | class) is a primary lever, not a final touch.**
   - Fit it out-of-fold on panels that track the board. W1_EnvNP_DB has Spearman +1.0 against the board, though from few systems and near ceiling at .95, so it discriminates weakly.
   - pi(s | C3) is a learned prior over unseen chemistry, which is what puts generated rows on the DB scale. It is not generator frequency: P6 learned frequency and lost, .408 vs .484.
3. **Candidates** are the DB window (K is a small lever, +.012 at 512 under the T4 budget) plus a generator. The generator matters only to the extent pi(C3) on the hidden set is non-trivial, and that is unknown and not identifiable from probes.
4. **Serving** is part of the optimum, not plumbing: zero failures, a T4 runtime budget, and multiplex-duplicate scans handled. Serving failures have cost more board points than any modelling choice.

**What is still genuinely unknown, and decides where the remaining points are:**
- **Replicate-oracle ε: now measured** (`data/tmp/advisor_oracle_ceiling_20261209/`: DEFINITION.md addenda 1–4, results.json, extrapolation3.json). Cosine or entropy against a real replicate is a lower bound on what a perfect likelihood could do.
  - **Pairwise ε, timsTOF, collision energy mismatched (V6):** .001 at Tanimoto <.30, .012 at .30–.50, .10 at .50–.70, .17 at ≥.70. An earlier quoted .62 at ≥.70 was the V0 variant inflated by qtof label noise; it is retracted.
  - **Extrapolated to the whole DB's same-formula isomers** (inferred; reaches about 40x beyond the validated set sizes):

    | Stratum | Oracle hit@1 | Ours (ll_fwd) hit@1 | Inferred headroom |
    |---|---|---|---|
    | e180 | .62–.85 | .79 | about none: likelihood is not the bottleneck |
    | H2 | .66–.87 | .77 | 0 to about +.10 |
    | pub | .48–.62 | .36 | about +.12 to +.26 |
    | NP | .16–.51 | .25–.29 | 0 to about +.25, most plausibly +.15–.20 |

  - **NP is capped by DB density.** NP formulas carry about 8 DB isomers at Tanimoto ≥ .5, each beating even a replicate with probability .13–.21, so physics alone tops out near .5–.65 hit@1. The prior has to decide the rest.
  - Physics work therefore belongs on NP and pub, not e180. NP ordering is a joint physics and prior problem.
- **Which panels track the board,** with enough systems to trust it.
- **pi(C3) on the hidden set.**

### How to get there

1. **Serving reliability gate first:** rehearse on Kaggle with 0 fallbacks before any modelling read.
2. **Experts.** Improve the forward model on the regimes where it fails, scored as an expert's marginal contribution inside the calibrated product, not standalone:
   - NP intensity;
   - scan dependence (.010–.016);
   - ensembling (the 50/50 blend was the reliable win).
   - Don't repeat contrastive v1 or isotope plug-ins without a stated mechanistic difference.
3. **Prior:** fit pi(s | class) out-of-fold on board-tracking panels, including a pi(s | C3) term.
4. **C3:** a cheap CPU generator read (Track 76). Escalate only if series-deleted reach clears the bar and the NP slice doesn't regress.
5. **Ceiling measurement:** use the oracle result to size the expert work.

## 0. Why the problem splits into four parts

For one query, let p(k) be the posterior probability that metric_key k is correct. A ranked list k_1..k_25 then has expected score

    E[RR@25] = sum over i of p(k_i) / i

This is highest when keys are sorted by p(k) in decreasing order. So the best possible submission is the "rank keys by posterior marginal" rule, and its score depends on only four things:

1. **Coverage.** The truth key must be among the candidates and receive non-zero probability.
2. **Likelihood.** p(scan bag | structure) must be exact and use every piece of information in the bag.
3. **Prior.** p(structure) must match the hidden test distribution.
4. **Decision.** Probabilities must be summed within each key, calibrated, and put on one scale across database (DB) candidates and generated candidates.

Losses mostly belong to one of these four, but they interact: for example, K truncation couples coverage and the prior. If test truths are known to be distinct, p should be the joint-batch marginal; measured transductive gain is about 0. The board shows rank-1 accuracy of about .44, about .271 lost to ordering within the top 25, and about .211 lost to misses (v7-fix mask probes). The board's class mix is **unknown**. Section 6 covers how to measure it.

## 1. Coverage

**What the ideal looks like:**
- **DB:** consider every compound inside the adduct-union mass window, not a fixed top-K. Score the whole window (median about 10k rows) with retrieval plus prior, then pass as many candidates as needed to hold about 99% of posterior mass.
- **C3 (truth not in the DB):** run a generator around each query. It expands catalogue-wide 1-step edits, including detach, from a large seed budget ranked by Head A; applies 2-step edits to natural-product seeds; and uses a separate de novo or scaffold route for far chemistry.
- **Verifier:** a single likelihood scores the union of DB and generated candidates.

**Where we are** (writer_unexposed_DB, K=128, prior + C1, from `data/tmp/advisor_optimum_coverage_20261209/`):

| Class | n | Not in index | Outside window | Beyond K | In K |
|---|---|---|---|---|---|
| C1 | 60 | 1.7% | 5.0% | 0 | 93.3% |
| C2_NP | 262 | 0.8% | 4.2% | 6.9% | 88.2% |
| C2_PubChem | 56 | 8.9% | 3.6% | 8.9% | 78.6% |

All of these are **[V]**. The window misses are all public-library queries with bad precursor metadata, and there are none on timsTOF.

C3 reach (263 queries) **[V]**:

| Reach | Share |
|---|---|
| Truth 1 edit from some catalogue compound | 72.6% |
| 2 edits | 80.2% |
| 1 edit from COCONUT∪LOTUS | 49.0% |
| Head C today | 34.2% |
| v13 guided | 42.6% |

- **The 72.6% is oracle backward reach**: the truth is 1 edit from *some* catalogue compound. 194/263 queries are held-out PubChem compounds (median nearest-neighbour Tanimoto .80). Head C's own edit set still reaches 66.9% in the same oracle.
- **Generation turns into score poorly** **[V]** (`head_c_263q_fullreach_20261209/report.json`): Head C reach .342, R@25 .122, MRR@25 .0385. v13 guided reach .426, R@25 .114. In Head C's own list, ranking looked like as big a gap as seed selection. But on W1 disjoint C3 (739q), proposal dominates: 416 queries had no generated truth, and a perfect-ranking ceiling adds only +.077 over the proposal-limited .437 (`2026-11-28_ranker-union_c3-reach-vs-order.md:6`). Under series deletion, edit reach is .04, and 0 for timsTOF (`2026-11-20_writer_absent-truth-system-reach-ceiling-independent.md:358-367`). Oracle reach of 72.6% keeps the series in the DB, so it overstates the hidden timsTOF C3 case.
- **The e180 C3 queries are far from everything** **[V]**: median nearest-neighbour Tanimoto .36, and 0% are 1 edit from natural products.

**Biggest gaps:** C3 proposal under series deletion (edit-based reach on timsTOF is about 0), C1 recall (w1_c1 .479 vs v13 .834), and C2 likelihood (v6b-v2 hit@1 .403 vs .481 for a leak-free z-only multi-engine cross-fit on 318 C2 writer_unexposed; the earlier .59–.65 was inflated by missingness leakage). Board probes put generated-only rows at about .07 ever. K=128 versus a mass-defined candidate set is a small lever on timsTOF: the truth is in K for 95–100% there, and K=512 gains about +.012. The table above comes from public-library queries.

**Cheapest decisive tests:**
1. Plot seed recall **and R@25/MRR within the generated set** against seed budget on `head_a_cache.npz` (CPU).
2. Sweep K over 128/256/512 on the trained checkpoint and measure net MRR.

## 2. Likelihood

**What the ideal looks like:**

    log p(bag | G) = sum over scans of log p(scan | G, adduct, polarity, CE mixture)
                   + log N(precursor ppm error; 0, ~1.5 ppm)
                   + log p(precursor isotope pattern | formula)

- A shared per-bag latent (ppm offset, breakdown-curve shift) is marginalised out.
- **Each scan is a marked point process over all peaks.** Every peak is explained as a fragment (with its isotope envelope), a rearrangement, or noise. A missing peak is scored against a detection floor set by base-peak intensity.
- **Temperature and per-scan effective sample size are fit out-of-fold.**

**Where we are** (`data/tmp/advisor_optimum_likelihood_20261209/`, C2 anatomy in `advisor_c2_ordering_20261209/`):

| Fact | Status |
|---|---|
| Forward likelihood v6b alone: .359 on natural products vs .843 on e180 | [V] |
| Candidate fragments reach .78 of NP weight for the truth vs .76 for a random isomer, so intensity, not coverage, is the limit | earlier audit |
| C2 wrong rank-1 winners: 94% share the truth's formula, but median Tanimoto is .50 | [V] |
| Near-isomer share of C2 errors depends on the definition: 2.4–3.5% share connectivity, 11–12% have Tanimoto ≥ .8 | [V, reviewer] |
| About 20% of v13-shipped C2 wrong winners are non-DB generated candidates, so DB-vs-generated calibration matters | [V] |
| So errors come from discrimination, not inherent ambiguity | [I] |
| RETRACTED: the .59 cross-fit C2 rank-1 leaked missingness (engines scored only on v13's shortlist: iso_delta non-null 95.9% of truths vs 14.9% of decoys). Leak-free z-only: .481 hit@1 / .608 MRR vs v6b-v2 .403 / .547 (Track 73) | [V] |
| v10 uses only one of those eight scorers | [V] |
| ll_fwd is averaged over scans, not summed (model.py:6013-6026). This does not change the order within a query; it shifts the likelihood-to-prior weight, i.e. it acts as a temperature | [V] |
| v13's physics scorers and a leak-free (z-only) cross-fit are benchmarks or distillation targets only, never inference components | rule |
| Head A collapses stepped CE to its mean, affecting 24.6% of test scans | [V] |
| The trunk truncates to a 160-peak window | [V] |
| Fragment 13C isotopes not modelled (7.4% of test TIC) | [V] |
| No candidate-level ppm term | [V] |
| censored_absence_score exists (physics_v5.py:1616), but missing peaks are not censored by base-peak intensity | [V] |
| Test bags: 1–9 scans; 124/400 have a negative-mode scan; 34 have no [M+H]+; stepped and single CE are mixed | [V] |

**Biggest gap:** fragmentation-intensity accuracy on natural products, negative mode and minor adducts **[I: +.03–.10]**.

**Cheapest decisive tests:**
1. Score the step-0 slates with v6b versus fwd45, split by adduct and polarity.
2. Fit per-scan weights out-of-fold on cached slates.

## 3. Prior

**What the ideal looks like:**

    pi(s) = pi(class) * pi(s | class)

- **Classes:** C1-library, NP-DB, PubChem-only, generated.
- **pi(s | class):** use features that hold up for low-literature compounds: COCONUT/LOTUS membership, organism count, synonym or deposition signal, NP-likeness, pathway class. Raw literature counts don't qualify.
- **Fitting:** learn it inside the unified model, trained on board-calibrated panels. No post-hoc second-stage fit.

**Where we are** (`advisor_optimum_prior_decision_20261209/`):
- **The out-of-fold 6-D prior adds +.054 MRR@25 in cross-validation on training owners** **[V]** (`stage_a_prior_fit.json`). pc_synonyms dominates, at 1.23 (1.16 in the gate cross-fit).
- **v10's posterior A1 omitted the organism columns.** This was fixed in e526fe61 (slots 4–7).
- **COCONUT membership on the gate:** np truths .876 and pub truths .951, against .09–.10 for decoys (reviewer). H2/e180 truths are 0% members, so membership is neutral on timsTOF-like strata.
- **On pub queries whose truth has zero literature, a membership prior scores .78 and a literature prior .66** (n=48) **[V]**.
- **A prior built from the whole test batch (transductive) adds nothing:** −.004 [−.011,+.002] **[V]**.

**Biggest gap:** pi(class) is unknown on the board. pi(s|class) is still fit on popular library owners.

## 4. Decision

**What the ideal looks like:**
- Rank by `log sum_{s in key} p(bag|s) pi(s)`, grouping by exact metric identity (the store's `ident`).
- Learn the per-regime temperature inside the model, from out-of-fold training data. No post-hoc fit.
- Generated candidates get prior mass pi(C3) * q(s) / coverage on the same scale as DB candidates.
- Probability mass the generator cannot reach is simply dropped.

**Where we are:**
- **v10 grouped candidates by (skeleton, ik14), which split tautomers** **[V]**. Summing by key is worth +.002 to +.0065. Fixed in e526fe61.
- **At step 0, v10's posterior scored below its own inputs** (np: .236 vs ll_fwd .359 and head_a .429). The trained checkpoint has to show it beats its best single channel per stratum.
- **ll_fwd was in-sample on all training slates:** v6b's fit owners equal libopen2. Track 57 runs fold-matched out-of-fold v6b live.
- **The posterior is too flat at step 0:** mean top-1 probability .117 against observed rank-1 accuracy .465.
- **p_absent separates retrieval misses at only AUC .54, and is not used in ranking** **[V]**.
- **Head C candidates join the softmax with no calibrated scale** **[V]**.

## 5. Where the lead's 24 ideas fall (ranked by gap attacked and evidence)

| Rank | Idea | Component | Verdict |
|---|---|---|---|
| 1 | 16/18/19: edit search from large seed budgets, plus ranking within the generated set | Coverage (C3) | Oracle reach of 73% keeps the series; with the series deleted, reach is .04 (timsTOF 0). Every previous edit proposer hit this wall (see docs/experiments 10-05, 11-20, 11-24). Lower priority than C1 recall and C2 likelihood unless series-deleted reach improves. |
| 2 | 6, 23: pairwise isomer-duel attention, hard negatives from same-formula decoys | Likelihood | C2 errors are dissimilar same-formula structures. Top lever for ordering. |
| 3 | 3, 24: all-adduct and cross-polarity joint modelling | Likelihood | 124/400 bags have a negative-mode scan. |
| 4 | 15: NP-membership prior | Prior | Track 55 is underway. |
| 5 | 22: exact metric_key marginalisation | Decision | Free; Track 55. |
| 6 | 1, 2, 7: QC-distilled simulator, breakdown curves, motif dictionary | Likelihood, long-term | The ceiling is high but unmeasured. Start with a cheap probe: does fwd45 beat v6b on NP slates? |
| 7 | 17, 20: de novo / modular assembly | Coverage (far C3, e180-like) | Needed for the ~20% of C3 that 2 edits from the catalogue can't reach. |
| 8 | 9, 11: learned cross-instrument C1 matcher | C1 vs C2 discrimination | timsTOF C1 is already 38/40. The value is in calibration against C2 false positives, not in recall. |
| 9 | 4, 5, 8: fragment-tree DP, denoiser, test-time adaptation | Likelihood | Filtering is nearly lossless already (dropped peaks match at chance). Low priority. |
| — | 10: forward-simulated library | — | Mathematically the same as forward scoring of candidates, which we already do. Redundant. |
| — | 12, 13, 14: transductive organism mixture / batch BP | — | Measured at ≈0. Drop. |

## 6. Board measurements that would settle the open questions

Mask probes partition board credit exactly, so a probe and its complement sum to the base score. Each one replaces a fit-based guess:
1. **C1-library-hit queries vs the rest:** gives the C1 share and our C1 credit on the board.
2. **PubChem vs non-PubChem truth rows on v13's lists:** gives the DB/C3 split. This builds on the .510 release probes already in the registry.
3. **`queries_protonated` (designed 2026-11-20, never submitted):** measures credit from bags with no [M+H]+ scan.

## 7. Plan for parallel tracks (GPU-hours only, no calendar)

**A. Unified posterior (in progress)**
- v10 2k run → Track 55 (organism prior, key marginalisation, mask live retrieval scores on batches without out-of-fold replay) → 10k with c1_ev.
- **Promotion gate:**
  - writer_unexposed_W1, scored as served, with C3 counted as zero for the DB-only model;
  - C2 rank-1 at or above the leak-free .48 physics-only bar;
  - every metric split by popularity bucket and by np/e180.

**B. C3 generator (start now, CPU first)**
- Measure seed recall against seed budget.
- Build a catalogue-wide 1-step generator with detach.
- Run 2-step edits on natural-product seeds.
- Verify with ll_fwd plus the formula head inside the same softmax.

**C. Likelihood upgrade (next GPU slot after A's 10k)**
- **First, a cheap probe:** fwd45 vs v6b by adduct and polarity.
- **Then train contrastively** against same-formula decoys from the 90.8M index, summing evidence over scans.
- **Distil out-of-fold scores** from v13's physics engines as auxiliary targets. That stays within the no-stacking rule.

**D. Board measurement**
- Submit the 2–3 mask probes in section 6.
- Use Kernel V2 only as a test that the pipeline runs end to end.

## 8. Rough ceiling (all [I])

| Gain | Estimate |
|---|---|
| C2 rank-1 accuracy | .62 now → .80–.85 plausible |
| C3 coverage | 43% → 70%+ is oracle reach only; actual C3 R@25 is about .12 today, and the achievable level is unmeasured |
| Natural-product priors | improved |
| Public LB | .529 → .60–.65 if B and C both land. Low confidence: no component measurement supports it yet |

0.70+ needs the far-C3 route as well, plus a likelihood that reaches about .85 C2 rank-1 accuracy.
