---
date: 2026-11-29
line: board-anatomy
arm: score-probe-design
status: completed
result: No scored-cohort feature receipt. Two v7-fix probes identify issued ordering versus misses with conditional reach half-width .060–.098 at tail mass .15–.40. One additional rank-2 mask measures low-margin repair headroom. Regional total loss still needs cohort masses.
topics: board-probes, eval-protocol, kaggle-serving, prior-shift
---

## 2026-11-29: score-probe-design (board-anatomy)


### Forecast registered before sizing the probes

Expect the historical archives to contain scalar credit and
intervention contrasts, with no scored-run covariates. Expect fewer
than four submissions to distinguish a large issued-ordering deficit
from a large issued-reach deficit and test one actionable region.
Predict a 95% half-width above .05 for a one-shot randomized tail
reach estimate on 133 owners. Predict display rounding below one quarter
of that half-width. Require authorized execution and matched release
completion before any score may be interpreted. Design only. No model
fits, submissions or GPU work. Expected <10 CPU-s and <0.25 GiB RSS.

## 2026-11-29 · What the scored archives expose

The contemporaneous v7-fix log and issued CSV bind to the visible
400-ID roster. The scoring rerun has no archived stage receipt.
The kernel attaches the scored input only inside the scoring
executor. The host summary reports timsTOF, about 400 molecules
and a full-cohort median neutral mass of 348 Da, with a maximum
of 1,159 Da. It supplies no row-level features or joint moments for
the nominal 133-owner public slice. The API archive has leaderboard
scores. The probe logs that print counts describe the visible
commits. None supplies the scored joint covariates or a density ratio.

| Existing public read | What it measures |
| --- | --- |
| .510 NP-headed query mask .390 | Credit on the selected query cohort, 76.5% of .510 credit. The prevalence of NP-headed queries remains unknown. |
| .510 non-PubChem row mask .063 | Issued rank credit on rows with that archived membership flag. It gives a lower bound on the share of queries with a scoring row in the set. The .20–.27 absence range uses additional panel and conditional-credit assumptions. |
| .510 library row mask .157 and intensity floor .003 | Issued credit on library-marked rows and on floor-qualified queries, respectively. The mapped C1 share .13–.22 uses the old .151 library-only anchor and modelled dev response. |
| nopop-safe .502 vs v7-fix .518 | Observed −.016 difference with an overlay change. The inferred nonmember shift depends on dev deltas and historical calibration. |
| Old W1 top-1 .417 and ranks 26–50 page .012 | Same-family evidence for old W1. Its top-1 and MRR imply issued R@25 anywhere in [.551, 1]. The page's within-page reciprocal credit depends on order. It cannot bound all deeper reach tightly or serve as a v7-fix control. |
| .510 joint probe model and historical scale | Condition on public outcomes. Any agreement with those same masks or .510 is in sample. The two exact deltas share a release chain and cohort. |

The D1 low-literature mask has a staged archive and archived
visible counts. No numeric public D1 outcome was verified.
There were no ratio fits, overlap estimates or ESS calculations.

[Scored-cohort protocol](2026-11-28_kaggle_board-protocol-cell-panel.md)
· [Probe definitions](2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.md)
· [Joint .510 model](2026-11-21_kaggle_the-np-head-read-and-the-hidden-population-s-joint.md)
· [NOPop comparison](2026-11-24_lead_board-member-advantage-from-nopop.md)
· [D1 record](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md)
· [Rank moments](2026-11-28_ideate-system_rank-moment-identification.md)

## 2026-11-29 · Minimum useful probe sequence on v7-fix

Take B as the parent issued MRR@25, H as the fraction at rank 1
and R as the fraction in the issued 25. Issued ordering headroom is
R − B and issued misses contribute 1 − R. With B=.518 the two
are equal at R=.759. This split concerns the scored list.
Deeper and never nominated are both misses at this cutoff.

1. **Head only.** Preserve each final rank-1 key. This reads H
   directly. At n=133 each hit contributes .00752, above .001
   display granularity. Assuming exact cohort size, identical route
   completion and zero credit for vacant slots, rounding of ±.0005
   identifies the hit count. This probe also tightens the existing
   bound to R ≥ H + 2(B − H). Cost one submission.
2. **Randomized tail with head fixed.** Independently and uniformly
   permute slots 2–25 of each exact-parent issued list. Its expected
   score S is H + .1173316 × (R − H). Report R as
   H + (S − H)/.1173316, alongside R − B and 1 − R.
   At tail masses .15, .25 and .40, the conditional permutation
   score SDs are .00360, .00464 and .00587. The corresponding
   approximate 95% reach half-widths are .060, .078 and .098.
   The worst display-rounding contribution to R from the two
   scores is ±.00803. With separately verified zero-credit padding
   at rank 1, shuffling the tail with the head masked reduces the
   rounding bound to ±.00477. Use the fixed-head arm otherwise.
   Cost one submission. Invert the finite-cohort permutation
   distribution over the feasible tail counts for the final interval,
   accounting for score rounding and a measured parent jitter bound.
   The nominal intervals above describe permutation on the fixed
   public cohort. Sampling uncertainty for transfer to other cohorts
   is additional.
3. **Rank 2 in one prespecified region, conditional on the first two
   reads.** Measure the joint hit share p(G, rank 2) by promoting the
   incumbent's second key to first for queries in G and blanking all
   other slots. Use the lowest margin quartile as G, with its
   numeric cutoff frozen from an eligible archived served-scale
   query tape without truth or score access. If the archived margin
   lacks serving parity, freeze a neutral-mass predicate such as
   ≥550 Da instead. A score of .03–.08 would mean .015–.040
   ideal rank-2 promotion headroom in that region, before harm to
   rank-1 truths. These are sensitivity values. Rounding is ±.0005,
   or ±.00025 on that ideal gain. The population-sampling 95%
   half-width on the hit share at n=133 is about .029–.046.
   There is no permutation noise. Cost one submission per region.
   Use a second region only if its measurement would change the
   choice of intervention. For a tested reranker, change only G
   while retaining the parent outside it. That paired score
   difference measures its net effect in G. A blind top-two swap
   specifically measures .5 × [p(G, rank 2) − p(G, rank 1)].

One fully randomized 25-slot submission is the algebraic minimum
to estimate R using B alone. Its mean reward per hit is .1526383.
Around R=.759 its approximate conditional 95% reach half-width
is .196, with rounding ±.00328. The two-probe design gains precision
by retaining the head and identifies three rank bins. If its interval
overlaps .759, the public scores cannot select the dominant global
source of loss. A regional rank-2 probe measures one part of the
ordering loss and is useful only if that part can change the decision.

For a full breakdown across K exhaustive query regions, first obtain
their public masses p(G) from an authorized aggregate. Mask queries
and retain their baseline order to read B(G), their contribution to
B. Then K−1 such masks and B give total regional loss p(G) − B(G).
Splitting each region into ordering and issued misses requires a
separate regional reach moment, for example a uniform permutation
inside G with rankings preserved outside it. Use the global reach
estimate for the last region by subtraction. A page of ranks 26–50
from an explicitly bound wider shelf, uniformly permuted into the
issued slots, estimates reach in that page alone. It contributes
one further submission, with the same .1526383 conversion and
permutation error scaled by the page's hit share. True unreached
mass needs coverage of the whole declared shelf. Predicted class
and formula bins are observable predicates. Masked scores cannot
recover latent true-class or true-chemistry prevalence.

Each authorized probe costs one Kaggle submission and one scored
incumbent rerun. Apply it at final issuance after key deduplication
and every incumbent stage. Budget up to the observed 3.55 T4-h
for the full visible v7-fix commit. Historical narrowed probe commits
cost .58 T4-h on the earlier release, with the full scored rerun
still required. Two full-sized visible commits would cost 7.10 T4-h
and three 10.65; a narrowed v7-fix probe needs its own timing receipt.
Transformation cost is one pass over at most 25 keys per query.
Bind the parent release, public cohort, route completion, mask,
shuffle implementation and frozen seed before the probes.
Check the authorized scorer's treatment of vacant positions,
metric deduplication and any fill keys. If hidden parity cannot be
established, the old .518 is a weaker control. A matched fresh
parent would add one submission and still requires route assurance.
A .002 historical run-jitter sensitivity on S − H would add about
.017 on inferred R, comparable to part of the sampling uncertainty.

No Kaggle action was taken. Independent review checked the moment
identification, rank lattices, rounding and regional interpretation.
Arithmetic used <.1 CPU-s and 21 MiB process RSS in the measured
calculation. H2 stayed sealed and V4 was unexposed.

[Historical probe costs](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md)
· [Rerun and precision evidence](2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md)
