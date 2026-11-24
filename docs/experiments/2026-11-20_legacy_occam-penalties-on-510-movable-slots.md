---
date: 2026-11-20
line: legacy
arm: occam-penalties-on-510-movable-slots
status: legacy
result: Occam prior (.2190 nats/cut, .5028/H shift) fails gates: Stage 2 residual native RR@25 .590840 -> .228532 (-.362 [-.417,-.310]); fixed-slot Stage 2 -.000126 [-.0064,+.0050]
topics: ranker-gbdt, decision-layer-2q, formula-adduct
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20769 at b2b89c7b
---
### Occam penalties on .510 movable slots (2026-11-20, CPU)

Astra found that same-provenance rivals above the truth explained more annotated sqrt intensity than rivals below it (NP +.046 [.013, .080], public +.037, Enveda-180 +.096). With one cut and exact H the gaps fell to −.002, +.005 and +.008. This read tests whether a prior favoring shorter, exact-H explanations improves a deployable slot order.

- **Tolerance.** Inverse and aligned subformula annotation use max(20 ppm, 2 mDa). CarsonBurke introduced the inverse setting in `c68a88c` and reused it in aligned in `2b05f91`. The forward matcher owns max(30 ppm, 3 mDa). Clarified both windows and added a boundary test.
- **Prior.** For each peak, enumerate distinct compatible (cuts beyond one, absolute H shift) states under Astra's heavy-formula rule. The intact formula can explain a peak at zero cuts. Fit the two nonnegative log costs from protected TRAIN truth bags using the observed weighted states. Each peak splits its normalized sqrt-intensity between the states with the lowest sum of extra cuts and absolute H shift. These assignments are annotation surrogates for the fit. The resulting costs are **.2190 nats per extra cut** and **.5028 nats per H shift**. At scoring, retain the maximum exp(−cost) across the peak's eligible states, and sum the retained sqrt-intensity share. Report unpenalized support and one-cut exact-H support alongside it.
- **Embargo and coverage.** Enforce the frozen external-panel veto on both metric key and normalized formula for queries and candidate drawings before materializing spectra or fitting. The signed TRAIN fit registry supplied 6,923 bags, 6,845 after embargo, of which 6,611 contributed positive matched evidence. The .510 binding admitted 935,017 exact representatives from 2,749 groups, with 883,210 complete Occam feature rows (94.5%). Candidates with missing or incompatible scores keep their .510 slots.
- **Rankers.** Refit paired 600-round Stage 1 and Stage 2 LightGBM arms using W1's query folds, archived score families, NP/public training weights and .22 non-NP augmentation. Stage 2 adds the archived forward likelihood and readout. Every arm uses the same fixed W1 chosen-formula rows. This estimates fixed-slot behavior and leaves whole-pool Stage 1 shortlist changes unmeasured. The archived forward readout and shortlist come from W1's original OOF protocol and are shared across arms. The model contrast adds the complete explanation family, including raw and strict coverage. The standalone raw and penalized coverage arms provide a penalty-only diagnostic.
- **Decision rule.** The unlocked primary arm adds a unit-weight standardized Stage 2 treatment-minus-control residual to the standardized signed .510 order on common support. Astra's original runner issues candidate keys over their absolute movable slots. Using the signed order preserves 6,514 adjacent release tie breaks that raw W1 + 2q would invert. The gates are native RR@25 gain ≥ .010, net positive C2 firsts and native C3 delta ≥ −.005.

The released .510 ordering reproduced Astra's historical native baseline of **.590840** on all 2,750 queries. The primary Stage 2 residual scored **.228532**, a change of **−.362309** [−.417374, −.310152]. C2 won 35 firsts and lost 824 (net −789; net −479 among positive-weight C2 queries). C3 changed **−.152586** under native weights and −.153412 under uniform weights. It missed all three gates. Locking rank one still cost −.034185 native RR@25. The issuer replayed all 1,438,979 incumbent ranks exactly at zero residual. [Astra placement summary](data/tmp/occam_20261120/placement/summary.tsv) · [Gate and input hashes](data/tmp/occam_20261120/gate.json) · [Zero-residual replay](data/tmp/occam_20261120/placement-check.json)

| Fixed-slot direct read | Control native RR@25 | Occam native RR@25 | Paired difference, 95% formula bootstrap |
|---|---:|---:|---:|
| Stage 1 | .484567 | .493835 | +.009269 [−.001729, +.023619] |
| Stage 2 | .558100 | .557974 | −.000126 [−.006386, +.005018] |

The Stage 2 direct Occam arm gained 10 net C2 firsts relative to its control and +.001046 native C3 RR, with −.032866 native RR@25 versus .510 overall. As standalone scores, raw support and the penalized prior changed native RR@25 by −.481920 and −.525586 versus .510. The fixed-slot results do not support deploying the Occam features. [All arm and class metrics](data/tmp/occam_20261120/gate-metrics.tsv)

The four fits took 2,512.4 scoped CPU-s. Successful measured stages including the reference parity check and placement totaled .730 CPU-h, versus the preliminary 1.5 CPU-h quote. Peak process RSS was 2.881 GiB; peak sampled anon was 2.546 GiB. No GPU usage. Raw and one-cut exact-H coverage matched Astra's original code within 3.0e−8 and 1.2e−8 on 64 exact drawing/bag pairs. [Plan and replay commands](data/tmp/occam_20261120/PLAN.md) · [Fitted prior](data/tmp/occam_20261120/costs.json) · [Reference parity](data/tmp/occam_20261120/coverage-parity.json) · [Peak fit receipt](data/tmp/occam_20261120/rank-fit-s2-occam.json)

**C2 first-place mechanism check.** For each rescue, use the old wrong first as the blocker. For each regression, use the new wrong first. Match its exact issued drawing to the stored explanation features. Since both learned costs are positive, raw support above one-cut/exact-H support means at least one supported peak requires an extra cut or H shift in its cheapest explanation. The table counts won/lost firsts across all 1,428 C2 queries.

| Comparison | All won/lost | Extra cut or H shift | Strict only | Zero explanation |
|---|---:|---:|---:|---:|
| Primary Stage 2 residual vs .510 | 35 / 824 | 35 / 811 | 0 / 5 | 0 / 8 |
| Direct Stage 2 Occam vs .510 | 53 / 88 | 52 / 85 | 0 / 1 | 1 / 2 |
| Direct Stage 2 Occam vs matched control | 15 / 5 | 15 / 4 | 0 / 1 | 0 / 0 |
| Direct Stage 1 Occam vs matched control | 21 / 21 | 21 / 18 | 0 / 2 | 0 / 1 |

Every flipped first had a blocker feature row. In the primary arm, permissive-only peaks accounted for a median .633 versus .631 of annotated sqrt intensity among the permissive blockers in wins and losses. The matched Stage 2 comparison had 7 wins and 5 losses on positive-native-weight queries. Its 20 C2 flips are a small diagnostic, and permissive support also occurs in almost every regression against .510. The split gives little evidence of selective suppression. The postprocess reused the saved explanations and exact slot outputs in .37 CPU-s at .418 GiB peak RSS. [Blocker events](data/tmp/occam_20261120/c2-blocker-events.parquet) · [Breakdown](data/tmp/occam_20261120/c2-blocker-summary.tsv) · [Builder](data/tmp/occam_20261120/c2-blockers.py) · [Receipt](data/tmp/occam_20261120/c2-blocker-receipt.json)

**Missing-support audit.** All 51,807 feature-null rows stayed at their absolute .510 ranks. They had no score in any export arm, so the issuer kept their slots out of the permutation. Replayed the primary issuer at all ranks and checked the saved top 25 for all 16 arms. The two additional eligible but incompatible rows also stayed fixed; both are wrong identities on one drawing whose resolved key differs from the issued key.

| Reason among 935,017 compatible rows | Missing rows | Truth rows |
|---|---:|---:|
| Three-cut enumeration capped, cache truncated to two cuts | 45,484 | 100 |
| No positive annotated intensity in the query/formula packet | 5,429 | 14 |
| Exact spelling absent from the historical fragment cache | 894 | 0 |

The 114 affected truths are 5.19% of the 2,197 compatible truths. Missingness was 5.54% among other candidates. Of those truths, 60 were already first and 54 were below first. These queries carried 3.63% of native judge weight, and all 114 kept their truth ranks in all 16 arms. The missing truths include 71 C2 queries (68 public, 3 NP). Candidate-level missingness was 4.63% at rank 1, 5.13% at ranks 2–5, 5.59% at ranks 6–25 and 5.55% deeper. Missingness therefore varies by depth and source. The reported gate includes all queries and measures the actual abstaining policy. The effect of scoring the currently unsupported rows remains unmeasured. As a check, the primary native RR@25 delta was −.354 on the 2,434 queries with complete compatible support and −.397 on the 316 with any missing row, normalizing judge weights within each subset. The final audit used 3.08 scoped CPU-s and 1.304 GiB peak RSS. [Audit receipt](data/tmp/occam_20261120/missing-support.json) · [Missing rows by exact drawing](data/tmp/occam_20261120/missing-support-rows.parquet) · [Builder](data/tmp/occam_20261120/missing-support.py)
