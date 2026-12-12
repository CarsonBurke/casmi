---
date: 2026-12-11
line: v34
arm: prior-limits
status: completed
result: "34,615 Direct candidates, 845 dev owners. Removing hybrid −.12010 library, uniform generated offset −.00045 [−.00458,+.00359]. Ex-post 0–2× upstream catalogue and likelihood jointly capped at +.006318 library, +.002851 panel."
topics: catalogue-prior, eval-protocol, prior-shift, shortlist, likelihood-q
code: scripts/v34/prior_limits.py
scratch: data/tmp/v34_prior_limits_20261211/
---

## 2026-12-11 · Can a small change of prior or likelihood recover the remaining order loss?

[Conditional correction](2026-12-11_v33_physical-transfer.md) changed 26 of 190 opposing-source decisions versus raw, nine wins and nine losses with Δ+.00206 [−.00463,+.00916]. [Rank limits](2026-12-11_v34_rank-limits.md) measures the bound from decisions on disjoint pairs. [Formula-local prior](2026-11-28_ideate-prior_fixed-shelf.md) shifted a different W1 shelf by −.01128. Expand to every retained rank on the [authenticated projected terms](2026-12-11_v34_slate-prior.md). Fixed 34,615 Direct candidates on 845 historical development owners, no new model or training, no confirmation. Primary is the held-library Direct coefficient packet. The panel-fold packet is a sensitivity. This is the historical final-layer split and keeps upstream search and writer exposure. Family-paired intervals only on fixed interventions. Adaptive upper bounds are empirical, consume the answers and cannot select predictions.

Test the conditional response of all candidate ranks to adding the original catalogue curation logit C or the v32 likelihood L. Writer-only keys receive neither term. C is zero on generated rows. Full log_pi can include generated spectral seed similarity, and the channel term includes likelihood gaps. Report both as contaminated controls. Separate C into within-catalogue tilt relative to a uniform key and channel log mean mass. Also compare library-independent flat or uniform, source intercepts, retrieval and rank terms, explicit evidence, candidate count, and Direct with search ranks reconstructed after clearing log_pi and the channel term. Retain the same drawings and suffix terms. A retained search hypothesis was selected using spectra even when its own curation feature is pure.

Use total probability on the admitted support. Catalogue search, generated search and writer each receive equal prior mass when available. Within catalogue use exp(C), within the other two use uniform. Sum both memberships of shared keys. Compare this mixture with equal mass per proposal occurrence, and with the same equal-channel law stripped of curation. Neither is a true proposal inclusion probability. Deterministic top-k admission has no observed propensity for excluded keys. Measure the likelihood update holding route masses fixed, and separately update the relative search route weights via their marginal likelihoods while keeping writer mass fixed. This avoids interpreting zero-filled writer rows as actual acquisitions. Include the susceptibility to raw L, which lacks this protection.

The primary joint family is Direct + a C + b L with two real coefficients. Also bound the prior-versus-acquisition family with equal route priors and route-conditional likelihood updates. Register both Direct packets, all owners, weights .85/607 and .15/238, tie convention and reciprocal rank cutoff per casmi.metric. Expose only aggregate fixed surfaces and hindsight limits. For one scalar sweep all breakpoints of the three simultaneous linear inequalities for the strict-better and strict-worse events. Keep ties on each exact boundary. Show each library and masked/member groups separately and the optimistic total if each library, class, or owner got its own coefficient. For two scalars compactify the plane to four signed simplices. Recursively bound each simplex by rivals forced better and rivals forced to be at least tied everywhere on it, returning explicit lower and upper bounds even when unresolved. Preserve the antecedent score and canonical absolute/relative tie scale. No coefficient or row-level export.

Predict an unrestricted one-dimensional gain below .01 on each primary axis and below .025 jointly. Expect bigger opportunity varying the admissible route odds than rescaling raw C within catalogue alone, and substantially greater owner-specific headroom. A strong pooled gain confined to a single library or measured only after selecting per subgroup does not demonstrate generalization.

CPU-only via cpujob. Fixtures 2 CPUs, 3G, 34s, floor .6 CPU-s/.2 GiB for imports, estimate 2–7 CPU-s and .75 GiB. Full bound and controls 2 CPUs, 3G, 82s. Floor ~3 CPU-s, .6 GiB for one authenticated projection and evaluation joins plus sorting ~2M one-dimensional crossings and evaluating triangle certificates. Estimate 8–48 CPU-s (.014 CPU-h), 1.3 GiB RSS, no GPU. Retain a single aggregate report. Bound work by an explicit gap or a subdivision budget. Never interpret a truncated lower estimate as the upper bound.

### 2026-12-11 · Pinned route controls, before grading

Use prior e1b477c9 and [seed-stripped](../../scripts/v34/slate_prior_route.py) fbbbedfa on projection 7bf65f43. The seed coefficient contributes on 4,472 generated rows. Include both full and stripped variants. Surface anchors are increments −2, −1, −.5, 0, .5, 1, 2 on each axis. The second joint family adds the log equal-route key probability relative to uniform over distinct retained keys and the log likelihood update holding route masses fixed, including writer. The first joint family uses C and L as archived. Target residual two-dimensional bound width .00001, up to 2,400 longest-edge subdivisions per family and packet. Scalar limits remain unconstrained. Use the group's own normalized weights inside each library, retain the fixed historical mixture when summing independent library maxima. No new ancestry or score claims.

### 2026-12-11 · Complete retained-order result

37021 passed all six fixtures, including simultaneous crossing ties, cutoff ties, missing answers, shared membership with no writer likelihood, positive and negative rays, and complementary axes. 37023 [report](../../data/tmp/v34_prior_limits_20261211/report.json) 059be4dd9670809983c60e4dbf2e94a775d8a899975989b77cd667f9aef5eca7 reproduces the Direct order grades. CPU 3.70 s, RSS .749 GiB, .52 GiB anonymous. One pass over packed arrays and a per-crossing scalar sort sufficed. Each two-dimensional solve required 370–656 subdivisions, staying below the 2,400 cap. Zero GPU.

The held-library and panel Direct stages score .778125 and .787209 on the 845 historical owners. The perfect retained-order oracle is .938874 under the same .85/.15 weights. The following are **in-sample upper limits**, using separate answers to optimize each indicated group. Each single direction contains all real additive coefficients including zero. Only the grouped columns let the coefficient differ by subgroup. For example a grouping by class would need the unavailable member/masked answer.

| Correction on Direct | Library packet, pooled | Per library | Per class | Per owner | Panel packet, pooled |
|---|---:|---:|---:|---:|---:|
| Catalogue curation C | .00599 | .01281 | .03356 | .06295 | .00240 |
| C within catalogue | .00570 | .01076 | .00599 | .05744 | .00207 |
| Catalogue log mean mass | .00131 | .01056 | .03664 | .05528 | .00102 |
| Binary catalogue membership | .00168 | .01195 | .03720 | .05528 | .00078 |
| Original log_pi incl. generated | .00417 | .01901 | .01022 | .06966 | .00176 |
| Without measured seed term | .00464 | .01880 | .01032 | .06921 | .00164 |
| Same, equal mass catalogue vs generated | .00793 | .02118 | .01516 | .07286 | .00347 |
| Equal-route vs equal occurrence | .00759 | .01145 | .01049 | .06661 | .00442 |
| Three-route law with catalogue curation | .00879 | .01756 | .01306 | .06855 | .00349 |
| Raw likelihood L | .00368 | .00838 | .00616 | .05564 | .00111 |
| Conditional L at fixed route odds | .00485 | .01358 | .00499 | .06259 | .00082 |
| Also update searchable route odds | .00445 | .01269 | .00826 | .05491 | .00097 |
| Direct explicit evidence plus shared interaction | .00534 | .01088 | .01265 | .06322 | .00218 |

For library Direct the positive ray raises the C ceiling by .00599 and the negative ray by only .00004. The corresponding figures for L are .00001 and .00368. A larger absolute likelihood coefficient can double-count evidence already encoded in the search ranks and gaps. Removing the explicit Direct evidence interaction pair gives +.00301 [−.00108,+.00728], while removing the six proposal terms gives −.38480 [−.42122,−.35450]. Neither removal cleans the upstream selection. Isolated proposal RR .77424. C1 is identically zero on this archive.

| Joint family | Library Δ interval | Panel Δ interval |
|---|---:|---:|
| C and L | [.0061621,.0061655] | [.0032167,.0032264] |
| Three-route prior and conditional L | [.0134556,.0134624] | [.0071488,.0071489] |

Intervals above enclose the best attainable **empirical** gain, including both signs, and describe numerical resolution only. For each finite triangle, if the rival score minus truth exceeds all three linear tie tolerances at every vertex, that rival remains ahead everywhere. For a forced tie-or-better, a single common lower linear witness suffices. Use these counts to upper-bound RR and keep an attained value as lower bound. Infinite vertices need only weak inequality on the first test. The branch optimizer never uses an independent verification sample. The [solver](../../scripts/v34/prior_limits_solver.py) exports no maximizing weights.

The library packet prior increment at unit strength changes RR by −.00340 [−.01246,+.00472] for C, −.07515 [−.09912,−.05431] for raw L, −.00714 [−.01500,+.00046] for conditional L and +.00148 [−.00873,+.01023] for the route prior. These are fixed perturbations using 4,096 family draws. Clearing log_pi and the hybrid channel inside search before rebuilding the ranks and gaps costs .22814 [.19922,.26145]. Adding C directly after clearing leaves a deficit of .04051 [.02858,.05406]. This is extensive reliance on search priors through multiple pathways. The additive ceilings apply only to residual corrections at the last layer.

| Library | n | Direct | C limit | L limit | Route prior limit | Conditional L limit |
|---|---:|---:|---:|---:|---:|---:|
| Enveda 180 | 300 | .85012 | .00382 | .00308 | .00653 | .00750 |
| Enveda NP examples | 196 | .82775 | .00031 | .00212 | .02803 | .00509 |
| GNPS | 118 | .69656 | .00529 | .00096 | .01049 | .02143 |
| MoNA | 45 | .70606 | .02634 | .01506 | .00802 | .00597 |
| Other | 22 | .74134 | .05455 | .05303 | .05159 | .03636 |
| Pluskal MS2 | 45 | .84764 | .06348 | .02594 | .04817 | .02397 |
| RIKEN | 60 | .61623 | .00702 | .00546 | .00372 | .01127 |
| SpectraVerse | 59 | .73011 | .03331 | .02623 | .03333 | .03313 |

Each library row gets a separate oracle, normalized within that library and using the original relative weights. There is little headroom for simple catalogue rescaling in the two largest libraries. The optimistic masked-only catalogue membership increment .15070 versus the pooled .00168 illustrates the danger of rewarding a known mask. Numeric prior effects, induced route frequencies and support leakage remain entangled. No claim that a hidden acquisition has the same incidence.

### 2026-12-11 · Registered upstream sensitivity

Residual weights do not cover changes to the original search ranks. The [clear-prior endpoint](2026-12-11_v34_slate-prior.md) changes both log_pi and channel_term. The [inverse attribution](2026-12-11_discovery_inverse-mechanism.md) preserves the original search. No continuous bound on rescoring every raw primary drawing appeared in the record search. Separate C, L, generated prior and hybrid channel terms upstream. Keep the original 34,615 retained keys, inverse and writer terms and observed drawing features. Re-evaluate every raw primary drawing (inside the original 429,665-key union), canonical maximum, average tie rank among all search keys, gaps and the two Direct proposal features. The one owner without writer keeps the changed raw-search scores. Require original and jointly cleared endpoints to match both archived packet controls. The hybrid channel remains frozen when testing C and L. This is sensitivity to a partial intervention, as that channel itself depends on the likelihood.

Primary bound varies each C and L multiplier from zero to two, separately and jointly. Compare the two Direct packets. Include unit, half, zero, 1.5 and twice for fixed effects, and separately remove generated log_pi, all log_pi, the hybrid channel or both log_pi and hybrid. No extrapolation outside this rectangle, no support change or purported deployment gain. Predict the upstream optimum adds <.02 RR on the library packet, and a loss exceeding .1 from removing C alone.

Use branch bounds from all drawing scores at each box center. Bound each pair's maximum movement by the difference of the two winning drawings' slopes times the half-widths plus the maximum overtaking margin of alternative drawings. The same bounds apply to gaps, and bounding every pair bounds each rank. Both search coefficients are nonnegative. Propagate bounds through log scores and tie-aware RR. Resolve constant owner contributions once per box and keep a valid residual bound on exhaustion. Target width .00005 with 1,000 subdivisions per family. Numeric checks against finite grids on fixtures and both real endpoints. No export of a chosen coefficient.

CPUjob 2 CPUs, 3G, 42s for fixtures. Numba compilation plus fixture import floor ~1.5 CPU-s/.4 GiB, estimate 3–10 CPU-s/.8 GiB. Full calculation under 2 CPUs, 3G, 79s, floor authenticated input pass ~2 CPU-s/~.8 GiB plus one vectorized rival comparison per selected key and trial box (~12M at full support, fewer after pruning). Estimate 6–45 CPU-s/.013 CPU-h and 1.3 GiB. Zero GPU. Additional aggregate upstream.json in the same experiment directory.

### 2026-12-11 · Upstream bound with fixed retained candidates

37144 passed the two upstream fixture groups, with a 49-point differential check including tied rank, alias switch and competing omitted keys. 37145 [upstream.json](../../data/tmp/v34_prior_limits_20261211/upstream.json) c1a23dbaad38531e73b7e1aec184178c0ecd0d340774b21697909b2b3366d0e0. 13.71 process CPU-s, .912 GiB RSS, .70 GiB anonymous. 419,395 raw drawings yield 419,280 search keys. The 10,385 writer-only slots complete the 429,665-key historical union. The same 34,615 keys always reach the last layer. Original and jointly cleared archive scores matched to 1e−11 or better in both packets.

| Fixed intervention | Library-stage mixed Δ [paired 95%] | Member Δ | Masked Δ | Panel-stage mixed Δ |
|---|---:|---:|---:|---:|
| Remove catalogue C | −.20846 [−.23357,−.18334] | −.26311 | +.10122 | −.20269 |
| Half C | −.04037 [−.05587,−.02697] | −.05964 | +.06882 | −.03743 |
| Double C | −.01342 [−.02340,−.00419] | −.00195 | −.07840 | −.01579 |
| Remove generated portion of log_pi | −.01718 [−.02560,−.00870] | +.01252 | −.18546 | −.01629 |
| Remove all log_pi | −.14057 [−.16477,−.11983] | −.14040 | −.14153 | −.13862 |
| Remove hybrid channel | −.12010 [−.14153,−.10131] | −.16167 | +.11545 | −.11910 |
| Remove L | −.12391 [−.14230,−.10357] | −.13263 | −.07448 | −.14070 |
| Half L | −.00608 [−.01530,+.00235] | −.00210 | −.02863 | −.01098 |
| Double L | −.02007 [−.03310,−.00887] | −.02984 | +.03524 | −.02607 |

Removing generated log_pi also removes the learned seed contribution. The large opposite responses to catalogue curation and generated log_pi show why removing them together cannot isolate either. Keeping the hybrid term fixed preserves an indirect path from both.

| Upstream multiplier family 0–2× | Library packet gain enclosure | Panel packet gain enclosure |
|---|---:|---:|
| C alone | [.0054477,.0054651] | [.0026266,.0026574] |
| L alone | [.0036607,.0041386] | [.0003773,.0028774] |
| Joint C,L | [.0060911,.0063179] | [.0026266,.0057383] |

The joint panel lower bound inherits the better point from C alone. C alone needed 30 splits. L and the joint rectangle hit 1,000 splits, retaining an explicit upper allowance. The bracket covers only these two raw terms and the stated ranks/gaps. Varying the hybrid function, adding information, or redrawing the top 25 could produce larger gains.

### 2026-12-11 · Registered corner attribution and numerical check

[Earlier LightGBM attribution](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md) found catalogue dominant over an older base. The opposite masked and member reactions here warrant explicit interaction accounting. Compute all 16 subsets of catalogue C, generated G including seed, hybrid H and likelihood L **from the original raw columns**, retaining C1 everywhere. Use the two fixed Direct packets and 4,096 paired family draws. Report marginal RR contributions averaged over all 24 addition orders and second finite differences averaged over the orders where two components enter together. Verify the contributions sum to the full-minus-empty difference per owner. Compare previous subtraction-based zero settings to direct reconstruction. When removing L, ties in priors could expose arithmetic cancellation in exact search ranks. Expect catalogue to dominate members, generated to contribute most on masked, and at least one non-additive interaction exceeding .02 mixed. Descriptive, conditional on fixed support, all remaining Direct fields unchanged. No tuning, holdout or deployment.

Separately refine the two unresolved intervals. Reuse the existing certified lower values. Avoid repeatedly splitting singular numerical endpoints, prioritise the remaining width over both current incumbents and carry every unresolved box into the final upper value. A refined interval must intersect the first result. Target .00005, at most 3,000 splits with half-width floor 1e−9 for efficiency. A tie at that floor is unresolved. Preserve the first report with its source digest a5474041. CPUjob 2 CPUs, 3G, 80s. Floor prior authenticated roster plus one pass over the raw slots and interval comparisons (~4 CPU-s and .9 GiB), predict 8–51 CPU-s/.015 CPU-h and 1.3 GiB. Fixture budget as before. Zero GPU. One extra aggregate decomposition.json.

### 2026-12-11 · Interaction attribution and arithmetic correction

37211 passed all nine tests. 37213 [decomposition](../../data/tmp/v34_prior_limits_20261211/decomposition.json) 907b769872b538407d88558a5c36fe3c8926dedd877107229aefe6e59993e624 costs 15.39 process CPU-s, .845 GiB RSS and .60 GiB anonymous. All 419,395 primary C1 terms are zero. The first-order effects below sum to .778125 − .524589 on library Direct and .787209 − .559132 on panel Direct. Empty still scores the same candidates using other Direct features. All intervals are pointwise, conditioned on that historic support and pooled fit. The two-source interactions are second differences, separate from this allocation.

| Search contribution averaged over orders | Library Δ [95%] | Members | Masked | Panel Δ |
|---|---:|---:|---:|---:|
| Catalogue C | +.18323 [+.16298,+.20622] | +.23333 | −.10067 | +.16421 |
| Generated G, including seed | −.11679 [−.12706,−.10641] | −.16706 | +.16805 | −.11964 |
| Hybrid H | +.09767 [+.08517,+.11254] | +.14465 | −.16858 | +.09172 |
| Likelihood L | +.08943 [+.07402,+.10276] | +.09695 | +.04682 | +.09178 |

L helps both owner classes on this allocation. The other three reverse sign. The largest interactions are G,H +.14883 [+.13566,+.16412], C,G +.12743 [+.11261,+.14018], C,H −.08558 [−.10239,−.07142]. G alone scores .22639, whereas adding G last improves RR by .01718. With C and L alone the score is .76337 vs .77812 with all four. This supports preserving G and H together when changing evidence. Such contrasts are descriptive of the search features through rank and gap, with many underlying inputs held constant.

Correct the interpretation of the zero interventions above. 37145 subtracts the removed term from the archived sum. 37213 forms the reduced sum explicitly from original components. Tiny cancellation differences can break exact search ties, changing a Direct score by up to .4651. Under direct reconstruction removing C gives library .569679 rather than .569660 and panel .584533 rather than .584518, one owner each. Removing L gives library .654255 (+.000041, three owners) and panel .646838 (+.000329, five owners). Baseline, clear, no generated, no hybrid and no log_pi agree for every owner. Use direct reconstruction for the corner measurements. The continuous limits retain their registered additive perturbation of the stored raw score, exact rank comparisons and conservative uncertainty around near ties.

Refined L-only limits [.0036607,.0041386] library, [.0010655,.0011034] panel. Joint C and L refined limits [.0060911,.0063179] library and [.0026266,.0028510] panel. Reprioritizing boxes using both current witnesses tightened panel. The L-only numerical uncertainty remains on library, and both joint upper bounds retain unresolved boxes after 3,000 subdivisions. No widening beyond the interval arithmetic is assumed. The rough .00632 upper conclusion holds.

### 2026-12-11 · Registered channel susceptibility

The large G,H interaction makes that pair a distinct test from C,L. The original code at 204bc8ded, scripts/eval/v31_prior_head_and_loco.py lines 1140–1154, exports H by subtracting the named parts from the total. In the additive path this acts as one generated versus catalogue offset per owner. Verify its spread separately within each source on all raw drawings. For the signed G,H axes vary their raw multipliers independently in [0,2] and certify the best empirical mixed gain over each packet. Same slots and bounds, 1,500 branch splits, width .00005, half-width floor 1e−9. Compare uniform generated odds. If H differs only by route within each owner to <1e−10, replace the generated shift by the simple unweighted mean of owner shifts (each with at least one generated search entry), leaving catalogue and generation route terms and every other measurement in place. For a more generous constant-shift control bound performance across every constant in the empirical shift range extended to include zero. No label-derived parameters or chosen coefficients. Preserve the original acquisition selection, hence this cannot estimate a true admission probability. Expect pooled G,H gain below .02, and variable H to outperform a uniform channel mean, especially on masked queries.

CPUjob 2 CPUs, 3G, 66s. Floor previous one-pass projection ~2 CPU-s and .8 GiB, plus active branch comparisons, estimate 6–35 CPU-s (.010 CPU-h), 1.2 GiB peak. Fixture rerun 2 CPUs, 3G, 36s, ~2–7 CPU-s and .7 GiB. Zero GPU. Retain aggregate channels.json in the same directory.

### 2026-12-11 · Static price versus query-specific channel evidence

37236 passed all ten tests. 37237 [channels.json](../../data/tmp/v34_prior_limits_20261211/channels.json) 874420c7c1913ece1e3b8d61c0a6084ca891dc086e4c3ad567faf2c5d5190ab1. CPU 9.44 s, .865 GiB RSS, .65 GiB anonymous. Both search channels were present for every owner. Within an owner and channel the largest H spread over any raw drawing was 4.36e−13. Replacing the small deviations by the cell midrange changed zero Direct RR values for either packet. The generated-minus-catalogue difference had mean −3.183, SD 1.053, range −8.666 to +1.072. Its 5th and 95th percentiles were −4.699 and −1.078.

| Change to primary search | Library packet mixed Δ [95%] | Panel packet mixed Δ [95%] |
|---|---:|---:|
| Remove H only | −.12010 [−.14153,−.10131] | −.11910 [−.14053,−.10066] |
| Replace H by one mean across owners | −.00045 [−.00458,+.00359] | −.00192 [−.00583,+.00137] |
| Remove G,H together | −.01475 [−.02293,−.00758] | −.01061 [−.01827,−.00377] |

The mean replacement changed 55 library-packet outcomes, member Δ+.00111 and masked Δ−.00932. Panel had 45 changes. A small mixed effect can conceal cancelling changes to individual decisions. Null inclusion in the intervals leaves the value of query-specific H unresolved. Most of the removal effect can be reproduced by a common generated-key penalty. The mean uses this full development population as an unlabelled diagnostic. It is not a training-only calibration.

Even with labels the best common shift in the observed range can gain only .000833 library or ≤.000949 panel. Joint rescaling of the original G,H over 0–2× gains at most .001979 library and .002302 panel. Both intervals closed to .00005 (27 splits constant, 778 joint). A large deletion loss or interaction is poor evidence for headroom from reweighting. A direction worth testing independently would need to distinguish which specific leaders to displace with information that fixed channel prices cannot express.

The four aggregate reports consume 425,791 bytes. Reproduction uses the documented CPU limits and the modules scripts.v34.prior_limits, scripts.v34.prior_limits_upstream, scripts.v34.prior_limits_decompose and scripts.v34.prior_limits_channels in that order. They refuse to overwrite their reports. The decomposition is pinned to the cited first upstream archive. Refinement reprioritizes boxes after improved witnesses and skips exactly duplicate affine drawings. The initial archive remains the authority for the first interval read. No component produces a selected coefficient vector, new training data or held scores.
