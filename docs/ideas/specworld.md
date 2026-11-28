---
idea: specworld
title: SpecWorld, one spectral-molecular model in place of the component stack
status: building
since: 2026-11-27
pitch: one shared molecule trunk and one spectrum-and-analog trunk feed whole-slice retrieval, hybrid fragmentation physics, a joint judge and a generator, replacing 8 of the served stack's 10 components
topics: architecture, neural-ranker, retrieval-recall, forward-model, generation
code: src/casmi/specworld/
---

# SpecWorld, one spectral-molecular model in place of the component stack

## Claim

The served stack stitches 10 models and heuristics together across scalar bottlenecks: Stage-1 retrieval, E2E,
Forward-v4, TreeCross, two writers, CoreDecorator, Omni V4, the Stage-2 LightGBM, and the C3 router. Each reads
its own representation, so improving one rarely lifts the whole, and adding a strong engine's score to the GBDT
breaks the permutation gate. SpecWorld replaces 8 of them with one complex
([design](../specworld-design.md)) of four modules on two shared trunks:

1. `MolTrunk` (a graph transformer over each structure, giving atom, fragment and retrieval-slot states) and
   `SpecAnalogTrunk` (all of a query's scans with neutral-loss attention, aligned to its library analogs at zero
   and Delta-M shift), with whole-slice retrieval over the formula's catalogue.
2. `HybridFragPhysics`: an exact 2-cut and isotope cascade likelihood, plus a continuous channel for the
   intensity the cascade leaves unexplained, with signed peak residuals and a per-atom error map.
3. `ComplexJudge`: joint attention over database and generated candidates, with a same-formula peak comparison
   and an antisymmetric pairwise difference head (`antisymmetric-pair-arbitrator`).
4. A generator for candidates no database holds, guided by the error map and the analog shift.

The parts synergise: every module's gradient trains the shared trunks, so a better judge raises retrieval recall
and analog alignment tells the generator which atoms changed. That is the reason to replace the pieces together
rather than one at a time.

## Attempts

### 2026-11-27: modules 1 and 2 merged (c133c084, c0556553); 3 and 4 in progress

The trunks, whole-slice retrieval and the physics module are on main with unit tests and an isolated physics-v1
baseline record. The judge and the generator are being built. The user directed (2026-11-27) that the generator
be one-step rather than an edit loop (`one-step-deep-generator`), and that any training on its own samples follow
AF3's supervised confidence route (`rollout-confidence-head`); RL is optional.

Failure locus: pending

### 2026-11-27: isolated component baselines (core-v1 87c4073f, physics-v1 59766e94, judge-v1 28044)

All three scoring modules completed fast isolated component reads before joint trunk training:
- `core-v1` (28013/28020, 355s fit, 122s eval over 8.26M drawings, analog context disabled): recovered `65/111`
  (`58.6%`, `53/91` donor-disjoint) of legacy Stage-1 `k128_pruned` misses, while W1 disj R@128 was `.3726` and
  NP500 perm `.1499 / rho .752` because `63.1%` (`151,771/240,400`) of training bags were singletons (`K=1`) and
  only `21.6%` had wrong-spectrum pairs ([record](../experiments/2026-11-27_specworld_core-v1.md)).
- `physics-v1` (27993/27994, 191s isolated 833 KB adapter): `NP500 .3084`, `W1 .0294`, `H1 .0201`, `perm .1287`;
  code audit isolated 4 exact defects (missing `-2H..+2H` H-transfers, observed-peak leakage into generative prior,
  scalar `noise_logit`, candidate bias in `ll_unexplained`), all fixed in `physics-v2` (28038 running;
  [record](../experiments/2026-11-27_specworld_physics-v1.md)).
- `judge-v1` (28030/28044, 122s held eval on frozen `physics-v1` states): lifted every panel over frozen `physics-v1`
  (`NP500 .3163 -> .3206`, `W1 .0631 -> .0658`, `H1 .0487 -> .0533`) and dropped `table_perm` to `.0649`, while
  inheriting `physics-v1`'s weak baseline and `rho .465` and leaving `IsoDiff` near zero (`median_max_isodiff .008`
  vs Stage-A span `4.07`; [record](../experiments/2026-11-27_specworld_judge-v1.md)).

Failure locus: implementation (isolated component adapters: singleton bags & disabled analogs in core-v1; missing
H-transfers & peak leakage in physics-v1; judge-v1 fed frozen physics-v1 without auxiliary IsoDiff loss or AF3
Tanimoto regression)

### 2026-11-27: Core v2 competitive and analog-enabled fit stopped after ranking plateau

[Core v2](../experiments/2026-11-27_specworld_core-v2.md) gave every one of the 240,400 signed owners 16 distinct rivals and a copy-disjoint wrong-spectrum view. The fitted analog path used guarded measured nominations on 136,704 visits after radius dropout. The 20,034-step fit took 300.3 s. Final-window median ranking CE was 2.83012 against the K17 uniform reference of 2.83321, with median null loss .00295. The lead stopped evaluation before scores. No new held recall or SwapGuard number was measured.

Failure locus: objective. Full supervision coverage did not prevent near-uniform training preference under the v2 null penalty. The observed losses are consistent with low score amplitude, with no direct slot-norm measurement.

### 2026-11-27: Core v2b cosine learning gate

[Core v2b](../experiments/2026-11-27_specworld_core-v2b.md) used unit slot/query directions, learned tau and detached relative-null variance on the v2 roles. Its final-100 median ranking CE was 2.81125 against the 1.80 gate and 2.83321 uniform reference. Raw vector norms grew while tau stayed near 16 and both score spreads remained below .08 in the final-window medians. The full fit and held read were withheld.

Failure locus: objective. Removing raw norm shrinkage from retrieval scoring did not yield strong learned preference in the signed K17 diagnostic.

### 2026-11-27: Core v2c covariance-only learning gate

[Core v2c](../experiments/2026-11-27_specworld_core-v2c.md) replaced v2b's variance ratio with squared correlation on the same signed K17 prefix. At 500 steps, final-window median ranking CE reached 2.76448 and right-score SD .21239, missing the 1.80 and .50 gates. The covariance term passed the radial scale check. The full fit and held read were withheld.

Failure locus: objective. Removing the incentive to shrink null-score amplitude increased the observed score spread, with limited rank learning on this prefix.

### 2026-11-27: Held retrieval from the joint EMA

The [step-4,000 joint EMA read](../experiments/2026-11-27_specworld_core-joint-read.md) evaluated 8.26M catalogue drawings. W1 donor-disjoint R@128 was .32166 versus core v1's .37264, with 53/111 versus 65/111 legacy-pruned recoveries overall. Same-checkpoint analog conditioning added .00409 to donor-disjoint R@128. The archived NP500 perm MRR .09193 passed, while the fixed-right replay .13318 and median rho .67875 failed.

Failure locus: unexplained. The checkpoint paired lower recall with better but still insufficient wrong-spectrum behavior. The experiment changes joint supervision, budget and input conventions together, so it cannot identify a causal effect of the physics or judge gradients.

### 2026-11-27: Core centered slot retrieval

[Core centered](../experiments/2026-11-27_specworld_core-centered.md) applied a signed fit-only centering vector to a bilinear routed-slot score. Frozen initialization r² fell from .78254 to .51720 across 384 independent signed audit queries. Ranking stayed near uniform during 100 updates with rank loss alone. At 500 updates the final-window medians were CE 2.83519, right SD .09198 and r² .65290. The held read was withheld.

Failure locus: unexplained. Global centering removed measurable common-mode correlation at initialization. The remaining correlation and weak learning leave the roles, candidate-space geometry and moving-reference effects unresolved.

### 2026-11-27: Unified end-to-end joint integration, SwapGuard rho pass, and 0-NaN T4-FP16 serving (`e2e-v1` / `e2e-v2b`)

[SpecWorld E2E v1/v2b](../experiments/2026-11-27_specworld_e2e-v1.md) assembled Modules 1–3 with pluggable Module 4 (`EditorProtocol`), zero-RDKit V4 collation, bit-exact `K`-chunked inference (`score_bag_chunked`), and full replacement evaluation across `W1 disjoint_1713`, `NP500`, `H1-154`, Truth-Deletion C3 `{C_DB \ {truth} U C_Gen}`, and SM75 T4-FP16 serving. On 100 `np500-table` queries with live analogs, padded candidates, and flash/cuDNN SDP disabled, fixing FP16 matmul overflow in `HybridFragPhysics`/`MolTrunk` (`autocast(enabled=False)` on fragment/atom reductions) cut FP16 NaNs from `1,495 -> 0` (`max_abs_err 0.058`) at **`1.14 GiB` peak VRAM** and **`0.96 min` extrapolated for 400q on 1x T4** (~250x faster than `active-v7`). Fixing the `wrong_spec` analog shortcut, singleton V4 bags, and adding `ComplexJudge` uniform-KL + `_swap_rank_covariance` + `_isodiff_ranking_loss` dropped SwapGuard `median_rho` from `.2282 -> .1048` (**PASS `<= .15`**) and lifted C3 joint `{C_DB U C_Gen}` MRR@25 (`.1462 -> .1728`), while right-spectrum ranking (`NP500 .2897`, `H1 .0328`, `W1 disj .0296`) and `table_perm` (`.1058`) remained bounded by pre-`physics-v3` `HybridFragPhysics` (`1.4–2.6%` peak hit sum) and unwired analog atom states.

Failure locus: implementation & physics backbone (pre-`physics-v3` 2-cut module hit only 1.4–2.6% peak mass; `analog_h_atom` not yet wired into `SpecAnalogTrunk`; 6k steps = 0.28 epochs of 169k multi-rival V4 owners). Next joint fit rides directly on merged `physics-v3` (`NP500 .5126`, `perm .0861 PASS`).
### 2026-11-27: Bernoulli substructure posterior over whole formula slices

[Substructure v1](../experiments/2026-11-27_specworld_substructure-v1.md) trained the spectrum trunk on all 240,400 signed V4 owners using cached Morgan targets and guarded analog fingerprint transfer. Against Core v1, R@128 rose from .37264 to .65149 on W1 donor-disjoint and from .68200 to .81400 on NP500, while H1 was .71429 versus .72078. It recovered 72/111 legacy W1 K128-pruned truths versus 65/111. Disabling donor context on the same EMA lowered W1 donor-disjoint R@128 to .52638.

Failure locus: objective. Fit-only conditional residualization reduced archive permutation MRR relative to formula-prior odds (.14161 to .12019), while increasing matched rank agreement (.47652 to .53172). The model failed the fixed-right replay too (.17257). Dense bit supervision and donor transfer produced a usable recall diagnostic, with a remaining correlated-swap failure.

### 2026-11-27: Substructure v2 signed-swap projection

[Substructure v2](../experiments/2026-11-27_specworld_substructure-v2.md) fit four resident epochs and weighted each guarded donor's cached Morgan bits by measured alignment. Removing shared directions estimated from the signed swap controls reduced matched fixed-right rho from .53260 with formula odds to .12946. Archived permutation MRR .11346 and fixed-right replay .14697 stayed too high for serving. V2 formula odds reached .68512 W1 donor-disjoint R@128, versus .63730 after projection and .65149 in v1. V1's exact depth-128 union with legacy reached .89803 W1, .86573 W1 donor-disjoint, .97200 NP500 and .92857 H1.

Failure locus: objective. The projection removes substantial cross-acquisition agreement alongside some retrieval signal. It does not make the wrong spectrum incompatible enough to meet the archive MRR gate.

### 2026-11-27: Exact per-drawing empirical null moments

[Substructure v3 null](../experiments/2026-11-27_specworld_substructure-v3-null.md) rescaled the unchanged centered v2 raw-bit numerator by each drawing's empirical wrong-spectrum SD. The fit-bank moments checked out and independent audit median SD was 1.02066. Matched rho fell from .48947 to .37179 on the same numerator, but archived permutation MRR rose from .12397 to .12711. W1 disjoint R@128 was .64945, between v2 projected .63730 and v2 formula odds .68512.

Failure locus: objective. Equalizing each drawing's marginal null moments reduces part of the correlation. It does not remove shared directions between candidates or make the wrong spectrum sufficiently incompatible.

### 2026-11-27: Cached Morgan r3 and atom-pair bits in substructure retrieval

[Substructure v3 families](../experiments/2026-11-27_specworld_substructure-v3-families.md) added both families from the existing catalogue on all 8.26M drawings. Formula-odds R@128 was .66900 W1 disjoint, .82200 NP500 and .77273 H1. Within the same EMA, adding the family scores gained .00800 on NP500 and .03247 on H1, both with confidence intervals spanning zero, and lost seven of 111 W1 prune recoveries. Four captured epochs took 119.8 s at 47.8% job-attributed GPU busy.

Failure locus: objective. Summed independent Bernoulli odds over richer hashed bit families did not consistently improve recall. The measured comparison leaves wider trunks and learned matching between families outside its scope.

### 2026-11-27: Signed source offsets on top of the frozen wide fingerprint posterior

[Substructure v4 source](../experiments/2026-11-27_specworld_substructure-v4-source.md) fit provenance offsets on 352 competitive V4-embargoed calibration owners outside the frozen encoder's fit. Pure to adjusted R@128 moved .71784→.77485 W1 and .66900→.71921 donor-disjoint, both past legacy retention. NP500 .822→.852 and H1 .77273→.77922 remained below legacy. It recovered 86/111 W1 prune misses, up from 73/111.

Failure locus: objective. Explicit source membership accounts for .030 of the NP500 gap under the signed sampler, with .108 remaining. This is a separate source-assisted retrieval lane.

### 2026-11-27: Expanded posterior with shared projection and exact null variance

[Substructure v4 swap](../experiments/2026-11-27_specworld_substructure-v4-swap.md) projected 32 shared signed modes from frozen 8,192-bit query residuals. Exact per-molecule null variance reduced archived permutation MRR from .10736 to .10412 while matched rho moved from .04519 to .07825. Both rho values passed. The combined law missed the archived MRR gate and all three whole-slice recall requirements.

Failure locus: objective. The common subspace contains substantial useful ranking signal. Exact null variance does not recover this signal after projection or force the wrong spectrum below the fixed archived MRR threshold.

### 2026-11-27: Discriminative listwise substructure retrieval with native swaps

[Substructure v5](../experiments/2026-11-27_specworld_substructure-v5-listwise.md) optimized exact same-formula rival scores, signed wrong-spectrum penalties and dense bit BCE through the same 8,192-bit inference head. Source adjustment reached .87756 W1, .84472 W1 donor-disjoint and .92000 NP500. H1 fell to .74675. The native pure score improved archived permutation MRR from .12120 to .095157 and matched rho from .55765 to .28203. Both still miss the .095/.12 gates. [Exact guarded Tanimoto](../experiments/2026-11-27_specworld_substructure-v5-direct.md) found complementary analog hits, but reserve-fitted addition gained one net NP500 hit and reduced W1 and H1 recall.

Failure locus: objective. The combined training substantially improves W1 recall and weakens the common mode without projection, while residual within-bag agreement remains. This comparison leaves the independent effects of listwise ranking and wrong-spectrum penalties unresolved.

### 2026-11-27: Light shared-mode projection and stronger native swaps

[Light V5 projection](../experiments/2026-11-27_specworld_substructure-v6-projection.md) removed 4–16 shared directions without mean subtraction or per-drawing rescaling. K8 retained NP500 at .83600 and gained .04545 H1, but lost .02102 W1 donor-disjoint. Its archive permutation MRR and rho were .10346/.28727. All four depths missed both SwapGuard gates and the W1 recall retention allowance.

[Substructure V6](../experiments/2026-11-27_specworld_substructure-v6.md) continued V5 with 3.5× relative null-dispersion and Pearson weights, complete CE dropout and independent analog-slot dropout. Source R@128 reached .89474 W1, .86457 donor-disjoint and .92800 NP500. H1 stayed .74675. Pure archive permutation MRR and rho improved to .09336/.25449, still above .090/.12. The signed progress rule stopped after four epochs, with final-window squared Pearson .17666.

Failure locus: objective. Stronger native suppression modestly reduced matched agreement while improving right MRR and W1 retrieval. The CE-present group accounted for most source-calibrated gains. Neither the light linear projections nor the joint V6 treatment resolved the missing-acquisition performance gap.

### 2026-11-28: Candidate L2 normalization and K32 signed formula lists

[Frozen V6 L2](../experiments/2026-11-27_specworld_substructure-v7-frozen.md) lowered nnz association with absolute null score from .18158 to .07049. Matched rho increased .25449→.28407. [V7](../experiments/2026-11-27_specworld_substructure-v7.md) normalized exact binary candidate norms in both fit and serving score paths, used wider signed formula lists and six guarded views, and masked complete CE in half of fit acquisitions. Source R@128 rose to .90936 W1, .88616 donor-disjoint and .94000 NP500. H1 fell to .71429. Native right K64 MRR .36839 and matched rho .21818 improved over V6, while archive perm .10503 worsened.

Failure locus: objective. Null scale and shared order do not move together under frozen L2. The native joint treatment improved retrieval on W1 and the CE-present NP500 subset, with both SwapGuard thresholds and the H1 target still unmet. A broader K lowered the training r² permutation baseline to .0730, above the full K32 value of .03226 due to short lists.

### 2026-11-28: Rival attention over legal catalogue and generated offers

[Served-slate ranker](../experiments/2026-11-28_ranker-union_served-slate.md) binds the V7 query
encoder to the first legacy Stage-1 formula, then uses an exact-key union with the signed
legacy offers. On H1, legacy K128 plus V7 K128 reached .91558 recall versus .81818
(+.09740 [.04667,.15287]). V7 depth 512 reached .95455 (+.13636 [.07895,.19634]).
The ranker uses shared attention slots to read rivals and needs fold-safe scores on both
catalogue and generated entries to measure MRR, null-spectrum behavior and C3 transfer.

Failure locus: inputs. The existing full-V4 source checkpoints and old-slate
held scores do not supply family-out-of-fold source evidence for the ranker fit.

### 2026-11-28: Native Physics-v5 on the legacy-first V7 H1 slate

The exact Physics-v5 likelihood raises H1 MRR@25 from .18863 to .57580
(+.38717 [.31272,.46402]) on 38,814 fixed V7 offers with 128/154
truths represented. The shared-key archive check gives median within-query
score-rank rho 1.0. This supports the interaction between what V7 proposes
and how a second spectrum reader orders it. It does not measure the
joint learned ranker, C3 conversion, or replacement of the full release.
Failure locus: comparison. The prior .18006 Physics endpoint result measures ranking
on the archived K128 candidate process. Its magnitude does not transfer
to V7-issued rivals even when the endpoint and physical spectra match.

[Native profile and paired read](../experiments/2026-11-28_ranker-union_producer-crossfit.md).
### 2026-11-28: Packed HybridFragPhysics v5 exact branch

[Three complete passes](../experiments/2026-11-27_specworld_physics-v5.md) processed 4,805,094 signed scans in 281.66 s. SwapGuard passed with .08965 perm and .13939 median rho. The stronger exact branch reached .58418 NP500 table, .26997 W1 and .18006 H1 MRR@25. Its paired W1 difference to Forward-v4.0 was −.03974 [−.04953, −.03066]. The merge adds an isolated physics scorer and leaves joint training for a separate measured run.

Failure locus: unexplained. The standalone endpoint missed all four replacement gates. The [lattice coverage assay](../experiments/2026-11-28_specworld_physics-v6-ceiling.md) measures how much intensity remains outside the cascade support. The v5 comparison changes architecture, exposure, loss and duration together, so it does not isolate the contribution of support to ranking.

### 2026-11-28: Physics v6 precursor lattice

The [v6 geometry audit](../experiments/2026-11-28_specworld_physics-v6-ceiling.md) gained 9.33 pp raw product-ion TIC on NP500 versus cascade support, with +14.01 pp for sodium and +13.94 pp for precursors at or above 550 Da. A [cut-free graph-conditioned fit](../experiments/2026-11-28_specworld_physics-v6-lattice.md) covered 19.22M V4-embargoed visits in twelve passes, each under 437 s. The probe selected pass 11 as best at 2.38133 NLL and had one stale pass at the resource boundary.

Failure locus: budget. Two stale passes were required for endpoint release. A signed ranking, E2E fusion and SwapGuard verdict still needs a qualified endpoint.

### 2026-11-28: C3 routing and catalogue depth on the masked W1 archive

First-formula V7 at K512 adds 53 catalogue-present truths to
the historical W1 legacy shelf. Its total recall is .72154
on 1,713 donor-disjoint queries after masking every archived
C3 catalogue truth. The Writer V5 blind top-16 archive adds
302 exact keys, 291 on C3, and raises proposal recall to .89784.
Chemistry weighting changes that incremental effect to +.05402
[.04117,.07074]. This separates the catalogue-depth effect from
repeatable candidate issuance on the subset the writer covered.
Failure locus: comparison. The writer roster was outcome-selected.
The archive cannot establish the quality or cost of all-query
writer issuance, or what a learned candidate verifier would select.

[W1 archive union](../experiments/2026-11-28_ranker-union_w1-archive-union.md).

### 2026-11-28: Exposure check before fresh all-query Writer V5

The stock Writer V5 synthetic and formula-only eligibility
pools include 350 and 786 W1 donor-disjoint truth keys,
respectively. The current V4 copy embargo also intersects
101,890 scans admitted to its measured writer pack. The
shipped synthetic emission teacher uses the whole V4 fit
population, so filtering evaluation donors cannot turn it
into a family-out-of-fold producer.
Failure locus: data. The shipped V3 ancestry can't qualify
the strict V4 evaluation. The earlier .89784 W1 proposal
result remains a read of the specified historical offers.

[Writer audit](../experiments/2026-11-28_ranker-union_writer-all-query.md).
### 2026-11-28: Lattice v6 after plateau

[Three additional signed passes](../experiments/2026-11-28_specworld_physics-v6-continuation.md) qualified the original pass-11 EMA. The released scorer missed all four replacement gates and the SwapGuard perm threshold. The fixed E2E blend lowered aggregate MRR on all four right-spectrum lanes.

Failure locus: unexplained. Coverage gains and probe convergence did not establish useful candidate discrimination under the tested formulation.

### 2026-11-28: Physics lattice on the original H1 K512 proposals

Pass-11 lattice v6 scored .19044 MRR@25 against Physics-v5 .57580 on
38,814 identical offers. The paired difference was −.38535
[−.45241, −.31825]. Both ranked 128 available truths among 154 queries.
[Fixed-slate record](../experiments/2026-11-28_specworld_physics-v6-h1-k512.md)

Failure locus: unexplained. The control fixes proposal coverage and
drawing identity, so the measured deficit is in ranking.

### 2026-11-28: Candidate discrimination at fixed formula

W1 lattice v6 beat 69.8% of true-formula rivals, while the incumbent
beat 88.3%. The mean truth-to-best-rival deficit was −.1905 vs −.0911
per acquisition.
[Structure-spread diagnostic](../experiments/2026-11-28_specworld_physics-v6-structure-spread.md)

Failure locus: unexplained. The likelihood distinguishes structures
to some degree. The extreme rival scores still suppress rank.

### 2026-11-28: Reachable lattice with rank supervision

A single fit improved NP500 table by +.11375 [.08250, .14446] and W1
disjoint by +.02965 [.01867, .04046] over lattice v6. Permutation MRR
.09945 failed the .090 gate, while median rho .12089 passed. The four
right-spectrum panels remain below Forward-v4.0.
[One-fit record](../experiments/2026-11-28_specworld_physics-v7-reachable-listwise.md)

Failure locus: unexplained. Same-formula separation increased, but
high-scoring decoys and permutation MRR still restrict standalone use.

### 2026-11-28: Physically scored hard rivals on W1

Forward-v4.0 rejects 83.10% of the highest-scoring v7 rivals that
outrank truth, while it strictly wins 31.86% of those full bags.
Only 8.36% of the v7 highest rivals led v6.
[Fixed-slate audit](../experiments/2026-11-28_specworld_lattice-hard-rivals.md)

Failure locus: unexplained. Same-formula hard negatives from a frozen
earlier lattice would miss most of the new errors.

### 2026-11-28: Frozen enumerated physics plus a lattice residual

On competitive W1 disjoint isomers the residual adds +.02153 MRR@25
[.01181, .03158] to Physics-v5. On the original H1 K512 slate it adds
−.00676 [−.02237, +.00824]. The wrong-spectrum controls fail at .09713
permutation MRR and .16905 median rho.
[One-fit record](../experiments/2026-11-28_specworld_physics-v8-hybrid.md)

Failure locus: inputs. The learned residual's structure specificity
did not carry across H1 and the wrong-spectrum test. Keep Physics-v5
and Forward-v4.0 and park the lattice branch.
### 2026-11-28: All-query Writer V5 issuance cost

The stock proposal writer issued 6,400 novel keys on a fixed
400-query W1 capacity workload in 259.94 s on the FP16 5090
proxy. Canonicalization and novelty accounted for 181.11 s.
This prices the proposal path independently of DB rescoring
and holds truth labels closed.
[Issuance record](../experiments/2026-11-28_kaggle_v5-wide-issuance.md)

Failure locus: data. The stock checkpoint remains blocked by the
strict V4 ancestry audit. Physical T4 timing is pending.

### 2026-11-28: All-query clean Writer V5 on the masked W1 slate

The from-scratch Writer fit reached its signed held-loss plateau at
27,000 updates. On all 1,713 masked W1 queries it added 304 and 327
exact keys to fixed legacy+V7 at K16 and K48, reaching 89.90% and
91.24% proposal recall. Most new hits were C3. H1 and the
supplied-formula NP500 reference gained zero hits. Ranker-union
received the clean checkpoint and label-free offers.
[Blind recall record](../experiments/2026-11-28_writer-analog_writer-v5-v4.md).

Failure locus: budget. Exact chemistry took 465 of the 685 ms/query
measured on W1 for the shared 512-draw pool. The proposal recall result
does not measure selection by the final ranker.

### 2026-11-28: Chemistry-weighted clean K16 reach

On 881 timsTOF W1-disjoint queries, clean Writer V5 lifted
host-median-weighted masked-union recall from .85447 to .95293,
+.09846 [.07922, .12296] by paired family bootstrap. Of the
266 newly reachable truths, 257 were C3. The candidate retains
the v7-fix release as the paired control.
[Issuance and forecast record](../experiments/2026-11-28_kaggle_active-v8-clean-writer.md)

Failure locus: comparison. The masked reach tape ends before the
new ranker and placement policy. The release comparison needs paired
issued RR@25, including misses and changes to previously ranked truths.

### 2026-11-28: Clean K16 frozen-recipe SwapGuard

The 123-feature refit retained the original capped-prior
channels. On the official 500-query NP500 right and
permutation bags, relearning with clean Writer features and
issuing K16 offers independently on both views gave .76033
right MRR@25, .32178 permuted MRR@25, and .84242 median
Spearman on 429 usable queries. Both SwapGuard thresholds
failed. [Diagnostic record](../experiments/2026-11-28_kaggle_active-v8-clean-writer.md)

Failure locus: inputs. The shuffled view remains highly
rankable on the retained incumbent channels. Missing clean
Writer channels gave permuted MRR .32459, and adding their
measured values gave .32178. The test identifies residual
order stability at the whole-recipe level.

### 2026-11-28: Sparse K16 on the historical noprov control

The 52-feature no-provenance parent reproduced the archived
NP500 SwapGuard pass. Its models split on E2E, Forward,
TreeCross and measured two-cut support. They make zero
Writer splits. Appending clean K16 keys with null reader
inputs gave NP500 permuted MRR .08264 and rho .09091.
W1 chemistry-weighted MRR fell .00170 [−.00508,.00154].
The H1 and NP500 right lower confidence bounds both
fell below −.01.
[Fallback record](../experiments/2026-11-28_kaggle_active-v8-noprov.md)

Failure locus: inputs. The archived clean offer tape
supplies structures and Writer evidence. The frozen noprov
model depends on physical reader scores absent on the novel
drawings. The comparison measures the registered sparse
policy and associated query-relative changes.

### 2026-11-28: Frozen v7-fix Stage-2 clean K16 append

On the native 154-query H1 shortlist, all archived control
answers reproduced. Reusing the .518 boosters and their
existing feature schema, the append scored 1,841 new
drawings with frozen readers and rebuilt the comparative
Forward readout. H1 MRR@25 changed −.00686
[−.02771,+.01159]. The lower bound failed the
−.01 noninferiority limit.
[Frozen incumbent append record](../experiments/2026-11-28_kaggle_active-v8-v7fix-append.md)

Failure locus: inputs. The clean issue added no H1 truth
keys. Additional distractors and changed query-relative
features moved the order. This comparison stops at native
Stage 2, before the archived C2 placement policy.

### 2026-11-28: Clean K16 in the frozen v7-fix hypothesis slots

Keep the released C2 interleave and fixed member slots.
Give new clean hypotheses the same C2, A′ and F0 reads
as existing written hypotheses. On the complete 154-owner
H1 output, both arms had MRR@25 .48523 and identical
per-query reciprocal ranks. Clean hypotheses occupied
441 issued slots across 102 owners.
[Frozen slot-fill append record](../experiments/2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md)

Failure locus: none. This catalogue panel had no new truth from the
clean source. It measures whether the hypotheses disturb
issued truth ranks. W1 C3 is needed to measure gain where
the clean source adds truth keys.

### 2026-11-28: W1 C3 result for the frozen hypothesis slots

The 739-owner archival W1 C3 replay issued 20 new truth
keys. Proposal gain was +.01144 MRR@25, and the ranks of
shared keys contributed −.00946. The paired total was
+.00198 [−.00587,+.01013], below the release gate.
[Frozen slot-fill append record](../experiments/2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md)

Failure locus: implementation. The frozen relative
placement scorer reordered stock hypotheses after the
slate expanded. Proposal reach rose, and the rankings
of existing answers fell often enough to erase most
of the gain.
