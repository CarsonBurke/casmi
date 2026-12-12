# What Forward adds to v13

**Keep the deployed Forward path.** The five-model result is real on its original conditional task. In the [new v13 comparison](../experiments/2026-12-12_discovery_forward-incumbent.md), replacing one stock estimate with that ensemble changed zero correct firsts across three exposed archives. A nonlinear per-peak alternative gained one NP500 first and no W1 or H1 firsts. Neither justifies a live run on this evidence. No GPU, reserve or leaderboard use in this diagnostic.

## Follow the evidence through serving

1. The [legacy Stage 2 readout](../../src/casmi/forward/readout.py) retains each candidate's density at each measured peak, compares it to the best explanation and the fraction reaching the peak across the query, and combines these with peak descriptors. Each of five fold heads computes an intensity-weighted correction plus a learned multiple of the candidate log likelihood. Inference averages the outputs and centers by the query maximum. This ensemble shares one underlying physical model. [The ranker](../../src/casmi/rank.py) derives relative slate features, so changing the candidate list also changes the evidence. [41183](../experiments/2026-12-12_discovery_v13-scalar-audit.md) found ~+.036 historical RR when supplying the Forward readout to the scalar on shared offers. This signal is already inside v13's Stage 2 score.
2. The [authenticated .529 launcher](../experiments/2026-12-12_discovery_v13-portable.md) runs the legacy writer, source assignment and slot fill before the extra physics. [Its manifest](../../data/kaggle/casmi-v13-v8contract/casmi-v8-release.json) disables v4.0 and supplies v4.5 hybrid DAG, v5 and v6b. The [pinned Stage B](../../data/kaggle/casmi-v13-v8contract/scripts/v8_release/serve_v8_on_v7fix.py) uses full scans for Forward on the listed union of the first 64 by Stage 2 and by release. It runs v4.5 test-time augmentation plus v5 and v6b bilateral latent collision energy. These are extra views and different chemistries already.
3. [The deployed decision module](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py) combines the available effective scores with weights .35/.325/.325 normalized over finite inputs. This happens **before** standardizing the family within a formula or query. [The bundle](../../data/kaggle/casmi-v13-v8contract/model_bundle.json) gives Forward .40, the two E2E models .22/.18 and TreeCross .12/.08. Coverage alignment can depend on other queries in the batch. Arm1 uses physics relative to the earlier evidence. Listed members compete within formula, and the listed hypothesis correction is small. Written rows lack direct coverage. [Arm2](../experiments/2026-12-11_discovery_v13-weights.md) then normalizes source orders and allocates probability between sources. A stronger raw likelihood can leave ranks unchanged at each step. [Removing v5](../experiments/2026-12-11_kaggle_v13-no-fwd5.md) already went .529→.526 on the board despite archive hopes.

## What was left to test

[30022](../experiments/2026-11-28_ideate-system_forward-checkpoint-ensemble.md) averaged log likelihoods over stock v4.0 and four overlapping 75% complements from 29999–30002. On 1,181 competitive same-formula W1 bags .45740→.48225, 85 first gains and 48 losses. [External transfer](../experiments/2026-11-28_ideate-system_forward-ensemble-transfer.md) gave H1 +.00073 and NP500 +.02854 on competitive K128. The [two-lane shelf](../experiments/2026-11-28_ideate-system_forward-ensemble-full-v2.md) gave −.00040 over matched native and −.00003 writer-aware vs v7-fix. The old 1,181 bags are truth-conditioned. Restricting a production change to their positions would leak support.

The checkpoint files remain under `runs/forward/v4-cascade-normuon` and `data/tmp/ranker_union_20261128/forward-v4/fit{0..3}`. The retained ensemble tapes have likelihoods and explained intensity. Reconstructing a joint per-ion posterior from those scalars is impossible. [30349/66](../experiments/2026-11-28_ideate-system_forward-ensemble-full-v2.md) took 156/149 seconds including packing on two K64 lanes. [The full historical native shelf](../experiments/2026-11-28_ideate-system_forward-ensemble-v81-contract.md) has 30.75M acquisition terms across five passes. An extra four checkpoints add ~118 MiB over stock, and v13 Stage B currently omits even stock v4.0.

[CasReadout](../experiments/2026-11-27_codex-fwd-cascade_casreadout-v1.md) retained v4.0 and v4.5 candidate × peak densities, noise and descriptors. Rich positive-only and log-weighted minor-peak heads passed their original permutation checks. The latter uses log1p(weight/.002), and paired well with E2E. Direct dual v4.0/v4.5 readouts failed those checks. The heads, signed scores and underlying exports remain in `data/tmp/casreadout_v1_20261127/`. [33822](../experiments/2026-12-06_isodiff_v3-fwd6v2-peakdiff.md) provides an additional rival-conditioned v6b-v2 peak delta with the historical fixed-roster control. These made two independent CPU tests possible.

## Archive interventions

[41612](../../scripts/discovery/forward_incumbent.py) reproduced the exact original order and all final scores within 1e−8. W1 used the full archived batch. H1/NP500 used repaired TreeCross and owner-local reference selection as in 41558. On overlap, match new mean and standard deviation to native Forward within each scoring group. Replace .35 of its raw score with the matched value, preserve finite coverage and singleton groups, and rerun both arms. The blend itself can change variance. Stock controls distinguish added model value from adding any extra v4 signal.

|Exposed panel|v13 RR@25|Stock K128|Rich peaks|Minor peaks|Matched stock for five|Fixed five|
|---|---:|---:|---:|---:|---:|---:|
|W1 845, 85/15|.780506|.780359|.780282|.780282|.780497|.780484|
|H1 154|.554422|.555735|.558271|.558271|.555735|.555516|
|NP500|.834846|.834960|.835262|.836017|.834960|.835010|

Minor minus v13 paired pointwise 95% family intervals were [−.00079,+.00008], [+.00008,+.01042] and [−.00054,+.00374]. H1's simultaneous interval across the nine contrasts was [−.00332,+.01102]. Minor and rich gave identical W1 and H1 RR. Five minus matched stock intervals were [−.000044,0], [−.00160,+.00083] and [−.00065,+.00091]. W1's five-arm support is only two lanes. No claim of complete coverage or statistical equivalence.

Only current qid and ik14 matches with finite native scores count here. Historical contexts differ, so these are feature-transfer experiments, not literal re-inference. On each owner with a covered truth and same-formula same-origin rival, take the highest v13 rival and highest scored truth representative. The near subset has absolute final margin at most log 3. The final column measures average change in that truth-minus-rival final margin on near pairs.

|Panel and arm|Matched offers / owners|Truth present / with rival|Pair wins v13 / native Forward / new|Near pairs|Mean near margin change|
|---|---:|---:|---:|---:|---:|
|W1 minor|46,602 / 812|614 / 586|511 / 414 / 410|83|+.00859|
|W1 five|12,068 / 236|196 / 187|163 / 137 / 135|28|−.00018|
|H1 minor|9,310 / 154|122 / 101|57 / 76 / 70|15|0|
|H1 five|9,310 / 154|122 / 101|57 / 76 / 67|15|0|
|NP500 minor|3,784 / 479|433 / 389|329 / 258 / 252|63|+.00510|
|NP500 five|3,784 / 479|433 / 389|329 / 258 / 264|63|−.02859|

On the paired comparisons, minor margins correlate .70/.59/.51 with native Forward. On W1 minor contradicts 132 correct v13 directions and wins 31 wrong ones. H1's native Forward appears to fix 24 and undo five, but knowing the truth to nominate it against the leading wrong rival gives the challenger an advantage. It need not rank the truth above the other rivals.

[41621](../../scripts/discovery/forward_incumbent_vote.py) tested whether one can nominate corrections without knowing the answer. Within the first 15 distinct v13 keys, challenge the leading listed candidate in each formula and origin with the largest positive surplus of minimum standardized advantage across v4.5/v5/v6b over the original final log gap. Keep all other score positions fixed. Require all three inputs for both candidates. Native Forward alone on that same support swapped 25/7/5 pairs, rescuing 1/0/0 firsts and spoiling 3/0/3. Three-way confirmation swapped 12/3/2 pairs, rescuing none and spoiling one W1 first. The .35 IsoDiff delta alone rescued one and spoiled two W1 firsts. Requiring its positive corroboration left zero swaps. H1's pair advantage yielded no RR gain. A zero-swap result says little about other cuts or full live coverage.

## A different test worth doing

The expensive unresolved question is whether **independent peak agreement helps before Stage 2 chooses the menu**. An informative test would keep a common set of real candidate geometries and scans, export per-checkpoint conditional ion density, noise, reach and missing predicted intensity, then compare three matched paths. Use stock, arithmetic likelihood averaging per ion, and a learned differential against the strongest competing explanation. Keep nuisance acquisition and collision-energy choices shared over a scan instead of allowing a different collision energy per peak. Train only on independently generated menus with family-held predictions. Include matched wrong-spectrum controls and independently measured isomer swaps to catch fragment-count bias. Recompute upstream slate features and reevaluate actual rescues against spoils on new offers. The current results do not warrant spending five full-shelf passes to integrate another late scalar.

[Primary receipt](../../data/tmp/discovery_forward_incumbent_20261212/grade.json) · [Challenge receipt](../../data/tmp/discovery_forward_incumbent_20261212/vote.json) · [Fixtures](../../scripts/discovery/forward_incumbent_test.py)
