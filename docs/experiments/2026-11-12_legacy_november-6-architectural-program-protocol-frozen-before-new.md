---
date: 2026-11-12
line: legacy
arm: november-6-architectural-program-protocol-frozen-before-new
status: legacy
result: frozen protocol with interim reads: gate_add_route_free +.0048 [.0006,.0090] headline, gate_add_full +.0026 [-.0014,.0067]; chimera same-anchor K20 reach 55/137 (.4015) at <=299; best standalone gf_ll_80 .4316
topics: decision-layer-2q, generation, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7020 at b2b89c7b
---
### November 6: architectural program — protocol frozen before new PoE fits

Status: running. Code: `casmi.studies.{gate_profile,csls,stage1_audit,set_forward,analog_forward,chimera_reach}`;
paired reader/arm recipes: `refactor_eval`, `refactor_program`. Outputs: `data/tmp/refactor_20261106/`.
Existing working-tree edits and historical baselines are preserved. No new training or seed sweep.

All Stage-2 contrasts use the frozen 1,371,319 A3 rows, 2,749 query order, five original folds,
smooth .03, expected-tie RR@25 and the original 78/22 annotation-clearing mixture. Each arm is run
with the full features and separately with `--drop generated guided edit_kind guided_kind seed_ n_routes`.
Compare saved OOF RR directly to `poe_v2_oof_0.03.npy` / `abl_gen_oof_0.03.npy`, respectively,
using `poe.readout(..., nboot=2000)`. Report headline, LB mix (.20/.61/.19), and cell-level paired
90% intervals. These describe query sampling conditional on the fixed models, shortlist and fitted
dependencies; they do not account for repeated arm selection or the historical guided-pool dependency.

Pre-fit contrasts: gate profile add/swap (keeping fwd_readout); prescribed CSLS and a scale-consistent
CSLS diagnostic (inv_mean is temperature-scaled, cosine hubs are not); v3_set swap, swap also removing
fwd_readout, ensemble, and ensemble plus gate profile; continuous analog add; all-feature interaction.
Every extra must have exactly the shortlist key set, unique keys, noncolliding numeric columns, and
zero null/nonfinite values. Whole-query neutralization handles unsupported gate/forward rows so
candidate-level featurization failures cannot become missingness signals. Preserve support counts.

Predictions before fits: the multi-gate profile may expose gate disagreement but could be redundant
with the existing readout; v3_set's selected A3-lost panel is insufficient to predict a full-shortlist win;
CSLS may remove training-proximity tilt but can also remove useful spectral evidence; analog transfer
should reduce ties only where analog fragments provide structural discrimination. None is presumed
to improve the fused system. Correlation .75 does not attribute 25% of variance causally to the gate.
Chimera's <=2 MCS operations do not guarantee reach by terminal single-bond substitutions.

Promotion rule for this exploratory program: a candidate must have positive headline and LB-mix
point deltas under both protocols, with route-free LB-mix lower 90% bound above zero; otherwise
remain unpromoted. Select a synthesis only after these comparisons; all-feature interaction is
reported independently of selection. Chimera continues to scoring only at >=5% absent pub/C3 reach
with fewer than 300 new candidates/query. No full-chain or leaderboard adoption follows automatically.

Environment corrections: installed mlq lacks `--gpus`/`--cpus`; use its supported max-parallel-runs
(1 for exclusive GPU, at most 2 for memory-heavy CPU), bounded thread env, and memory caps where
needed. Canonical query/spectrum paths are `data/splits/queries.parquet` and
`data/corpus/spectra_store`; current forward CLI accepts `--queries`/`--spectra`. Current PoE has
unconstrained spline coordinates, no `Design.unpack`, `load_shortlist` or `queries` helpers; preserve
the historical implementation rather than changing the model being used as the control.

Pre-fit amendment: the gate cache misses 654 decoys scattered across 442 queries; all 2,212 shortlisted
truth rows have densities. Whole-query zeroing would suppress 220,902 rows, including 325 truth-present
queries. Before completing any PoE fit, switch the authoritative export to centering each supported
feature within its query and filling unsupported rows with zero. Preserve the raw and strict whole-query
exports. Add a separate `gate_free` arm without either residual or fwd_readout: `gate_swap` alone retains
fwd_ll algebraically via gf_ll_25 plus its residual. One strict-export fit was canceled before completion.
User amendment: every remaining run is capped at 15 minutes, shorter for export/tests; any necessary
scoring partitions must retain exact full-query coverage and report aggregate runtime separately.

Initial executions: full Stage-1 control `18171` completed the unchanged 600-round/five-fold recipe
on 37,748,464 base-pool pairs in 643.8 s (fit 492.2 s, OOF scoring 135.7 s). The first invocation
`18167` rejected an obsolete `log_pc_sids` drop before fitting; corrected CLI removes that flag.
Full v3_set scorer `18142` hit the 900 s limit without a saved score table; no quality result.
Recovery partitions complete queries into eight disjoint score jobs, each capped at 15 minutes,
then validates the union before diagnostics/PoE. The failed 15 minutes remain additional cost.
Analog first attempt `18170` failed before Python because the queue omitted the systemd user bus
environment; corrected `18178` explicitly supplies the verified user bus and completed in 90.045 s.
It exports every shortlist row with zero nulls; analog-covered truth/rival LL ties are 30.75%
(2,159 groups), improved over P9's reported 76% but above the <15% target. Candidate one-cut
verification cannot transfer ring fragments requiring two cuts. Standalone covered RR@25 .18849;
fusion results remain pending. These are complete runs, not reduced training or shortlist assays.
Analog end-to-end queue wall time is 91.354 s; 90.045 s is the module's generation/diagnostic timer.
P9's top-50/non-isomeric selection differs from this full-shortlist population, so the two tie rates
are not a paired effect estimate. Invalid representations comprise 632 unparsable decoys and no
truth rows, zero-filled as nonapplicable; this removes null-based leakage but not every potential
candidate-support pattern. The same caveat applies to the gate's 654 unsupported decoys.

Standalone gate scores (authoritative centered/neutral-imputed export; unweighted expected-tie
RR@25 conditional on truth present, singleton groups included). All includes e180, whose headline
weight is zero; cell counts are np/C1 40, pub/C2 770, pub/C3 429, np/C3 95; all 2,212.

| score | all | np/C1 | pub/C2 | pub/C3 | np/C3 |
|---|---:|---:|---:|---:|---:|
| fwd_ll | .3983 | .2558 | .2812 | .3206 | .1911 |
| gf_ll_02 | .3818 | .2784 | .2814 | .3117 | .1597 |
| gf_ll_08 | .3980 | .2852 | .2887 | .3164 | .1722 |
| gf_ll_25 | .4098 | .2875 | .2937 | .3266 | .1880 |
| gf_ll_50 | .4189 | .2959 | .2984 | .3354 | .1964 |
| gf_ll_80 | .4316 | .3139 | .3059 | .3466 | .2221 |
| gf_exp_25 | .1064 | .0585 | .0885 | .0855 | .0539 |
| gf_ll_hiw | .3211 | .2269 | .2204 | .2448 | .2294 |
| fwd_gate_resid | .0255 | .0049 | .0286 | .0257 | .0071 |

CSLS `18145`: 1,248,025 unique SMILES embedded in compiled BF16, 16,384 fixed training spectra,
6,759 query spectra; 117.45 s module / 124.64 s queue wall. Exact key coverage and finite evidence.
Inverse scale is 56.5876, so the literal cosine offset is much smaller than its CSLS-equivalent
scaled-logit offset. Standalone expected-tie RR@25 (same 2,212 present-truth queries); novel means
maxsim_train <.6, C2/C3 in np/pub (260 queries). Spearman is the mean within-query correlation
against candidate training proximity on the frozen 372-query memo rival cohort, not all candidates.

| score | all RR | novel RR | mean Spearman |
|---|---:|---:|---:|
| inv_mean | .24463 | .12768 | .19738 |
| literal all-mean CSLS | .24426 | .12772 | .19739 |
| literal top32 CSLS | .24388 | .12842 | .19661 |
| scale-consistent all-mean | .23835 | .13405 | .19036 |
| scale-consistent top32 | .22399 | .13590 | .12886 |

The stronger correction reduces this measured tilt and improves this novel subset while hurting
the overall standalone population. It does not isolate memorization causally; fusion decides the arm.
Per-cell standalone values and provenance: `data/tmp/refactor_20261106/csls_report.json`.

Analog paired diagnostic `18220` (0.500 s): choose the truth and highest-A3-score same-formula
negative before joining either score table; retain 1,911 pairs where both old scores exist on both
members. P9 ts_top/ts_mean ties 76.77%/64.10%, pair-win .54867/.56332; new LL ties 26.74%,
pair-win .58163. With abs(margin)<=1e-8, new ties are 26.95%, so rounding does not explain most
of the reduction. These are same-pair effects; no full-shortlist P9 RR can be recovered from top-50
scores. New shift_diff is LL minus a query constant (range of their difference <=3.55e-15 on valid
rows), so their relative transforms are redundant; zero-filled invalid rows are an exception.
No promotion from these standalone/pair diagnostics.

First complete PoE comparison: `gate_add_route_free` (`18148`) completed all five converged fits
in 782.5 s including validation/readout. Against the frozen `abl_gen` OOF, headline .558370 vs
.553608: +.004761 [.000599, .009045]; LB mix .653823 vs .647796: +.006026 [.001223, .011240].
Paired 2,000-draw 90% intervals, unadjusted for program-level selection. Cell deltas: np/C1
+.006321 [.000131, .014624], pub/C2 +.009238 [.001702, .017933], pub/C3 +.006609
[.001369, .012425], np/C3 -.007921 [-.019097, .000872]. Full protocol and replacement arms
remain pending, so this does not yet pass the predeclared promotion rule. All fold gradients
converged below 1e-7; exact command, input hashes and complete cells are in
`data/tmp/refactor_20261106/gate_add_route_free_paired.json`.

Matched full protocol `gate_add_full` (`18218`) completed in 668.7 s: headline .597257 vs
.594619, +.002638 [-.001372, .006716]; LB mix .671111 vs .668738, +.002373
[-.002586, .007287]. Full-protocol cell deltas: np/C1 +.027757 [.004396, .056313],
pub/C2 +.001113 [-.005201, .007344], pub/C3 +.008171 [.002919, .013596],
np/C3 -.005001 [-.012204, .001144]. This qualifies the gate-profile family for the predeclared
combined test (positive point deltas under both protocols; route-free LB lower bound >0).
The full-protocol increment remains unresolved; this is not a full-chain adoption decision.

After both complete gate arms, cache the fixed-u scores inside PoE's Krylov HVP calls. All score,
gradient, HVP and optimizer arithmetic is unchanged; complete five-fold synthetic fits reproduce
coordinates, fit information and OOF RR exactly. The fixture's score calls fall 2,350 to 1,354;
no full-workload speedup is claimed. Optional atomic `--resume` checkpoints preserve completed
fold coordinates under 15-minute job limits; bindings reject changed inputs or sources.

Stage-1 no-XE audit (`18173`, 26.56 s): matched current-code 600-round/five-fold rankers on the
same unguided `data/eval_v2/pool.parquet`, hard negatives by joint_mean versus inv_mean. Control
and no-XE walls 643.82 / 571.04 s. Recall@500 is 2010/2749 (.731175) versus 1999/2749
(.727174): 11 losses, no rescues. Loss cells: pub/C3 8, np/C3 1, e180/C2 2; np/pub C1/C2
unchanged. This base pool has no reached e180/C3 truths, unlike A3's guided shortlist; it is not
an A3 full-chain no-XE experiment. Top-five reference overlap .648672; .648725 on 2,746 queries
without a fifth-place boundary tie. Final guided edit-seed/product support was not rerun.
Production ordinal ties are retained at the 500 cutoff; guided-reference ties are reported separately.

| cheap formula budget | A3-present truth formulas retained (n=2212) | full-pool candidate rows retained |
|---|---:|---:|
| top 1 | .86528 | .54847 |
| top 2 | .93580 | .66630 |
| top 3 | .96293 | .73986 |

This formula gate uses only equal-weight inv_mean/ana_max/lib_sim_max within-query percentiles,
then the best candidate per formula; it is a fixed heuristic, not a fitted optimum. Formula accuracy
after the existing shortlist does not establish cheap full-pool formula accuracy. Pub/C2/C3 top-one
retention is only .8351/.8322; aggressive early formula filtering has material observed support cost.

Exact logical compute counts: 37,748,464 candidate-query rows, 28,444,161 unique SMILES,
93,375,128 spectrum-candidate pairs; shortlist 1,371,319 rows, 1,248,025 unique SMILES,
3,374,453 spectrum-pairs. Shortlist-only CrossHead removes 27.671x logical pair work, not 27.671x
end-to-end time. Current global cache-order dedup bounds full-pool valid graph encodes at
28,444,161–28,446,464; an ideal additional within-call cache saves at most .0081%. A retained
512-d global vector cannot supply CrossHead token/KV states, so a separate late cross pass must
re-encode shortlist graphs unless those much larger states were retained. Exact T4 seconds saved
are unmeasured: the old 71.5-minute aggregate lacks component, padding and matched-population timing.
Full cell tables, formula costs and source-dependent W1 bounds: `stage1_report.json` in the run directory.

Chimera reach completed: all 648 scoped tasks (137 v12 absent pub/C3, 511 A3 absent C3), no metric-key
failures. Generation uses source query_mass (including the frozen simulated ppm errors), not the
theoretical truth mass in splits/queries. Truth enters only reach labeling. Exact formula+ElementGraph
prefiltering avoids canonicalizing proven nonmatches; all admitted rows and potential truth matches
still receive real keys. Reused 88 completed all-key tasks; 926,566 keys computed, 5,557,841 off-budget
nonmatching keys safely left uncomputed. Summed per-query worker elapsed times 12,480.95 s, not
CPU-clock or end-to-end wall time; failed/canceled attempts are additional costs. Every run stayed
within the 15-minute cap. Full protocol, bindings, counts and sensitivities: `chimera/report.json`
and `chimera/reach.csv` in the run directory.

Primary v12 reach, each mechanism admitted independently with at most 299 candidates, ordered by
minimum source seed rank then ik14. Numerators are metric-key hits out of 137; all selection is
truth-blind. Same-anchor standard-IK hits at K20 are 54, metric hits 55.

| mechanism | K5 hits / mean candidates | K10 hits / mean candidates | K20 hits / mean candidates |
|---|---:|---:|---:|
| 1-site same-anchor | 52 / 22.61 | 54 / 41.04 | 55 / 69.13 |
| 1-site adjacent ring-walk | 21 / 9.53 | 22 / 16.63 | 23 / 29.21 |
| 2-site anchor-locked | 30 / 246.07 | 33 / 265.66 | 33 / 277.18 |
| any mechanism | 35 / 247.31 | 37 / 267.23 | 37 / 278.00 |

The frozen primary gate (K20, any, budget299) passes: 37/137 =27.01% metric reach, median/max299.
Same-anchor alone is better at this budget: 55/137 =40.15%, median56/max299. Its unbounded mean
70.77/max446 reaches the same55 truths; unbounded any reaches72/137 but needs mean8,647/median3,614
products (max80,544). Mass/formula filtering does not remove constitutional-isomer combinatorics.
On A3 absent pub/C3 (156), same-anchor reaches62/156 =39.74% at mean114.43/median91.5/max299;
any299 reaches30/156 =19.23% at mean288.76. Unbounded any reaches78/156 at mean16,172.9 and
max210,842. Two-site products crowd useful candidates out under the tested admission order.

Decision before neural scoring: carry top20 same-anchor299 into the follow-on, retain broader
mechanisms as reach controls. Generate for ALL 1,146 C3 queries (585pub,97np,464e180), including
present truths, to measure displacement. Fresh compact single-site generation avoids the quadratic
pair table and two-site assembly. Reuse only uncollapsed old records with verified inputs; collapsed
cross-mechanism records can select a different tautomer representation and are not reused for neural
inputs. Canonicalize exported rows uniformly; cached key availability is never a model feature.
The next ranker assay uses matched controls/treatments dropping fwd_readout uniformly, both route
protocols, and also reports against the mandatory original references. This remains a conditional
C3-policy diagnostic with the historical pool/ranker nesting limitation, not a deployment-class policy.

