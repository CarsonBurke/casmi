---
date: 2026-11-12
line: legacy
arm: november-7-iteration-2-fixed-ranker-diagnostics-and-serving
status: legacy
result: fixed control-ranker on expanded C3 pool: frozen increment full -.0021 [-.0134,+.0084] (no resolved gain from pool alone), restored route-free +.0118 [+.0034,+.0207]; fresh M0 restored full matched +.0153 [+.0079,+.0237]; serving exports replay exact
topics: generation, decision-layer-2q, kaggle-serving
parent: Weight-first checkpoint reading, 2026-11-07
moved_from: ABLATIONS.md line 8697 at b2b89c7b
---
### November 7, Iteration 2: fixed-ranker diagnostics and serving parity qualified

**Four MAIN fixed-control-ranker reports are complete.** Each report freezes the literal
already-fitted matched control fold theta and control-only training statistics before scoring
the expanded pool/context. All four pass exact original control OOF RR replay and unchanged
non-C3 raw rows/features/RR. This removes the *additional* pool refit, not historical control
fitting, new-only producer drift, readout-context changes or known-C3 policy selection.
`frozen_increment` is frozen expanded pool minus its control; `refit_minus_frozen` is the
already-completed refitted treatment minus that frozen expanded-pool score. Headline/LB
points add to the previously reported matched increment; their CIs must not be added.

| MAIN policy/protocol | frozen increment headline | frozen increment LB | refit-minus-frozen headline | refit-minus-frozen LB | helper s |
|---|---:|---:|---:|---:|---:|
| no readout/full | -0.002112 [-0.013352, +0.008427] | -0.001029 [-0.006503, +0.004104] | +0.014325 [+0.005382, +0.023997] | +0.005371 [+0.000198, +0.010583] | 15.905508 |
| no readout/route-free | +0.005563 [-0.001531, +0.012962] | +0.002710 [-0.000746, +0.006313] | -0.006279 [-0.014015, +0.000304] | -0.009553 [-0.019622, -0.000876] | 15.070497 |
| restored/full | +0.002810 [-0.009383, +0.014600] | +0.001369 [-0.004570, +0.007111] | +0.012598 [+0.002380, +0.023580] | +0.004740 [-0.001824, +0.011148] | 17.426906 |
| restored/route-free | +0.011775 [+0.003426, +0.020706] | +0.005735 [+0.001669, +0.010085] | +0.001221 [-0.002706, +0.005168] | -0.000480 [-0.005208, +0.004264] | 16.877941 |

Source is `data/tmp/refactor_20261106/chimera_stage2/frozen_control/{frozen_full,
frozen_route_free,frozen_readout_full,frozen_readout_route_free}.json`, each retaining all
six cell CIs, original-reference comparisons, cohorts, exact control/statistics bindings and
per-query/new-truth outputs. Timers cover this helper, not original fits or NN scoring.

Full fixed-ranker headline/LB intervals span zero under both readout policies; the full
refit-minus-frozen headline intervals are positive. This changes the interpretation of the
full refitted gain: the admitted pool under the literal control ranker is not itself a resolved
positive effect. Restored route-free has positive frozen headline/LB intervals, while its
additional-refit intervals span zero. These are measured recipe/context contrasts, not an
isolated causal decomposition of generator chemistry, scorer error or transferable refitting.
No general rule that refitting helps or harms follows from these four cases.

**Fresh policy reports completed; direct policy comparison still queued.** Jobs 18431/18433
finished M0+M1 restored treatments: original-reference full headline +.013085 [.006933,.019862],
LB+.006294 [.000985,.011863]; route-free headline+.007127 [-.001580,.015903],
LB+.002514 [-.003125,.007959]. Actual fit/readout wrapper times are 444.282569/381.183947 s.
All four source-aware fresh readout/report jobs 18476–18479 have now succeeded. The table uses
treatment minus its matched control, not M0+M1 minus M0:

| fresh policy/readout | protocol | matched headline | matched LB |
|---|---|---:|---:|
| m0_299/no_readout | full | +0.011706 [+0.005733, +0.017852] | +0.004094 [+0.000289, +0.007794] |
| m0_299/no_readout | route_free | -0.000151 [-0.010109, +0.009761] | -0.005928 [-0.017014, +0.003259] |
| m0_299/restored | full | +0.015334 [+0.007913, +0.023720] | +0.006069 [+0.000597, +0.011861] |
| m0_299/restored | route_free | +0.012784 [+0.003808, +0.022614] | +0.005226 [-0.001010, +0.011599] |
| m01_299/no_readout | full | +0.012033 [+0.006655, +0.017605] | +0.004250 [+0.000201, +0.008396] |
| m01_299/no_readout | route_free | -0.001903 [-0.012424, +0.008335] | -0.006676 [-0.017767, +0.002771] |
| m01_299/restored | full | +0.012568 [+0.006421, +0.019308] | +0.005965 [+0.000519, +0.011643] |
| m01_299/restored | route_free | +0.006765 [-0.001877, +0.015566] | +0.002021 [-0.003566, +0.007445] |

Evidence: `data/tmp/refactor_20261107/chimera_one_site/evaluation/{m0_299,m01_299}/
{no_readout,restored}/stage2{_readout}_report.json` (the no-readout file is `stage2_report.json`).
Each report includes all six cells and frozen-reference/control/treatment comparisons, and
binds physical evidence to the actual fresh source/representatives. Current inverse parity is
marked unavailable rather than established; forward f9 failures and the explicit mixed-
producer waiver remain. Extra reach (M0 62/156 versus M0+M1 66/156), different representatives
and budget displacement do not guarantee ranking gains. Direct paired M0+M1-minus-M0 reports
18480/18481 remain queued at this read-only snapshot; do not interpret differences between
these separately reported CIs as a paired policy test. Known-C3-only and historical selection
limitations still apply.

**Serving CUDA qualification and exact baseline exports passed.** Bound evidence:
`data/tmp/poe_release_20261107/integration_status.json`, plus qualification/export submission
journals and the full/route-free artifact directories. Status now records:

| job/result | test/internal s | lease s | measured check |
|---|---:|---:|---|
| 18458 streamed readout CUDA | 13.42 | 15.893 | 1 GPU test; BF16 per-head max abs 5.149841e-6; mean-ensemble max abs 6.198883e-6 |
| 18459 graph/local peak CUDA | 36.70 | 40.494 | 2 GPU tests; both architectures qualified |
| 18460 full baseline export | — | 16.791 | exact all-five-fold as-is/cleared scores and OOF RR |
| 18461 route-free baseline export | — | 14.543 | exact all-five-fold as-is/cleared scores and OOF RR |

Both exports cover 1,371,319 rows/2,749 queries. These exact replay-gated baseline exports do
not prove the near-tolerance GPU head computations are bitwise equal or automatically select
a new research recipe. Concrete staging with bound upstream models, label-free end-to-end
candidate admission and full-chain/serving-ensemble accuracy remain pending. Status explicitly
records no Kaggle upload or submission.

**Both raw-feature caches complete; objective quality remains unmeasured.** Molecule cache
18404 now has `sigreg_probe_v2/mol_features.json` complete: 475 batches, 1,889,571 by 256 raw
projection inputs, internal extraction 122.019532 s, SHA256
4e4b09868a3efd93583516cc930c22811d9d22ad510a8091667937223d222c6c. Lease wall was 128.693 s.
For cost scope, admission 18383 wall 11.395 s, CUDA 18401 wall 66.293 s versus test 62.06 s, and
spectrum 18403 wall 38.394 s versus internal 33.888278 s. These setup/qualification costs are
charged separately from any future head adaptation. WS9 budget 18482 and loss-mass audit 18483
are queued; no four-condition effectiveness result, mismatch win-rate correction or semantic
capacity recovery is claimed.

**V4 packing failed a concrete index contract, not a demonstrated OOM.** Job 18463 failed
exit 1 after committing 164/3,438 logical batches. The stack reaches v4_data.grid_distribution:
`np.add.at(weights, np.searchsorted(bins,target_cells), target_mass)`, then index 1944 exceeds
array size 1944. The endpoint/zero-measure Gaussian support case is being corrected in a new
version with pure-math fixtures; no frozen old failure is erased. Durable evidence:
`data/tmp/forward_v4_20261107_gaussian_v2_parallel/{packing_audit,parallel_packing_sessions}.json`
and attempt 14722 stderr. Worker-session wall 47.818828 s differs from lease 52.94 s. Cgroup peak
reached its 28 GiB limit, but the observed exception is IndexError; that peak alone does not
establish an OOM. Per-worker summed RSS is not physical aggregate RAM. The static bound did
not validate this bin-index mapping or establish runtime memory/step cost. Qualification 6A 18475
was held before any attempt pending the versioned repair. No trained-objective negative result
or GPU quality run follows from this failed packing attempt.

**Sequencing retained.** The requested joint follow-up from the weight-reading documents
begins only after Kaggle submission. This entry records that ordering; no such follow-up
analysis/work has begun and no submission is claimed here.


