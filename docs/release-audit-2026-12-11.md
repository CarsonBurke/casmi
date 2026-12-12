# Release evidence, 2026-12-11

**Submission 59734098 is an isolated change to public v13.** [Private version 1](https://www.kaggle.com/code/marvintmb/casmi-v13-dual-forward/versions/1) removed Forward v5, kept v6b and v4.5, and refitted the within-formula weights. The [submission record](experiments/2026-12-11_kaggle_v13-no-fwd5.md) documents the GPU check, measured replay, forecasts and unresolved catalogue pin. [Model guide](reports/solution-2026-12-11.html) · [Ranker analysis](reports/rank-bottleneck-2026-12-11.md).

## Initial local audit

The local audit below preceded the requested submission and the new refit. The [recorded public scores](experiments/2026-12-11_board_transfer-table.md) put v13 at .529 (submission 59392985), v8 at .526, v15.9 at .495, v31 at .494/.488, v28 at .431 and v30 at .406. The [family-held replay](experiments/2026-12-11_board_blind-replay.md) measured .05286 RMSE across 22 releases. An absolute .01 forecast is unsupported. This audit used local archives and code only. It did not check live Kaggle status or consume a submission.

## V34 and V35 decision

The development models below remain unqualified for a Kaggle run. [The nine-policy comparison](experiments/2026-12-11_discovery_system-grade.md) gave .785704 against .787209 Direct, with zero wins. Direct itself has [no independent victory over v13](solution-loss-map-2026-12-11.md). The [V35 held routing result](experiments/2026-12-11_v35_nested-grade.md) reveals previously withheld candidates and cannot establish real generation. The [current runtime](experiments/2026-12-11_v35_live-bridge.md) consumes supplied candidates. Independently issuing the entire raw proposal process, proving agreement at the final key boundary and testing under the deployment resource envelope remain necessary. [The earlier numerical audit](experiments/2026-12-11_v35_lineage.md) also shows why small score tolerances alone cannot certify rank equality.

### Scope of the live replay

[37585](experiments/2026-12-11_v35_live-replay.md) reproduced seven controls on 845 supplied rosters and 34,615 positions. All weak orders and ordered top 25 matched from cached post-Forward evidence. The [bundle](experiments/2026-12-11_v35_live-bundle.md) reached CSV with synthetic inputs. Neither check covers independent raw search, proposal selection, the full trained reader and final ranks together. The [canonical combined contrast](experiments/2026-12-11_discovery_canonical-grade.md) added .00072 on 839 reused owners, simultaneous [−.00414,+.00558]. The [historical challenge](experiments/2026-12-11_board_forecast-challenge.md) rules out treating the development gain as a public gain of the same scale.

[37847 and 37856](experiments/2026-12-11_discovery_live-replay.md) found a missing retrieval shift before clipping in the live adapter. [The corrected constructor](../scripts/discovery/live/live_evidence.py) reproduced all 9,063 archived CPU evidence values. All 419,395 primary precursor and isotope rows across 845 owners matched. Of 16 replayed queries, 15 had usable cached Forward evidence throughout. At a fixed exported prior the correction changed one first choice, 39 of 375 top-25 memberships and all 15 ordered lists. The remaining query was refused because one candidate lacked usable Forward evidence. This comparison starts from existing unranked candidates with saved Forward outputs. Fresh retrieval, fresh Forward and independent prior weights still need one end-to-end test. The changes in membership have no known direction of accuracy.

## Trained checkpoint decision

The [trained v33 final EMA](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) finished all 3,350 updates and scored .6978 on 2,951 retained development owners. That population is distinct from the release comparison. The checkpoint failed hybrid numerical parity, both same-formula swap checks and the training-rival bias check. No qualifying best checkpoint exists. Both follow-on jobs were cancelled before start. The [stager](../scripts/kaggle/stage_v33_joint.py) checks recorded validation before installing the package. A failed checkpoint may be inspected under `--diagnostic-only`. That manifest cannot run the competition entry point. The 992 reserved questions were never graded.

[Staging verification](experiments/2026-12-11_v33_release-gates.md) rejected the actual 477,660,321-byte checkpoint at epoch 5, step 3350 before writing any files. Measured evidence and limit settings are checked independently. Synthetic regressions include a .623 swap statistic recorded as passing under a permissive .80 threshold. [Matched arithmetic](experiments/2026-12-11_v33_matched-k-grad-numerics.md) removed all observed forward discrepancies on two bags. The original checkpoint remains ineligible.

The [v13 training ledger](experiments/2026-12-11_discovery_historical-exposure.md) rules out an independent offline contrast against this fitted historical export. It has no bearing on the recorded .529 public result. Neither that replay nor the newer [odds forecast](experiments/2026-12-11_board_odds-transfer.md) establishes a small public improvement.

## What actually ran

Archived 30-query mean top-25 overlap, ten queries per group. Each version used its own serving and reference code. These numbers test reproducibility within that version.

| Local receipt | NP | Enveda-180 | Heavy public | Overall |
|---|---:|---:|---:|---:|
| [v30](../data/tmp/v30_set_attention_20261210/serve_eval_diff_30q_report.json) | .972 | .960 | .720 | .884 |
| [v31](../data/tmp/v31_factorised_stage_20261211/gate2/gate2_summary.json) | .936 | .880 | .800 | .872 |
| [v32](../data/tmp/v32_gate2_replay_20261211/gate2_summary.json) | .832 | .540 | .688 | .6867 |
| [v33 epoch zero](../data/tmp/v33_joint_stage_20261211/gate2_r4/gate2_summary.json) | .444 | .568 | .608 | .540 |

The [v33 package](../data/tmp/v33_joint_stage_20261211/dataset/v33_release_manifest.json) uses schema v1 and step zero. Even identical proposals gave .9853 overlap. [FP16 heavy stress](../data/tmp/v33_joint_stage_20261211/gate2_fp16/gate2_summary.json) produced valid output with zero fallbacks. The archived overall flag was false. The [current checker](../scripts/kaggle/run_v33_gate2_replay.py) applies its runtime limit to the ordinary sample and treats heavy stress separately. Neither test establishes trained parity.

## What could change the decision

* [v14 versus v13](experiments/2026-12-04_v14_specworld-clean-issuer.md) gained .00128 on W1 [−.00064,+.00333] and lost .00281 on H1 [−.00557,−.00080]. Restoring the full v13 comparator changed a +.14730 DB-only C3/NP improvement into −.00515. The v13 writer-removal replay in the transfer table scored .7667 versus .8048 with writes on the exact mix. It has no independent .529 result.
* The [v29 operational checks](../data/tmp/v29_bayesian_sdelta_20261210/serving_gate_manifest.json) passed, but its historical trigger required v28 ≥.515 (experiment record stored as Git blob `64870ea5412`).
* [Raw V5 proposals](experiments/2026-12-11_discovery_writer-complement.md) recovered 32 masked answers. [Direct ranking](experiments/2026-12-11_discovery_choice.md) reached .78721 on 845 owners, +.00670 [−.01544,+.02642] against v13’s raw-window approximation and −.01760 against the original. The [runner](../scripts/kaggle/run_v33_serve.py) accepts stored writer offers only on masked development inputs. New queries require live generation.
* For v33, bind a gate-passing EMA to a [restaged release](../scripts/kaggle/stage_v33_joint.py), using the manifest matching the scan and precursor policies. Verify the actual issued pipeline against the [comparison contract](validation.md#working-comparison-for-v33) with all misses. Require complete current and historical replay, including ≥.99 per group. The [kernel](../kaggle/v33_joint/casmi_v33_joint.py) verifies package integrity and training status. Separate development and replay receipts establish score and serving validity.
