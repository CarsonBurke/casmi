# A prospective test of V34 on fresh Direct predictions

**The training split is materialized. A clean Direct refit and blind predictions are still required.** The [feasibility lock](../experiments/2026-12-11_board_panel-feasibility.md) verified **zero of 55,945 families** clear of all measured training admissions. Every eligible scan appears in FoldA, Writer V5 and the v13 wpack2 covering pool. Admission does not establish which examples received gradients. A new final layer on these checkpoints cannot resolve the exposure.

[37611](../experiments/2026-12-11_board_panel-allowlist.md) bound 530,024 physical training rows and 88,940 owners. [The source check](../experiments/2026-12-11_board_panel-spectra.md) matched 87,000,214 peaks across both stores. [Family isolation](../experiments/2026-12-11_board_panel-inner.md) checks the inner split separately. The [training wrapper](../experiments/2026-12-11_board_panel-training.md), [ancestor checks](../experiments/2026-12-11_board_panel-ancestry.md), [issuer](../experiments/2026-12-11_board_panel-issue.md), [grader](../experiments/2026-12-11_board_panel-grade.md), [single-use ledger](../experiments/2026-12-11_board_panel-once.md) and [opportunity interval](../experiments/2026-12-11_board_panel-opportunity.md) have synthetic tests. No real training-excluded comparison has been graded. Preserve independent custody and the separate 992-owner reserve. The steps below describe what must hold across the entire chain.

## 1. Materialize the exact primary split

Keep [panel_feasibility.py](../../scripts/discovery/panel_feasibility.py) unchanged. Reproduce its `--check` digest from the [locked command](../experiments/2026-12-11_board_panel-feasibility.md#2026-12-11--locked-manifest). A separate private exporter should follow `report → allocate` on the scan-sorted frame. Use [Slots.collect](../../scripts/discovery/panel_capacity.py) with `scopes(frame)["np_like"]`, `minimum(.03, "fresh", True)`, natural selection, `split` and `partition`. A representative selects an owner. Export **every** eligible acquisition for that owner.

| Role | Owners | Scans | Digest prefix |
|---|---:|---:|---|
| Hold one owner per family, 2,338 members and 262 natural absences | 2,600 | 36,094 | `86eae04b91e047c8` |
| Exclude the other relatives | 8,408 | 54,714 | `cf4831e336d9e743` |
| Allow training | 88,940 | 530,024 | `ec6abe84f583a3ff` |

Verify all three **full** role hashes and the separate stratum hash against `refit_only[PRIMARY]`. They bind identities, family and recording components. Additionally sign the actual peak arrays, precursor metadata, parser and ordered grouping. Give the scorer opaque bags in a label-independent order. Keep the mapping, strata, historical support, targets and family IDs private to the judge.

## 2. Rebuild the ancestors from the positive allowlist

Held owners have another 4,262 FoldA, 339 V5 and 358 wpack2 recordings outside this projection. Removing 36,094 rows alone leaks. Extend [split checks](../validation.md#holdouts) to every training, initialization, selection, teacher, synthetic donor, calibration and reference input. Verify actual consumed keys, aliases, scans, copy components and families against [role projections](../../scripts/discovery/panel_feasibility_ancestry.py). Rebuild [Writer V5](../experiments/2026-11-28_writer-analog_writer-v5-v4.md) including its simulator. Keep the frozen structural catalogue for natural membership.

Within fit, generate family-disjoint out-of-fold proposals and measurements for training Direct and the physical response. Fit each producer without its receiving families, including selection and reference lookups. Refit the frozen recipes on the allowed training population for blind issue. The old response cohort shares no exact owner or scan, yet 11,161 families have chemistry links and six historical copy roles remain unresolved. Its 27,292 fit and 6,408 validation owners lie outside this allowlist.

## 3. Issue a common slate before V34

* **Direct.** [Shortlist, InverseProjection and DirectIssuer](../../scripts/discovery/direct_issue.py) accept fresh inputs. Rebuild [primary v32 scores](../experiments/2026-12-11_discovery_direct-issue.md) excluding alternate hypotheses, winning drawings, ppm, isotope and `log_L_E`, calibrated Spec2FP-v4 projections and ordered native V5 offers. Rank all primary keys before retaining 25 search-exclusive keys plus cutoff ties and up to 16 writer keys. Bind drawings, formulas, origin, key order and empty bags. [choice_inputs](../../scripts/discovery/choice_inputs.py) hardcodes 845 owners. Adapt [crossfit](../../scripts/discovery/choice_model.py) to fresh menus. V33 scores change the comparator.
* **V34.** [physical_correction_fit](../../scripts/v33/physical_correction_fit.py) pins the old EMA and 13,646 fit pairs. Reuse extraction and [training math](../../scripts/v33/physical_correction.py) on new paired predictions. Restage [RawReader.pack and score_packed](../../scripts/v34/raw_reader.py) with new weights and measured domains. These functions require a supplied roster. Retain every parser-accepted scan.
* **Freeze one treatment before issue.** A concrete option is [Partition.allocate](../../scripts/v34/slate_response.py) on supported owner–formula groups, averaging Direct and conditional logits and restoring Direct group mass. Singletons retain Direct. This avoids the full menu's extra library control. For matched cleared Direct, [recompute rank and gap](../../scripts/v34/slate_prior_inputs.py) from `ll_E + c1_term` across all primary keys with proposals fixed. This stresses ranking priors only. Use [Slots.apply](../../scripts/v34/slate_judge.py) to preserve unsupported positions and incumbent ties. Sign both controls and treatments before targets are joined.

Before any held labels are available, test that changing a rival drawing, omitting an empty owner or substituting a checkpoint invalidates the receipt. A useful label-free check is the largest possible RR gain per owner over every candidate key or a miss. For each key subtract its Direct expected RR from its issued expected RR and take the maximum including zero. An unchanged order with identical ties contributes exactly zero. The judge can report this ceiling alongside realized gains.

## 4. Grade once

An independent judge should reconstruct all 2,600 owners, validate the frozen producer and exact menu, and use [grouped_rr(keys=…)](../../src/casmi/metric.py) with expected ties at 25. Assign zero to absent answers and empty slates. Share 8,192 paired within-stratum family resamples across full and cleared priors at .15 and .39 absence weights. Require all four two-sided 95% lower endpoints above zero. Publish losses and fallback counts. Historical support covered only 43 of 262 absences. The broader 2,374-family design remains sensitivity only. The modeled .8803 joint power at +.030 gives no [.01 leaderboard guarantee](../validation.md#interpreting-the-offline-signal).

## V35 belongs in a separate declaration

The [nested reader](../experiments/2026-12-11_v35_nested.md) learned synthetic withholding. The [retrieved study](../experiments/2026-12-11_v35_retrieved-fit.md) retained 3,997 of 152,076 generated rivals. Neither supplies eligible complete lists. Rebuild on actual cross-fitted rivals and misses. Branch at `score_unique` before aggregation, [restore scan-major ion slices](current-replay-2026-12-11.md#from-a-supplied-roster-to-a-deployable-ranker), and preserve global-only scans. Direct cutoff ties can exceed [42 candidates](../../scripts/v35/choice_plan.py). Extend the planner without splitting rivals, then verify [weak orders](../experiments/2026-12-11_v35_lineage.md) including physical ties and rank 25/26.
