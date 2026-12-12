---
date: 2026-12-11
line: discovery
arm: complement-allocation
status: completed
result: Held compact canonical 14→13 hits of 263, RR −.00290 [−.01263,.00550] for class normalization. Fixed baseline 20. Guard failed, no challenge replay.
topics: generation, writer, c3-absent-truth, eval-protocol, retrieval-recall
scratch: data/tmp/discovery_complement_allocation_20261211
---

## 2026-12-11 · Allocate a cleavage class once

[37448](2026-12-11_discovery_complement-learn.md) identified an allocation problem following learned decomposition scoring. Available hits in the top 25 classes remained 59 but the median number of distinct contributing classes fell from 15 to 8. [The earlier verifier](2026-11-22_omnirow_verifier-information.md) tested same-formula order. Records search did not locate this allocation contrast. [Idea](../ideas/compositional-complement.md).

### Before the compact-only test

Use the 263 reserved fit owners with a positive generated-linker decomposition from the preceding control, every owner retained even where no correct isomer exists. This is a competence study on suitable chemistry. No held challenge scans, official test inputs, external labels, protected confirmation or 992. Same 57 signed projected models and contributors. Remove all control owners and every contributor sharing any acquisition source with that control. Choose the projection retaining most training contributors, stable lexicographic tie. Fit model weights are frozen. Never provide an issuer with the control's formula, valid decomposition, grade labels, donor truth, source or owner IDs beyond the blind grouping field. One sealed listing before grading. Evaluate paid 25 lists using exact canonical answer keys, unsupported owners included as zero.

**Primary comparison.** Full model score relative to its own class-normalized counterpart. Treat the class's best energy as its log weight. Divide that weight over all isomer pairs by the product of their independent conditional softmax normalizers. Each normalizer sums exp(score − max) within its own mass and terminal group, computed once per group. Keep max over alternate derivations of the same graph. Apply the same experiment to the fixed baseline. Separately report a hard cap policy taking the best distinct product from each distinct class in order, skipping a class if its best product duplicates an earlier winner. The hard cap is diagnostic only. No fitting or threshold search.

**Predicted decision.** Expect at least two extra top-25 hits and positive canonical RR change from normalizing the full policy. Strong guard before considering any large deployment is at least five added net hits, ≥.005 canonical RR gain, paired 95% lower bound above zero grouping by exact answer formula, and at least fixed-score performance in hits and RR. Report 4,096 owner bootstrap and exact-formula-clustered draws. Neither accounts for every chemical series effect. The control is part of development. No promotion from the secondary policies. New deployment would require a separate record and a lead decision.

Cost expected 63–125 CPU-s for paired-order issuance once on the whole control. Analytic minimum ~42 CPU-s from 37430 and reusing all score components. 1.15 GiB anonymous, 1.5 GiB peak RSS. 3G two CPUs, up to 177s. Aggregate grading estimated 4–23 CPU-s, ~.6 GiB anonymous, .9 GiB RSS, floor ~2 s for cached keys and structure lookups. Synthetic checks ~5 CPU-s. No GPU.

### 2026-12-11 · Locked compact decisions

37470 checked probability conservation on a complete Cartesian product and correct behavior of the one-per-class policy with duplicate products. 37484 locked 13bfa09a2699714a248c47e0d8eba70074b6cfa706889499f37c33dd7b479559. The 17 active masks processed 34,317,435 scored classes in 26.79 CPU-s, .81 GiB anonymous, .99 GiB runner RSS. The predicted lower bound was too high because 37430 included separate computation of the full synthetic chemistry alternatives and control molecule lookups. 37488 passed 23 tests across all three experiments including the guard fixture. Grade all six signed lists with canonical keys in a separate 3G two-CPU job, 49s cap.

### 2026-12-11 · Canonical gate read

37490 froze 2d03d32b187149c5a01dc82dcf85d55d2bdfc530b9d6e34fcc713d34c36ee9dd. 12.54 CPU-s scope, 13.74 process, .49 GiB anonymous and 1.26 GiB peak RSS. All six arms filled all 6,575 slots. Paid canonical RR@25 and 95% paired differences against each native score use all 263 controls and 254 formula clusters.

| Scorer | Allocation | First | Top 25 | RR | RR change [95%] |
| --- | --- | ---: | ---: | ---: | --- |
| Fixed | Native | 4 | 20 | .02730 | baseline |
| Fixed | Normalized | 0 | 15 | .01450 | −.01280 [−.02500,−.00275] |
| Fixed | Hard cap | 4 | 16 | .02384 | −.00347 [−.00996,.00148] |
| Learned | Native | 4 | 14 | .02180 | baseline |
| Learned | Normalized | 3 | 13 | .01890 | −.00290 [−.01263,.00550] |
| Learned | Hard cap | 4 | 14 | .02295 | +.00115 [−.00460,.00631] |

The primary contrast adds no hits, loses one, improves three reciprocal ranks and harms seven. Owner-resampling interval [−.01302,.00623]. It misses every guard criterion. Hard cap exchanges five hits in each direction. Even the native learned-vs-fixed sign is negative at −.00550 [−.02047,.00871]. No larger deployment.

### 2026-12-11 · Post-lock compact capability check

Records search found no earlier exact endpoint support count for this compact panel and mask. 37430 found 182/263 with enough measured support to define a positive target class. How many contain a product sharing the exact constitutional key? Reuse the 37134 independent canonical witness engine and all 17 role masks. Require all six paid arms' matches to fall within support. Count any owner reachable in their union. Expect 25–90 eligible keys and at least six missing from all six lists. This test reopens no menu or decision. CPUjob 4G, two CPUs, 38s limit. Expected 5–16 CPU-s, ~.8 GiB anonymous and 1.5 GiB mapped RSS. Floor ~3 s from the cached grade and graph passes.

### 2026-12-11 · Exact support after the decision

37495 stamped d127851f32039052b00501d3443ef1c640c0c0f63d09d0502a6307bd41a7a6b0. 152 eligible witnesses led to 68 distinct drawn products matching the required connectivity and mass. Canonical answers are actually possible for 55/263 owners, versus 182 with only the required terminal mass and attachment element. The two native lists together represent 24, all six lists represent 28, and 27 attainable owners remain outside every response. No impossible hit in any list. Scope 8.77 CPU-s and .66 GiB anonymous, process 9.99 CPU-s and 1.39 GiB RSS.

**Failure locus.** The scarcity of compatible end drawings makes class-level evaluation optimistic. In addition, frequency correction penalizes successful dense classes. Normalizing every class did not rescue the primary learned score and removing sibling products lost as many owners as it recovered. A credible replacement must compare complete correct molecular graphs against complete false products in the actual source-eligible dictionary. Prioritize canonical RR on these compact controls before spending on broad replay.

[Training-control controller](../../scripts/discovery/complement_allocation_run.py), [blind issuer](../../scripts/discovery/complement_allocation.py), [paid judge](../../scripts/discovery/complement_allocation_judge.py) and [upper bound](../../scripts/discovery/complement_allocation_bound.py). The signed release and reports total 796,511 bytes at `data/tmp/discovery_complement_allocation_20261211/`. For independent repetition use fresh scratch paths via cpujob, replacing run-specific locks only once the preceding stage is complete. No shared model, challenge slate or serving behavior was changed.
