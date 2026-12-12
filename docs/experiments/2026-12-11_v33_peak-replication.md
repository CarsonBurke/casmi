---
date: 2026-12-11
line: v33
arm: peak-replication
status: completed
topics: architecture, forward-model, eval-protocol, speed
result: 752 new dev owners, 35964 EMA measured-first full expected MRR@25 +.01756 [−.00090,+.03545] simultaneous. ≥128 peaks n194 +.05951 [+.02074,+.09779], dense minus partial +.05654 [+.01456,+.09974]. Descriptive 2,951-owner change +.00498.
scratch: data/tmp/v33_peak_replication_20261211/
---

## 2026-12-11 · Does the dense-spectrum response replicate?

[36640](2026-12-11_v33_peak-response.md) registered the first 96 affected development owners and saw measured-first minus fixed full expected RR@25 +.01545 [−.02048,+.05034]. The 23 with ≥128 eligible observations gave +.08841 and the other 73 −.00754. The 848 eligible owners were identified entirely from acquisition measurements. [Measured-first](2026-12-11_v33_measured-first.md) had no earlier rank read. Test the remaining 752 once. The first result motivated this replication. Neither subset is an untouched adjudication panel and neither can clear the [35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) training failures.

Keep the first experiment's code at 5c882b188, exact SHA-bound failed 35964 final EMA at step 3350, dev-only files and spectra, input validation, blind inference, absence ranking, four interventions, full/physical/prior-cleared scores, grouped_rr metric-key expected ties at cutoff 25, equal owner weights, all score changes and formula bootstrap. Check the original selection digest and original aggregate digest. Use the original hash order excluding the initial 96 owners before packing or scoring. Emit only aggregates. No reserved owners, other model, tuning or change to defaults.

Primary contrasts on the 752 are full measured-first minus fixed, the same difference on questions with ≥128 eligible packed measurements (all absence capacity displaced), and that dense change minus the change on owners with 65–127 eligible. Report paired pointwise 95% intervals and simultaneous conservative 95% family coverage for these three via Bonferroni percentile bounds on 4,096 shared formula-cluster resamples, RNG 20261211. Treat a high-count gain as supported only with positive lower simultaneous endpoint for the high group. Treat specificity to high counts as supported only with positive simultaneous lower endpoint for the group difference. Count gross movement, top-one changes, and corresponding dense contrasts for measurement expansion without any removal, and for absence removal alone. These other contrasts are descriptive. Predict absolute overall full change <.015, high-group point estimate <+.045 and more absolute movement at high counts. Acquisition mix can confound the density comparison. Across all 848, combine only weighted aggregate means and paired changes with 36640. For the other 2,103 owners every allocation has identical input, so define each paired change to be zero. Report descriptive changes on all 2,951. Do not impute those owners' scores or construct a combined interval from unpaired aggregate summaries.

Group up to four rows by candidate count, measured width after expansion and template presence, at most 1,024 candidate-scan instances. Skip unused capacity. The 128+64 path supplies one physical grid per acquisition. Rebuild the small static fields and template matches, re-select the reduced absence priority prefix and gather by native coordinates. Group equal-width fixed and measured-first rows on the independent batch axis. Score cleared context in one combined call. For the first executed partial and saturated batches check all three derived conditions against independent native calls on those batches. Require static equality and dynamic edge tolerance 5e−5 absolute plus 1e−5 relative. Compare all direct expected RR and top-one credits and stop grading on mismatch. Report largest score drift. Verify mixed batches against singleton fixtures and fail on incompatible shapes.

CPU fixtures and exact acquisition support only before launch. 0 GPU-s. Predict 5–16 CPU-s synthetic checks, 3–9 CPU-s for imports + six dev shards and roster. Minimum ~3 CPU-s each and .6–.8 GiB resident. Estimate .9–1.5 GiB RSS, 3G two CPUs with limits 49s and 37s. 36640 measured 19.07s for 96 singleton acquisitions and checks. At identical cost 752 would take ~149s of packing and inference. Aim for <125s. Hardware minimum 752 Forward and 3,008 physical evaluations with cleared context, ~55–85 GPU-s from batchable compute on 36640. Estimate 85–165 GPU lease seconds, .025–.052 CPU-h. Minimum ~1.5 GiB host for runtime and model plus metadata and host buffers, forecast 3–6 GiB RSS, ~3 GiB allocated GPU floor and 5–11 GiB estimated. Use 9G host and 15G GPU, 3 CPUs, priority 2, two host workers and depth two, time limit 247s allowing observed import, shared load and heavy-tail variance. No per-query files.

### 2026-12-11 · Import guard

36699 rejected a changed main-tree panel evaluator before reading any owner. The CPU -c invocation put the working directory before the requested import tree. Retry with -P to honor the pinned imports, same preflight budget, no changes to inputs, scoring code or selection.

### 2026-12-11 · Bound dispatch

36701 verified the original ten dependency files, [original reader](../../scripts/v33/peak_response.py) and grader, first aggregate and registered dev shards. Its first-96 digest matched e6c53286…ec058. Remaining 752 owners SHA-256 f7d2832a61996046bf6d97d4e89f2cec8611bde37de27d49c1b5fa0e26f03b48 include 194 with at least 128 eligible observations. Layout SHA-256 08afa2cd81083d537365e17bae9f52f47cfa0759a9fd0773f645bd0529d0f711 binds the 322 batches (25 singletons, 180 pairs, 101 triples, 16 groups of four). 3.42 CPU-s and 1.18 GiB process peak RSS. 36723 passed 8/8 CPU checks including batched vs singleton and independent full calls, exact roster partition, formula grouping and descriptive denominators. 6s job, .53 GB resident. [Reader](../../scripts/v33/peak_response_replication.py) a7143d0b68f33fb63d05d68b5efaab5e3e081aa53e1ef3d229a86a24f7f09191, [grader](../../scripts/v33/peak_response_replication_stats.py) 9034728a24576e2d3fc31f2f8a5937e888dd150173ca298aeb90af09ed83a609. Run with both new scripts copied to the same 5c882b188 import root used for 36640.

```bash
P="$PWD/.worktrees/v33-peak-response"
mlq submit --json --name v33-peak-replication --cwd "$PWD" --priority 2 \
  --memory 9G --cpus 3 --vram 15G --time-limit 247s \
  --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
  -- "$PWD/scripts/host/gpuscope" --mem 9G --vram 15 --time-limit 247s -- \
  env CASMI_SRC="$P/src" PYTHONPATH="$P:$P/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$PWD/.venv/bin/python" -P "$P/scripts/v33/peak_response_replication.py"
```

### 2026-12-11 · Post-dispatch compatibility check

36733 dispatched with pinned inference code. Main has since changed the packer and joint code. Run only the same synthetic fixtures and a zero-padding test under main to detect integration incompatibility while preserving the original diagnostic. Predict 4–11 CPU-s, ~1 GiB RSS against 3 CPU-s imports and .6 GiB floor. Use 2G two CPUs 29s, zero GPU-s.

### 2026-12-11 · The dense response replicated

[36733 aggregate](../../data/tmp/v33_peak_replication_20261211/report.json), SHA-256 2e0fc4d479ca3aa93f28f96b69a078277bae2d6b30ecb3e5d771e9606e4be4e5. All 752 remaining owners scored across 690 formulas. Results are equal-question expected MRR@25 under the failed 35964 EMA. Density is the number of eligible packed peaks across the retained scans. The two positive lower simultaneous endpoints meet both registered high-count criteria. The overall simultaneous interval includes zero.

| Full measured-first minus fixed | Questions | Change | Pointwise 95% | Bonferroni family 95% |
|---|---:|---:|---:|---:|
| Remaining affected | 752 | +.01756 | [+.00236,+.03219] | [−.00090,+.03545] |
| ≥128 observations | 194 | +.05951 | [+.02733,+.09061] | [+.02074,+.09779] |
| Dense minus 65–127 | 194 vs 558 | +.05654 | [+.02075,+.09156] | [+.01456,+.09974] |

The other 558 changed by +.00298 [−.01282,+.01913], 65 up and 65 down, 36 top-one gains and 32 losses. The dense 194 had 44 up and 19 down, 27 top-one gains and 6 losses. These 194 supplied 87.4% of the net reciprocal rank change. Mean absolute movements .11014 dense vs .07702 partial support the movement prediction. Both the overall and dense point estimates exceeded the preregistered forecasts. Counts could proxy acquisition mix, owner type or physical difficulty. The comparison does not establish the causal role of density or an optimal threshold.

| Allocation | Total MRR | Top-one | Dense total | Partial total | Physical MRR | Cleared MRR |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 64 + 64 | .72912 | 428 | .71126 | .73533 | .62917 | .68077 |
| Expanded 128 + 64 | .74443 | 448 | .74544 | .74408 | .64290 | .69316 |
| Drop-only | .72302 | 423 | .70169 | .73044 | .61731 | .67125 |
| Measured-first | .74668 | 453 | .77077 | .73831 | .62724 | .68846 |

| Total readout | All ΔMRR | Up / down | Gross increase / decrease | Dense ΔMRR, pointwise 95% | Partial ΔMRR |
|---|---:|---:|---:|---:|---:|
| Measured-first − fixed | +.01756 | 109 / 84 | .05157 / .03400 | +.05951 [+.02733,+.09061] | +.00298 |
| Expanded − fixed | +.01531 | 103 / 69 | .04414 / .02883 | +.03419 [+.00294,+.06437] | +.00875 |
| Drop-only − fixed | −.00610 | 47 / 58 | .01473 / .02083 | −.00956 [−.03288,+.01372] | −.00490 |
| Measured-first − drop-only | +.02366 | 109 / 76 | .05124 / .02757 | +.06908 [+.03896,+.09893] | +.00787 |
| Measured-first − expanded | +.00225 | 50 / 45 | .01782 / .01556 | +.02533 [+.00239,+.04877] | −.00577 |
| Difference of measurement effects | +.00835 | — | — | +.03489 [+.00611,+.06460] | −.00087 |

**What changed.** 25,823 added observations, representing 14.44% of mean expanded observation weight, displaced 25,349 of 47,498 absences. 474 slots had been empty. Measurement support also changed 29,170 template feature cells. A positional prefix would have removed the wrong columns on 547 questions. In dense cases, dropping every absence at the original observed quota lost .00956. Adding observations with all absences kept gained .03419. With 128 observed positions already exposed, removing absences gained another .02533. The sign change and interaction are exploratory. This design lets both direct observed edges and their template correspondences change.

**Head dependence.** Across 752 owners, measured-first moved the physical head −.00193 [−.01743,+.01238] and the cleared head +.00768 [−.00814,+.02288]. Expansion preserved absences and moved physical +.01372 [+.00062,+.02689] and cleared +.01238 [−.00161,+.02581]. Given the expanded observations, removing absence capacity moved physical −.01565 [−.02504,−.00654]. The full reader benefits most from the dense allocation. The physical and cleared comparisons here are across all owners, so they cannot settle the dense effect by head. Test both retained and displaced absences in matched training, with separate prior dependence and dense readouts. These condition changes were never trained into this checkpoint. No defaults, gates, leaderboard forecast or submission decision change.

**Combined descriptive changes.** Weight 36640 and 36733 by their counts and use zero difference for each of the 2,103 structurally unaffected owners. Fixed .72589, measured-first .74321 over the 848 affected. Among them the 217 dense owners changed by +.06258 and the 631 partial owners by +.00176. Combined effects below have no intervals because the first aggregate kept no owner contributions for a shared formula bootstrap. Absolute scores are deliberately omitted for unscored owners.

| Contrast | Affected 848 total | Retained 2,951 total | Retained physical | Retained cleared |
|---|---:|---:|---:|---:|
| Measured-first − fixed | +.01732 | +.00498 | −.00026 | +.00236 |
| Expanded − fixed | +.01574 | +.00452 | +.00398 | +.00376 |
| Drop-only − fixed | −.00675 | −.00194 | −.00325 | −.00272 |

**Checks and cost.** 24 direct controls across eight questions met the input tolerances and matched expected RR and top-one credit on all three heads. Max logit drift .04482. The execution is numerically approximate. No claim of parity on all scores. 36740 passed all nine synthetic tests against current main including short-row padding, 6s, .53 GB resident. 36733 took 84.37s packing plus inference, 112 ms per question vs 199 ms on 36640. This is 1.77× observed throughput on different question sets. GPU active samples were 314–348 W and 65–82% after startup during larger batches. Full job 93.59s, mlq 103.38 CPU-s, 5.92 GiB process peak RSS, 2.70 GiB anonymous, 8.55 GiB cgroup peak including file cache. 16,502 MemoryHigh reclaims with no hard-limit events. Revisit mapped file access locality before scaling this layout. CUDA 4.16 GiB peak allocated, 5.78 GiB reserved. No new grade on the original 96. No reserve or test read.
