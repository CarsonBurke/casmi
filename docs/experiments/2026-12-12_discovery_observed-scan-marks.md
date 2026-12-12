---
date: 2026-12-12
line: discovery
arm: observed-scan-marks
status: completed
result: "40023–24 products complete .726766 (+.002415 [−.006573,.011403] prospective) and .506048 (+.005373 [−.010665,.021410] historical). Historical retained NLL −.24584 [−.42635,−.06534], quality alone −.24153."
topics: inverse, architecture, training-recipe, formula-adduct, dev-panels
code: scripts/discovery/observed_objective_grade.py, scripts/discovery/observed_scan_marks_grade.py
scratch: data/tmp/discovery_observed_event_20261212/scan_marks_issue/
---

## 2026-12-12 · Do the extra measurement contexts improve isomer discrimination?

Search for scan-marks and observed-cross-scale found [39963 training](2026-12-12_discovery_scan-marks.md), [39867/68 controls](2026-12-12_discovery_observed-cross.md), [39833 context](2026-12-12_discovery_path-scan-context.md) and [39976/79 rival outcomes](2026-12-12_discovery_observed-cross-scale.md). Between-formula supervision improved absolute chemical evidence, but physical preference over 45,849 historical isomer rivals changed only .0005. Test the 48-dimensional information from the complete scans on the unchanged 96-anchor assignment geometry. It can distinguish the relative evidence of two assigned products. It cannot recover products missing from this geometry.

Issue raw full and products via observed_event_direct from 39963 8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882. Check complete coverage and bitwise cross and repeat vs 39862, 39322 before grading. Include all 845 historical (85/15 RR) and 1,438 prospective with unsupported queries at zero. Primary complete minus cross, plus complete minus repeat, assignments vs quality, each vs cross, complete vs each and vs erasure and reversal, marginal vs cross, joint activity vs marginal, complete and cross. Compare both policies jointly in 28 simultaneous RR@25 contrasts with 8,192 family draws. Use separate simultaneous intervals over 39 retained NLL contrasts per policy and role. Inspect pre-existing heavy, multi-scan and natural product cells. Determine whether extra context helps when omitted recurrence is actually measured and whether reversal affects the hardest symmetric isomer rival. No other roles or production changes.

Prediction products complete .727 vs .72435 prospective and .504 vs .50067 historical. Assignments .726/.502 above quality .725/.501. Marginal .725/.505. Joint activity .728/.508. Expect at most .003 multiscan advantage over single-scan. Reversal should cost .002–.004 on queries with strong omitted direct recurrence, with less effect on historical because such evidence is sparser. Exposed panels only.

Use 39862 profile with nine responses vs seven and a 48-feature observed context projected once per arm. CPU tests 2 CPUs 3 GiB 35s .002 CPU-h .65 GiB anonymous vs imports .48 and 3s. Priority 2 GPU gpuscope 4 CPUs 5 GiB host 10 GiB device 44s. Forecast 19–30 GPU-s .009 CPU-h, 3.7 GiB RSS 2.5 anonymous and 2.6 GiB reserved vs 39862 18.45 CPU-s, 3.12 RSS / 2.16 anonymous / 1.63 device and 16s worker. Two additional useful predictions and the contextual projection add ~3–5s. CPU grades 2 CPUs 5 GiB 50s each, .006 CPU-h each, 3.2 GiB RSS 1.6 anonymous vs 39867/68 14.5–15.9 CPU-s, 2.99 RSS and 1.40 anonymous. No extra pass on the full unpruned scores.

### 2026-12-12 · Raw score seal

[40002 physical receipt](../../data/tmp/discovery_observed_event_20261212/scan_marks_issue/issue/receipt.json) f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9. 14.03 CPU-s, 3.26 GiB RSS, 2.20 anonymous, .95 allocated / 1.76 reserved device. 11s worker after imports. The 10 GiB reservation was high compared with the actual allocator. Reuse about 3 GiB for similar geometry. Maximum absolute difference across common historical or prospective offers 7.63e−6. Verify cross and repeat at identical geometry before opening.

Measure omitted direct support on each retained anchor in the original source columns. Count the fraction with a positive calibrated contribution from an omitted witness. Strong means at least a quarter of anchors, weak means nonzero below a quarter, absent means no such support among owners with retained anchors. Context comparisons condition on these observables. Measure physical preference at products over all rivals and the symmetric strongest posterior rival as in [39976/79](2026-12-12_discovery_observed-cross-scale.md), for complete vs cross, reversal, erasure, marginal vs cross and joint activity vs marginal. Additional cells are descriptive.

### 2026-12-12 · Additional context improves likelihood more than rank

40021 five checks passed, .61 GiB anonymous, including bit-level changes to each control, coverage strata, masked misses and paired uncertainty. [40023 historical](../../data/tmp/discovery_observed_event_20261212/scan_marks_issue/history_grade.json) f43dfa02, [40024 prospective](../../data/tmp/discovery_observed_event_20261212/scan_marks_issue/prospective_grade.json) 71cbea07. 14.88/13.58 CPU-s, 2.93 GiB RSS and 1.27/1.37 anonymous. All 39862 and 39322 repeated tensors matched bitwise on all four supports. Retain 23,045,235 bytes.

|RR@25|Cross|Quality|Assignments|Complete|Erased|Reverse|Marginal|Joint activity|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective full|.719433|.718548|.718873|.721114|.703221|.714350|.717669|.718578|
|Prospective products|.724350|.722864|.723548|.726766|.706630|.719827|.722429|.723312|
|Historical full|.500637|.505406|.500602|.504858|.475940|.506385|.494560|.492772|
|Historical products|.500675|.506241|.504701|.506048|.477147|.506624|.493955|.495809|

Products complete vs cross +.002415 [−.006573,.011403] prospective and +.005373 [−.010665,.021410] historical. Erase the complete fit's measurement channel, costs .020136 [.008856,.031415] and .028900 [.008225,.049576]. Reverse the correspondence within scan, costs .006939 [−.000463,.014341] and −.000577 [−.009518,.008365]. Assignments vs quality +.000685 [−.008040,.009410] and −.001540 [−.015360,.012280]. Marginal vs cross −.001922/−.006720. Joint activity vs marginal +.000883/+.001854 and vs complete −.003454/−.010239, all four intervals include zero. The advantage forecast for integrated activity was absent.

|Product NLL term, retained only|Cross|Quality|Assignments|Complete|Erased|Reverse|Marginal|Joint activity|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective formula|.0698|.0592|.0653|.0525|.1075|.0511|.0836|.0665|
|Prospective structure|.8244|.7849|.8139|.7855|1.0278|.8173|.8134|.7855|
|Historical formula|.2931|.1707|.2337|.1629|.5168|.1645|.4701|.3505|
|Historical structure|1.7250|1.6059|1.6839|1.6094|2.3532|1.6133|1.8823|1.7358|

Historical complete vs cross formula NLL −.13021 [−.24314,−.01727] and structure −.11564 [−.25576,.02448]. Total −.24584 [−.42635,−.06534]. Quality alone gives total −.24153 [−.40919,−.07388]. Assignments cost .14109 [.01112,.27107] vs quality. Joint activity costs .31414 [.01343,.61485] vs complete. On prospective, reversal increases structure NLL .03175 [.00551,.05800]. Historical reversal changes total NLL only .00557 [−.04411,.05525]. Erasure can create an out-of-distribution hidden state. The available reversal leaves every common scan covariate intact.

Historical heavy550 RR cross .5699→.6116 complete, .6140 reversed. Complete rescued four first choices here and lost none, three changes from another formula. On historical C2 NP .5099→.5177, low-literature .4154→.4147 and Enveda examples .6738→.6628. No coherent advantage from greater recurrence. 17,348/68,673 historical and 57,009/121,718 prospective retained observations have omitted direct support. On those owners with at least one in four anchors supported, historical .4254→.4173 (315 queries) and prospective .8027→.8036 (891). Reversal costs −.0021 and +.0042 respectively. These strata differ by nuisance factors including scan count.

For the strongest wrong isomer under either complete or cross (symmetric selection), chemistry-only reversals were 24 gains vs 24 losses historical and 51 vs 49 prospective. All-isomer preference changed +.00310 and +.00066, respectively. The largest historical effects are consistent with scan-level reliability and uncertainty rather than precise identification of the correct ion's path. An intervention that preserves the mean learned context while removing its within-scan variation can test that interpretation.
