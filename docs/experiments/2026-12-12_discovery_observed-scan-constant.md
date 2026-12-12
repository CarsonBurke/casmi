---
date: 2026-12-12
line: discovery
arm: observed-scan-constant
status: completed
result: "40237–38 frozen complete vs FIT projection mean +.01154 [.00071,.02236] prospective and +.00525 [−.01292,.02341] history. Constant offsets recover .02365 of .02890 historical erasure gap."
---

## 2026-12-12: observed-scan-constant (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-12-12 · Is the average foreground change a learned intercept?

Records searches scan-mean, conditional-precision and same_adduct found [40127/28 and 40167](2026-12-12_discovery_observed-scan-mean.md), [40119/20](2026-12-12_discovery_scan-mean-grade.md), [39963](2026-12-12_discovery_scan-marks.md) and [conditional precision](2026-12-12_discovery_conditional-precision.md). Historical quality embedding has 93.3% of its energy in the owner mean and the average corresponds to changing foreground likelihood weight 1.211→.594. This could be a learned global offset, an acquisition-dependent scalar attenuating the physical score, or a change in the relative importance of individual peaks.

Freeze both 39963 complete and standalone quality fits. Use only the 70,902 signed FIT acquisitions to estimate population constants. No labels, charging by truth, candidate evidence or protected roles. Averages are first within retained anchors of an owner and then uniformly across owners. Report anchor counts, acquisition counts, effective population for equal-owner and pooled-anchor weights, moments by scan count (1, 2–3, 4–8, >8). For the complete fit measure both average 80-dimensional projection and projection of average 48-dimensional input. Also retain density fields 0:8 or non-density fields 8:48 with the other fields replaced by their population mean. This diagnostic may break correlations present during training. Separately multiply the erased physical increment by average aligned foreground weight divided by average erased weight. Report the global and scan-count-conditioned ratios. Strip supplied adduct identifiers from the scalar estimate, retain measured polarity and precursor. A fixed ratio matches mean foreground activity in FIT. It does not fit a logit temperature or optimize exposed ranking.

Issue on both raw full and products 845 historical and 1,438 prospective. Use the same deterministic 39963 score path. Primary complete vs global FIT projection and fixed family intervals on both policies for all registered rank contrasts, grade every role including misses. Compare each vs owner mean, matched constant and scalar controls, retained NLL decomposition, support by acquisition length and effective family count. Verify matched complete, mean_owner, erased, quality, cross and repeat responses bitwise vs 40108 and 40002 before labels. No re-ranking on protected panels.

Expected scalar ratio .60–.80. Predict products complete minus global +.006 prospective, +.004 historical, quality minus scalar +.009 prospective and +.008 historical, and owner mean minus global +.003 prospective, +.005 historical. Expect global to rescue ≥50% of the historical erasure gap, but the attenuated physical score will fail to recover at least .15 nats on historical retained NLL. A small difference between density-only and full while mean input replacement damages NLL would motivate a direct exposure reliability signal. All comparisons on exposed panels.

CPU fixtures 2 CPUs 3 GiB 35s .002 CPU-h per stage .6 GiB anonymous vs 40165 7s .54. FIT moments 2 CPUs 4 GiB 85s .015 CPU-h 2.2 GiB RSS 1.2 anonymous. Floor .45 GiB imports, .41 GiB FIT ion columns, .61 GiB feature mmap plus one block. Reuse the same pairs for both released nets, batch owners by occupied ion count, cost at most 70,902 × 96² pairs. 40167 reference 1.51 CPU-s for 2,283 owners including nominal neighborhoods and repeated secants. One priority 2 GPU gpuscope 4 CPUs 4 GiB host 3 GiB device 34s. Expect 16–25 GPU-s .006 CPU-h, 3.3 GiB RSS 2.3 anonymous 2.1 reserved vs 40108 17.13 CPU-s 3.25 RSS 2.32 anonymous 1.80 reserved. Two raw grades via cpujob 2 CPUs 5 GiB 50s .006 CPU-h each 3.2 RSS 1.6 anonymous vs 40127/28 15.9–17.6 CPU-s 2.98 RSS 1.38 anonymous.

topics: inverse, architecture, training-recipe, dev-panels
code: scripts/discovery/scan_constant_fit.py, scripts/discovery/scan_constant_issue.py, scripts/discovery/observed_scan_constant_grade.py
scratch: data/tmp/discovery_observed_event_20261212/scan_constant_issue/

### 2026-12-12 · FIT intercepts

40214 two CPU fixtures 6s .49 GiB anonymous. [40219 FIT](../../data/tmp/discovery_observed_event_20261212/scan_constant_issue/fit.json) 32473ed28707ea8c9090781d00743215182e3dc8f91916f6faf5d9ca53453c53. 19.19 CPU-s 1.96 GiB RSS .94 anonymous 2.66 with file cache. Occupancy grouping computed 633,709,952 pairs for 633,445,219 live, saving 3% of a padded traversal. Reuse 1 CPU and 3 GiB for this read. Counts below use equal weight per nonempty owner and potential effective owner count under pooling all anchors. No supplied adduct codes in either moment.

|Scans|Owners|Anchors|Pooled effective owners|Complete scale|Quality scale|
|---|---:|---:|---:|---:|---:|
|All|70,902|6,652,999|69,876|.76340|.77712|
|1|1,788|110,134|1,334|.35783|.42179|
|2–3|17,388|1,607,598|16,991|.62811|.62113|
|4–8|43,166|4,114,579|43,020|.80613|.81935|
|9+|8,560|820,688|8,556|.98105|1.03802|

Apply all 21 [registered contrasts](../../scripts/discovery/scan_constant_issue.py) to both raw policies, two additional across policies. For alignment, restore either assignment or reliability keeping the other at the global projection. On each panel show equal query and effective family counts in scan strata. Primary historical estimate keeps its 85/15 mixture. The cardinality association in FIT makes length-conditioned attenuation more plausible than a global temperature. No change to the preregistered primary.

### 2026-12-12 · Constants explain part of the observed improvement

40223 and 40234 four additional tests passed, 6s and 8s .54/.63 GiB anonymous. [40224 raw](../../data/tmp/discovery_observed_event_20261212/scan_constant_issue/issue/receipt.json) 3a925c7298aa2d7d17a721f739de908cccc01e2d08c414cee3edd4c92cdb2cca, 15.78 CPU-s 3.35 GiB RSS 2.31 anonymous 1.82 GPU reserved. [40237 history](../../data/tmp/discovery_observed_event_20261212/scan_constant_issue/history_grade.json) 19adb621, [40238 prospective](../../data/tmp/discovery_observed_event_20261212/scan_constant_issue/prospective_grade.json) b1124ab0. 19.73/18.00 CPU-s 3.02 GiB RSS 1.34/1.43 anonymous. All six raw controls matched bitwise and all four scalar energies were exactly the expected multiples on every physical position. Retain 45,386,192 bytes.

|Products 39963 frozen intervention|Prospective RR|History RR|Prospective retained NLL|History retained NLL|
|---|---:|---:|---:|---:|
|Complete|.726766|.506048|.8380|1.7722|
|Owner mean|.721899|.507662|.8644|1.7528|
|FIT projection mean|.715229|.500802|.9261|2.0960|
|FIT input mean|.716251|.498665|.9290|2.0999|
|Density varies, rest at FIT means|.719174|.503467|.8976|2.0155|
|Non-density varies, density at FIT means|.724985|.506564|.8690|1.8220|
|Aligned quality, FIT mean assignments|.725251|.504410|.8439|1.7301|
|Aligned assignments, FIT mean quality|.718074|.496227|.9539|2.3388|
|Erased|.706630|.477147|1.1353|2.8701|
|Erased × global ratio|.711732|.488303|.9863|2.3462|
|Erased × scan count ratio|.714588|.496702|.9390|1.9740|
|Standalone quality|.722864|.506241|.8441|1.7765|
|Standalone quality FIT mean|.716789|.501525|.9228|2.1304|
|Standalone quality erased|.716344|.488463|1.0087|2.4823|
|Standalone quality erased × global|.716990|.501006|.9257|2.1266|
|Standalone quality erased × scan count|.716958|.502324|.8948|1.8621|

Complete minus FIT projection mean +.01154 [.00071,.02236] prospective and +.00525 [−.01292,.02341] historical. Corresponding NLL −.08814 [−.16053,−.01575] and −.32380 [−.55355,−.09405]. Full policy +.01072 [−.00015,.02159]/+.00190 [−.01640,.02020]. Constant offsets recover .02365 of the .02890 historical erasure contrast, but only .00860 of .02014 prospective. Owner mean minus global +.00667/+.00686. The prospective gain was larger than predicted.

On standalone quality, the global projection and simply multiplying the erased energy by a scalar give nearly identical rank, −.00020 [−.00497,.00457] prospective and +.00052 [−.00454,.00558] historical. NLL differences −.00288/+.00376. Actual quality improves NLL −.07868/−.35383 over the global projection. Replacing the fixed scalar by one depending only on scan count gives historical NLL −.26455 [−.41697,−.11212], prospective −.03090 [−.07053,.00873]. This explains a substantial fraction of the historical likelihood change.

Larger learned weight attributions to density in 40167 coexist with valuable information from the remaining measurements. Keeping density fixed at FIT averages while supplying other measurements recovers most of the complete ranking, difference +.00178/−.00052. Fixing the non-density fields costs .00759/.00258 rank and .0596/.2433 retained NLL. Exposure, complement and direct recurrence fields can encode peak density indirectly. This is a frozen perturbation, including interventions off the learned joint support. The scalar estimates condition on acquisition count alone. They leave changes in the relative influence of individual products unidentified. Separately [conditional precision](2026-12-12_discovery_conditional-precision.md) trains this scale in competition.

|Scan stratum|Queries|Effective families, equal queries|Complete|FIT projection|Erased × scan count|
|---|---:|---:|---:|---:|---:|
|Prospective empty|12|12|0|0|0|
|Prospective one|207|207|.5502|.5214|.5428|
|Prospective 2–3|420|420|.7666|.7527|.7461|
|Prospective 4–8|613|613|.7854|.7742|.7765|
|Prospective 9+|186|186|.6870|.6981|.6767|
|Historical one|225|32.3|.3728|.3621|.3597|
|Historical 2–3|448|105.7|.4474|.4428|.4409|
|Historical 4–8|172|87.5|.4479|.4522|.4434|

Prospective 1,438 owners, 8,369 scans and 121,718 retained anchors. Historical 845 owners, 2,053 scans and 68,673 anchors. Reported exposure cells use uniform owner means. At historical 85/15, effective owners 778.3 and effective families 72.7 across 581 labels, compared with 85.3 effective families under uniform query weights and 93.1 under pooled anchors. These Kish counts show weight concentration under the existing family key. They do not quantify correlation of losses inside families. Intervals resample the actual family units. Selection and acquisition differ sharply across cells, so the worse prospective 9+ point estimate does not isolate a causal scan-count effect.
