---
date: 2026-12-12
line: discovery
arm: observed-path
status: completed
result: "39213/14. Products coupled .719606 vs hazard .696445 on 1,438 (+.02316 simultaneous [.00905,.03727]), history 85/15 .474530 vs .462836 (+.01169 [−.01765,.04104]). Independent .718066 and .481198."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/observed_event_direct*.py, scripts/discovery/observed_event_grade.py, tests/test_discovery_observed_event_direct.py
scratch: data/tmp/discovery_observed_event_20261212/path_reader_issue/
---

## 2026-12-12 · Can second boundaries improve the actual chemical ranking?

Records search for path-reader and ion-hazard found [path likelihood](2026-12-12_discovery_path-reader.md), [39125/36 signed observations](2026-12-12_discovery_observed-two-channel.md), [39138/39 raw comparator](2026-12-12_discovery_observed-event.md), [product evidence](2026-12-12_discovery_observed-cleavage-products.md). Single-boundary hazard improves all four raw prospective sources but still misses 381 firsts among the 1,233 retained. More than 98% of retained positions have at least one second-boundary witness. The mere existence of a witness cannot distinguish them. A strong signal would be a specific path beating the other explanations at that peak, robust to the number of opportunities.

Match the complete signed full and product-weighted menus and measured virtual carrier assignments of 39125. Score both second-boundary readers and all four path perturbations before touching either development population's outcomes. The table requires complete K2 geometry and signed offsets on both menus. Use both full computations as a rebatching audit of the second-order paths over every shared position, including rare large molecules. Reproduce 39018/19, 39054 and 39138/39 raw decision grades before new conclusions. Charge every owner without support zero. Historical aggregate .85 member and .15 masked. Compare all arms to matched first-break paired and coupled to each alternative on each menu, and products vs full for each fit, using simultaneous paired family bootstrap intervals. No release to Kaggle, visible test labels, calibration or reserve use.

Primary contrast coupled vs signed hazard environment on product-weighted menus. Forecast coupled .709 vs .69644 prospective, .476 vs .46284 historical. Predict independent .706/.474, no-ring .700/.464, no-chain .703/.468, neither .690/.456, orientation swap .686/.449. Expect larger gains on natural products with fused cycles than on Enveda-180. Additional false matches and overcounting of the integrated denominator are direct risks. Expect within-formula changes to account for >70% of the prospective difference.

CPU fixtures 2 CPUs 3 GiB 36s, estimate 6–11 CPU-s with .7 GiB anonymous and 1.5 RSS vs 3s and .5 GiB imports. Signed projection includes 57M secondary events. Estimate combined profile + raw issue 18–32 GPU-s (.009 GPU-h), 17–30 CPU-s (.0083 CPU-h), 4.0 GiB RSS and 2.2–3.2 anonymous vs 11.24 CPU-s and 1.93 GiB for raw observation verification plus device initialization. Four complete graphs with ~1.3M secondary events per hot batch, 4–5.8 GiB device vs ~2 GiB resident features and event tensors plus activations. mlq priority 2, gpuscope 5 GiB host and 7 GiB device, 2 CPUs, 57s cap including cold graph compilation and signed projection reopens. Audit before a second run if memory or computation estimates fail. CPU grade each 2 CPUs 5 GiB 52s, expected .006–.009 CPU-h, 3.2 GiB RSS and ~1.6 anonymous vs 39138/39 ~.0045 CPU-h, 2.9 GiB mapped and 1.4 anonymous.

### 2026-12-12 · Prior count correction

Before issuing, the prospective control has 903 firsts at .627955 of 1,438, so 330 of 1,233 retained answers missed first place. The opening count of 381 was incorrect. The forecast and contrast are unchanged.

### 2026-12-12 · Driver lock

39161 two fixtures passed, including exact overlap addressing on complete positions and 34 registered comparisons. Disk projections for both policies draw from the signed common K2 geometry and the same resolved K1 axis. The raw issuer reuses the fitted path_reader_issue and event_issue.increments without edits.

### 2026-12-12 · Second boundaries transfer to raw observations

39185 [sealed paths](../../data/tmp/discovery_observed_event_20261212/path_reader_issue/issue/receipt.json) 76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515 from 39151 cfe23ba5. Supports shared 88,947 and 146,790 owner–structure pairs over independent rebatching. At most 3 and 6 outputs per arm differed on these, max 7.63e−6 and RMS ≤3.68e−8. The real four graphs used 2.89s cold plus 3.52s total warm. 14.35 CPU-s, 2.92 GiB RSS, 2.07 anonymous, .868 device allocated and 1.65 reserved. The pre-run estimate substantially overcounted live activations at inference. 39213 [prospective](../../data/tmp/discovery_observed_event_20261212/path_reader_issue/prospective_grade.json) and 39214 [historical](../../data/tmp/discovery_observed_event_20261212/path_reader_issue/history_grade.json) used 14.22 and 16.28 CPU-s, at most 2.98 GiB RSS and 1.39 anonymous. Reproduced each signed control before assessing scores.

| Policy | Paired | Hazard | Independent | Coupled | No ring | No chain | No pairs | Reversed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prospective full | .66612 | .68853 | .71142 | .71446 | .68294 | .69557 | .66880 | .70117 |
| Prospective products | .67644 | .69644 | .71807 | .71961 | .69166 | .70292 | .67724 | .70654 |
| Historical full | .44140 | .45861 | .48355 | .47652 | .45181 | .45129 | .42050 | .46906 |
| Historical products | .44929 | .46284 | .48120 | .47453 | .44955 | .44672 | .42513 | .46798 |

Products coupled gained .02316 [.00905,.03727] against hazard prospective and .01169 [−.01765,.04104] historical. Intervals are simultaneous across 34 family contrasts on each panel. Against independent, +.00154 [−.00456,.00765] and −.00667 [−.01680,.00346]. Neither panel resolves posterior feedback. On prospective products, removing rings cost .02795 [.01480,.04110], chains .01669 [.00578,.02759], both .04237 [.02697,.05777] and reversing orientation .01306 [.00300,.02313]. The orientation effect supports site-specific evidence even when masses and counts stay fixed. Independent's competitive result argues for testing whether conditional assignment improves the model beyond the extra observations.

On products prospective 1,233 retained of 1,438, hazard→coupled moved firsts 903→943, paid 1,208→1,214, retained log loss 1.084→.966. Within-formula RR rose .71001→.73125, accounting for .02124 of .02316 net. The 1,367 train and v13 clear moved .69951→.72224. Enveda-180 .80357→.81534, GNPS .61154→.65446, MassBank .57310→.59290. On 38 Enveda natural products .59062→.64200 coupled or .66092 independent. On 381 historical C2 natural products .46165→.48785 or .49356, on 99 np250 .57773→.60062 or .62240. These overlapping subgroups are descriptive. The exposed panels do not establish a leaderboard forecast.

Historical products retained 519 of 845 and charged all 238 erased answers zero. Hazard→coupled net +10 firsts, but retained log loss 2.456→2.678. Historical heavy550_notwin n=79 regressed .53955→.47257 coupled or .49735 independent. There, independent kept within-formula RR .64056→.64109 while the oracle that moves the answer to its best existing formula score fell .75063→.69032. Likewise on historical C1 n=48, .58140→.53512 independent despite within-formula .62640→.63425. Investigate transfer of *absolute* evidence across formulas separately from the reader's improved ordering.
