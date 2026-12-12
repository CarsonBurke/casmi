---
date: 2026-12-12
line: discovery
arm: withheld-grade
status: completed
result: "39451/52. Topology vs repeat +.002988 [+.000936,+.005040] on supplied 18,038 and +.008666 [+.000909,+.016423] on historical mixed. Global pooling .746924 vs topology .744933 supplied. Matched full aliases 126 vs 125 of 160 assigned."
topics: inverse, architecture, training-recipe, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/withheld_grade.py, tests/test_discovery_withheld_grade.py
scratch: data/tmp/discovery_event_grade_20261212/withheld_ion/
---

## 2026-12-12 · Independent test of the withheld-ion reader

Search for withheld-ion, peak-pair-triangles and posterior-award found the [trial](2026-12-12_discovery_withheld-ion.md), [proposed interaction](../ideas/withheld-ion.md), [38488](2026-12-12_discovery_objective-audit.md) and [peak pair proposal](../ideas/peak-pair-triangles.md). Evaluate at the [39313–14 repeat](2026-12-12_discovery_yield-grade.md) control. Use the [locked judge](../../scripts/discovery/event_grade.py) on the same 18,038 and 845 exposed menus. Preserve all misses, registered comparisons and outside-odds checks. Track repeat reissue against the original prices and verify all paid and full-target changes.

Predict .751 topology vs .74194 repeat and .744 global pooling on supplied RR, .747 sharp and .753 smooth. Forecast topology same-coverage AUC gain .008 and .012 assignment gain over repeat among [the 160 full aliases with matched protocols](2026-12-12_discovery_context-spectra.md). Also compare the signed assignment of the isolated physical increment and its held-out topology channel (topology minus erased). I expect .56–.64 for the isolated physical assignment on exact aliases and .50–.55 on the channel contribution alone. These measure the ability to assign two unknown spectra to two molecules and to get each ranking right individually. No reserve or raw inference. 

Review independent quadratic scores and derivatives including common competition, two endpoints, global routing, initialization and censoring. Compare smoothed action gradients against a direct capacity projection, and measure the actual gradient pressure on signed reached examples. Forecast more than half of correctly-ranked answers have <.01 contribution from the sharp award relative to CE, and at least twice as many non-negligible contributions at smooth width. This describes gradients at the resulting predictions, without access to the training tape.

CPU-only through cpujob with two CPUs. Grade 4 GiB 53s per role, forecast 13–22 CPU-s and 3.2 GiB RSS with 1.3 GiB anonymous vs 39313/14 13–14s and 1.16. Independent fixtures 3 GiB 36s, expected 5–9 CPU-s and .7 GiB anonymous vs 3s and .5 GiB imports. Supplemental profile and matched read 5 GiB 53s per role, forecast 15–24 CPU-s and 3.5 GiB RSS, 1.4 GiB anonymous vs 39208 13.5s and 2.65 GiB. Profile the first 512 rows of the objective audit before processing the rest in blocks. Reuse physical products, labels and original projection, with no raw entropy recomputation.

### 2026-12-12 · 39439 independent gradient and implementation review

Five [CPU fixtures](../../tests/test_discovery_withheld_grade.py) passed in 4.42s, .46 GiB anonymous. A dense quadratic calculation explicitly discards every direct sender with the same observation ID, builds the shared posterior competition with background, and computes individual routing contributions on two owners and two drawings each. Filled both receiver gates with nonzero test weights. Scores and adjoints for both routing policies agree to FP32 precision, including position, route hidden state, logit, scale and all sender/receiver parameters. Checked that the zero-gate initialization withholds gradients on position and sender weights on step one while training the gates. In a separate 128-position masked fixture, bisection on the constrained actions and explicit active-set derivatives reproduce the fitted .02 and .10 losses and gradients through softmax. Inactive, padded and unsupported targets receive no gradient. These independent CPU checks exercise the mathematical operations and autograd. They do not test the production GPU kernel implementations.

The name withheld refers to one update only. Centering removes the direct same-observation contribution, up to floating point reduction error. The inherited K1 messages and the measured-neighborhood features supplied to other observations can still depend on this ion. A K2 pair sharing both implicated sides contributes twice. Global pooling sends K1 and K2 information through separate gates. Topology pools those sources together but uses separate gates for same and opposite orientation. Thus the global vs topology comparison includes changes in gating, path multiplicity and routing. Erasure isolates the added channel in the fitted model. The sharper test of pure localization would preserve sender type and fan-in under the control.

### 2026-12-12 · 39451 and 39452 primary grades

39425 fit d667bb0d, 39441 sealed scores 249809a3 and e644a7ba. All frozen controls passed. Receipts `data/tmp/discovery_event_grade_20261212/withheld_ion/{receiver,historical}/grade.json` SHA256 2297c3e0ee34e29dcf7f1361f82a3f65457df4ae45c14bc095c30e183b65e340 and 6ae73c2c6be888363af361a7f5467aa28b02f8ae29414c7f9222b2df8b614324. 14.62 and 13.61 CPU-s, 2.97 and 2.45 GiB peak RSS, 1.18 and .98 GiB sampled anonymous. Thirteen contrasts with simultaneous family intervals within each endpoint.

| Reader | Supplied RR | Historical mixed | Supplied joint | Historical joint | Supplied NLL | Historical NLL |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | .741944 | .267572 | .778920 | .537477 | 1.1142 | 4.4337 |
| Global pooling | .746924 | .275040 | .783172 | .531614 | 1.0883 | 4.3347 |
| Topology | .744933 | .276239 | .780978 | .533036 | 1.1027 | 4.4566 |
| Erased | .737992 | .264388 | — | — | 1.1380 | 4.4053 |
| Sharp | .741945 | .274136 | .778814 | .530930 | 1.1192 | 4.5955 |
| Smooth | .744514 | .271686 | .781339 | .532016 | 1.1066 | 4.5925 |

Topology minus repeat +.002988 [+.000936,+.005040] and +.008666 [+.000909,+.016423]. Joint +.002058 [+.000175,+.003941] and −.004441 [−.014307,+.005426]. Topology beats its erased output +.00694 and +.01185, but the difference from global pooling is −.001991 [−.004318,+.000336] and +.001199 [−.010298,+.012696]. Global minus repeat +.004979 [+.002576,+.007382] on supplied. Sharp versus topology −.002987 [−.004905,−.001069], smooth −.000418 [−.001931,+.001094]. Sharp and smooth both have poorer NLL than topology. No measured advantage of the additional award pressure on top of the conditional likelihood.

Topology same-coverage AUC +.001342 [−.001147,+.003831] supplied and +.001170 [−.005776,+.008116] historical, well below forecast. Full K1 aliases −.001701 and −.003173. Supplied 300 first rescues vs 220 losses, 39 vs 46 on full aliases. Historical 11 vs one, four vs zero on full aliases. Joint historical five rescues vs 13 losses. On the 2,931 supplied unseen formulas topology gains .00019. Historical C2 natural products +.00947 without the public offset and −.00447 with it. C3 +.01143 and +.00330.

### 2026-12-12 · 39461 and 39462 repeated scores and matched assignment

Run `python -m scripts.discovery.withheld_grade ROLE GRADE_SHA256`. Script SHA 6c57fc5e. 11.24 and 9.09 CPU-s, peak RSS 2.88 and 2.41 GiB, sampled anonymous 1.03 and 1.00. First 512 objective rows .023s and .033s. All 16,850 supplied and 792 historical reached menus under each of four settings cost .627s and .045s respectively. Reissue of repeat compared with 39313–14 shows zero changed top-25 positions, truth comparisons or ranks, on both offsets and panels. Maximum supplied logit deviation .01246 (RMS .0000207), historical .00114 (.00000654). Below rank 25 three and two adjacent swaps on supplied transfer and joint, none historical.

| Matched acquisitions | Pairs | Assigned repeat → topology | Both correct repeat → topology | Physical increment alone repeat → topology | Topology minus erased |
|---|---:|---:|---:|---:|---:|
| Complete | 510 | .91176 → .91765 | .67843 → .67647 | .83235 → .84314 | .80294 |
| Complete full K1 aliases | 160 | .78125 → .78750 | .25625 → .26250 | .55312 → .60000 | .54063 |
| Complete distinct coverage | 270 | 1.000 → 1.000 | .97407 → .97037 | .99259 → .99259 | .96296 |
| Shared full K1 aliases | 367 | .76567 → .77384 | .29428 → .29700 | .54905 → .57493 | .51090 |

On complete full aliases, three assignments improved, two worsened, point change +.00625 vs forecast .012. Among 130 pairs without family reuse both policies achieved .78462. The fitted physical score alone subtracts the fixed transfer offset. The added channel alone subtracts the erased price with the same parameters. Use half credit on incremental assignment differences within .0001. The channel classifies clearly different products well. It is weak on the ambiguous subset. Assignment gains neither establish that the separate rankings improve nor identify whether a static bias causes the remaining errors. The acquisition scope has no GNPS or confirmed COCONUT/LOTUS complete match.

### 2026-12-12 · Conditional gradients on the frozen predictions

For a reached menu with cross-entropy gradient norm above 1e−8, count a comparable award when its logit-gradient norm is at least 1% of that norm. At the same topology probabilities on supplied formulas, 5,974/15,993 meet this threshold for sharp and 9,316 for smooth. Among correct first choices with non-negligible gradients 3,825/10,720 and 5,261/10,720 meet the threshold. On the 5,273 mistakes, 2,149 and 4,055. Sharp thus has the predicted small contribution on most correct decisions. Smoothing increased coverage by less than the predicted factor two. At the fitted sharp/smooth prices themselves, counts 5,960 and 9,230.

On fixed supplied scores, the sharp award has 99th percentile norm ratio 6.75, smooth 2.47. Aggregate ratios of sums of norms are .261 and .270. Median cosine among comparable gradients .964 for both. Negative cosine with ordinary likelihood gradients occurred on 16 vs 308 supplied menus and 15/481 vs 106/721 historical. All such conflicts were on mistakes. This measures direction of an extra gradient term at final exposed prices. It cannot establish that optimization follows the opposite direction, nor that any conflicts caused the training outcome. These results give no evidence about the private leaderboard.
