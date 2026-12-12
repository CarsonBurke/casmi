---
date: 2026-12-11
line: v34
arm: activations
status: completed
topics: architecture, neural-ranker, forward-model, eval-protocol
result: "261 close pairs, 36715 vs FoldA single −.02490 [−.05492,+.00558]. Fit-only attenuation +.00575 [−.00387,+.01581]. First attention values carried 61.7% of structural offset change vs 35.5% of response change."
---

## 2026-12-11: activations (v34)

### 2026-12-11 · Do hidden directions favor the same molecule across scans?

The [91,844-parameter reader](2026-12-11_v34_response.md) froze before judging. Its .81513 near single trailed the physical reader (.83429), no-edit (.83621) and [raw FoldA](2026-12-11_v33_physical-correction.md) (.84004). [Physical balance](2026-12-11_v33_response-balance.md) improved near single without static graph corrections. [Coverage](2026-12-11_v33_response-coverage.md) attributed the loss on uncapped physical terms mostly to repeated graph preference. Neither test identifies a particular computation inside 36715. Diagnose the fixed full network, preserving its training normalization and candidate order.

Read only the authenticated 16,850 internal pairs, frozen model receipt f4040f1b, direction tape 9ec33169, and its path, physical and edit input receipts. No Direct replay, reserved owners, deployment or new molecular data. Re-evaluate with normalized evidence rounded to BF16 as for the original inputs and CPU FP32 linear algebra. Check held order, component separation, graph reversal, independent scan behavior and reconstruction from pooled hidden states. Compare every held output against CUDA BF16 decisions and require at least .99 sign agreement overall and on near pairs before interpreting. Report differences explicitly. CPU interventions compare against the CPU baseline. The paired judge never contributes an acquisition or a label to a forward pass.

The pre-final hidden vector h in R^64 is the difference between the two activated branches per ion, scaled by the common learned gate and the original square-root count normalization, then summed. The frozen scalar logit is wᵀh. Use fit-only 1,199 close pairs for uncentered second moments C of (h_s+h_t)/2 and R of (h_s−h_t)/2. Use T=C+R+I·1e−5 tr(C+R)/64. Project w off the generalized directions with C/T greater than 1/2. Also apply continuous attenuation w−T⁻¹Cw with a complementary response-suppression control. No refit or held thresholds. Evaluate each projection with a single independent spectrum and the resulting fixed vector. Primary causal contrast is continuous attenuation minus CPU full on near single. Predict attenuation lowers average same-graph preference, with a .005–.025 gain and smaller absolute change in exchange.

At input z=[x, x−y, q], W_own and W_delta produce an odd weight W_own + 2 W_delta on the half difference. Replace W_delta by −W_own/2 on the chosen channels to erase their directional effect while retaining the common average. Test paths, edits, paths and edits together at half and full attenuation, physical, repeated global Forward terms, physical intensity terms, and the 18 linked path channels. Test neutral confidence and remove the graph difference in both attention output residuals and both feedforward residuals separately. Predict attenuating path and edit contrast reduces repeated choices more than removing reliability or exchange. Estimate early directional activation energy. Measure held single, both, exchange, repeated-choice rate, absolute offset versus response and gains/losses. Include the fit-near read as a check on generalization. Use 4,096 component-paired bootstrap draws and report uncertainty on the prespecified neural intervention against both CPU baseline and FoldA. Secondary interventions are mechanistic probes, not checkpoint selection.

CPU only via cpujob. Private synthetic controls 2 CPUs / 2G / 39s, ~3–10 CPU-s (.003 CPU-h) against torch import ~1.5 CPU-s and .38 GiB minimum, .7 GiB expected resident. Main pass 4 CPUs / 5G / 138s. One baseline through 3.24M padded graph-ion tokens plus ~3.1M tokens in the targeted near interventions, order 1.2 TFLOP, hashed evidence ~1.55 GB. Floor ~13 CPU-s for linear algebra and mandatory memory traffic, ~.65 GiB anonymous for runtime and streamed tensors. Estimate 30–125 CPU-s (.035 CPU-h), 1–1.8 GiB anonymous and ~3 GiB RSS with mappings. Output aggregate and fit-only projected head weights under data/tmp/v34_activations_20261211/. No GPU.

### 2026-12-11 · Synthetic checks

36970 passed four controls. The first-layer intervention is numerically equivalent to reducing only the selected oriented difference. Averaged residuals preserve graph reversal and independent observations. The projected hidden sum recovers the network output. In a known nonorthogonal mixing of two response coordinates and one repeated-preference coordinate the generalized solver recovered the designated subspace. Resident .39 GB, 3 s job under 2G. Actual input run as above.

### 2026-12-11 · 36989, frozen weights and hidden states

CPU replay from scripts.v34.activations_read agrees on 6,408/6,408 signs, including 522/522 near, with 36715. Mean absolute margin discrepancy .00911 overall and .01837 near, maximum .16259 overall. Hidden readout reconstruction within 7.63e−6. Results in data/tmp/v34_activations_20261211/report.json, SHA256 03cfb123a0ce8bc6539d9ce67959566500157938e950d39975969161870344b0. 62.23 process CPU-s / 61.08 measured inside the inference scope, .574 GiB anonymous and 2.12 GiB RSS peak. Mappings and file cache brought the scoped high water to 4.43 GiB. No GPU.

| Intervention | 1199 fit single | 261 held single | Strict both | Exchange | Repeat | RMS offset/response |
|---|---:|---:|---:|---:|---:|---:|
| Raw FoldA | .85613 | .84004 | .69732 | .90421 | .27969 | .23024 |
| Frozen full | .93432 | .81513 | .66667 | .88506 | .29119 | .30107 |
| Continuous head attenuation | .92890 | .82088 | .67816 | .88506 | .27969 | .28350 |
| Hard projection | .92765 | .82471 | .67433 | .88506 | .27969 | .29409 |
| Constant confidence | .93432 | .81513 | .66667 | .88506 | .29119 | .29330 |
| No directional attention residuals | .82131 | .80172 | .64368 | .85057 | .31034 | .25322 |
| No directional feedforward residuals | .93098 | .81130 | .65900 | .87739 | .29885 | .25885 |
| Half path + edit contrast | .92515 | .83046 | .68199 | .87356 | .29119 | .28951 |
| Zero path + edit contrast | .90096 | .82280 | .67433 | .88506 | .29119 | .28679 |
| Zero physical contrast | .59404 | .55843 | .24904 | .57088 | .61303 | 1.25017 |

Frozen minus raw held single −.02490 [−.05492,+.00558] by component bootstrap. 28 rescued, 41 damaged. 22 damaged while exchange remained correct. 25 both→repeat versus 17 repeat→both. Aggregate single loss decomposes into three additional repeated choices and five additional pairs wrong in both directions (10 vs 5), each costing two directions. A single tied direction in each arm earns half credit. Preference alone explains little of the net loss despite frequent damaged directions with correct exchange.

Primary attenuation minus CPU +.00575 [−.00387,+.01581], versus FoldA −.01916 [−.04849,+.01023]. Of 64 fit modes, 25 have C/T above half, yet together carry .56% of fitted readout energy. Confidence replacement changes zero held-near classifications. Removing oriented attention updates collapses mean response 9.31→.624 and removes most training advantage. The 110 structural directions on their own produce 46.5% of first-layer signed energy on fit and 48.8% on held relative to the complete signal. Contributions interfere. Removing path alone scores .80939, edit alone .82088, physical intensity .77682. Half attenuation of both structural groups gains 10 directions and loses 2, +.01533 [+.00264,+.02953], while losing three net exchanges. The repeated-choice count stays constant. Single on 126 one-end pairs rises .74008→.75992 vs raw .76389. These secondary intervals have no multiplicity correction. Fit and held can differ in difficulty. These signs are consistent with overfitting structural variation.

### 2026-12-11 · Follow-up prediction after 36989

On the same frozen 1,460 close pairs, isolate the route by which half attenuation changed answers. Use full directional removal as a sensitivity check. For the original and each attenuated forward pass capture the queries, keys and values in both exchange blocks. Replay the exact same scan and candidate order, varying three inputs independently between original and attenuated states. These are the local embedding entering the residual path, all attention routing (queries and keys), and all attention values. Override both layers with their recorded values, including originally computed states when later blocks see counterfactual residuals. Check identity reconstruction, graph swap, independent scans, and the exact sum of the three factorial Shapley contributions to margin changes. Report single/both/exchange, changes in pair offset and response and each route's share of those changes including interference. Predict the attention stream mediates over half of structural attenuation effects on the margin, with value content dominating routing. This exploratory test localizes the effect of one chosen intervention and cannot independently validate it. No training, transfer queries or held choice of weights.

Tests ~2–6 CPU-s (.0017 CPU-h), ~1.5 CPU-s and .38 GiB torch runtime floor, expect .6 GiB anonymous under 2 CPUs / 2G / 30s. Near-only inference with 15 arm-equivalent forwards on ~4.2M graph-ion tokens, ~.8 TFLOP and same authenticated source reads as above. Floor ~8 CPU-s plus runtime and streamed blocks (~.46 GiB anonymous). Estimate 23–71 CPU-s (.020 CPU-h), .75 GiB anonymous and ~2.3 GiB RSS, 4 CPUs / 5G / 90s via cpujob. Reuse prior output directory for aggregates, no GPU.

### 2026-12-11 · Follow-up fixture and table corrections

The hard projection repeat cell above should read .29502 (77/261), as in report.json at groups.near.hard.repeated. 37083 had three checks pass and one erroneous synthetic expectation at .42 GB resident. Both input pairs in that fixture induced repeated choices, for a zero change relative to ties, exactly as measured. Flip the designated synthetic first score of pair two to +.5 so its ground-truth change is the intended +.25. Repeat the same fixture budget. No real inputs read in these tests.

### 2026-12-11 · Activation patch test

37088 passed all four tests in 1.79 s, .43 GB resident peak. Identity, reversal, row isolation, clamping both attention blocks, cleanup on error, exact Shapley allocation and gathered indexing passed. Proceed to the preregistered scripts.v34.activations_patch pass.

### 2026-12-11 · 37095, clamping both exchange blocks

scripts.v34.activations_patch, 43.00 process CPU-s / 41.83 in scope, .648 GiB anonymous, 1.09 GiB peak RSS, 3.07 GiB high water including files. Gathering just the signed near scans cut RSS. data/tmp/v34_activations_20261211/patch.json SHA256 2e719f91e7a6ce47ef4458e78186e5244afee493716007cb5ba0dd2d6163c973. Verified prior signatures, all 522 archived signs, original and perturbed metrics. The factorial sum reproduces each margin change. Each signed share projects the route's Shapley contribution onto the total change and divides by total squared change. It allocates interference, can be negative and has no interpretation as variance explained by a fitted model.

| Half structural contrast in both blocks | Local embedding | Queries + keys | Values |
|---|---:|---:|---:|
| Share of change in margin, fit | .0114 | .2370 | .7516 |
| Share of change in margin, held | .0048 | .1490 | .8463 |
| Share of change in paired offset, held | .0047 | .1068 | .8885 |
| Share of change in paired response, held | .0049 | .2388 | .7563 |
| Held single with only this route changed | .81513 | .81705 | .83046 |
| Fit single with only this route changed | .93432 | .93265 | .92807 |

The value-only intervention reproduces the +10/−2 held direction counts at half contrast, with exchange .87739 vs .88506 full. Zero structural contrast in donor values gives +17/−11, single .82663, both .68582, exchange .88506, repeated .27586, fit .91555. Zeroing structural contrast everywhere gives .82280, .67433, .88506, .29119, fit .90096. Value content carries .8168 of that complete margin change, .8540 of the offset change and .7425 of the response change. The local residual alone changes zero held signs at either attenuation. Routing alone scores .82088 for zero structure with repeat .30268. The fixed attention scores carry structural information through value content. Second-block donor values themselves depend on the first block's use of routing and values.

### 2026-12-11 · Follow-up prediction on the propagation route

Recover the point at which structure enters attention. Apply the same half-contrast factorial at each block separately. For block 1, let the second recompute from the hybrid activations. For block 2, the earlier stack is free to follow the chosen embedding. The local factor therefore includes all activation paths preceding the intervened block. Compare shares of total margin, offset and response changes, fit and held single, both and exchange. Expect first-block value routing to matter more than queries and keys even with the second block free. A small contribution from the first block's value changes but high second-block value sensitivity would suggest the residual stream carries that effect into final attention. The two factorizations answer different questions and their effects must never be added. Same 1,460 internal near pairs, no retraining or additional data.

Use scripts.v34.activations_cascade, with one donor and two factorials, ~4.2M graph-ion tokens equivalent to 37095. Estimate 31–61 CPU-s (.017 CPU-h, floor ~8 CPU-s), .75 GiB anonymous (~.46 GiB floor), ~1.2 GiB peak RSS. CPUjob 4 CPUs / 5G / 70s. Synthetic fixture under 2 CPUs / 2G / 30s, ~2–6 CPU-s with ~1.5 CPU-s floor, .55 GiB anonymous over .38 GiB runtime. No GPU.

### 2026-12-11 · Per-block test

37146 passed in 1.52 s, peak .43 GB resident. Independent hook confirmed natural second-layer recomputation, a separate final-block swap and graph reversal under scan isolation. Proceed with the above budget.

### 2026-12-11 · 37147, signal propagation and failure locus

data/tmp/v34_activations_20261211/cascade.json SHA256 00d0416d1b9dfd0c5c11553f74e01181bc7e18d78bb868dcad2f9ed883220443. 35.03 process CPU-s, 33.83 inside the scope, .587 GiB anonymous peak and 1.06 GiB RSS peak, 3.20 GiB high water including files. The 522 signed CPU endpoints match 36715 and the full and half-contrast metric endpoints reproduce 36989.

| Independent decomposition | Local route including earlier blocks | Queries + keys | Values |
|---|---:|---:|---:|
| First block, fit offset change | .1936 | .3885 | .4179 |
| First block, fit response change | .1617 | .4604 | .3780 |
| First block, held offset change | .1015 | .2812 | .6174 |
| First block, held response change | .1204 | .5245 | .3551 |
| Second block, held offset change | .2099 | .0588 | .7313 |
| Second block, held response change | .1692 | .1556 | .6752 |

With the second block recomputing normally, changing first-block values alone improves 7 decisions and harms 1 on held, while improving 5 and harming 12 on fit. Held single/both/repeat/exchange become .82663/.68199/.28352/.87739. Changing just the first block's queries and keys improves 6 decisions and harms 2, with .82280/.66667/.30651/.86973. That is a worse trade against repeated choices and exchange on this sample. A change confined to final-block values gives +8/−2 held and +10/−21 fit. Final-block routing alone gives +2/−2 held.

Failure locus for the frozen [paired spectrum response](../ideas/paired-spectrum-response.md) implementation. Training rewards strong structural contrasts more than this internal held set does. In the first attention block, passing directional structural information as value content disproportionately shifts the shared preference for one graph across scans. Its contribution to conditional response changes is smaller. Attention routing also communicates structural information and has the larger share of conditional response changes there. These are interventions on activations, evaluated at a single set of weights and at attenuation levels motivated by the earlier read. They do not identify a unique cause of a training generalization gap. Changing a value vector can also change the representation of a physical input through nonlinear mixing. Neither lower offset nor higher single alone implies better assignment.

Next controlled implementation of the paired reader should keep graph information in query and key vectors while giving first-block values directional physical evidence and symmetric structural summaries. A raw FoldA skip with an initially zero residual would make displacement of strong predictions explicit. Test that design against full, raw and physical-only without adapting weights to this panel. The current patches stay diagnostic. There is no deployment or external score claim.
