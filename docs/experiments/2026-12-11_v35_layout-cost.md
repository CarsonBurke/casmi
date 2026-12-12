---
date: 2026-12-11
line: v35
arm: layout-cost
status: completed
result: "Direct 845 requires 705 blocks vs 700 floor. Width bins cut padded atom attention 1.67×. V8 visible 199,999/200,000 graph-eligible, 303.71M fragments and 6.786B edge-ions. CPU workload only."
topics: speed, forward-model, kaggle-serving, shortlist
code: scripts/v35/layout_cost.py
scratch: data/tmp/v35_layout_cost_20261211/
---

## 2026-12-11 · End-to-end physical layout cost

[36947](2026-12-11_v34_slate-physics.md) used 49.26 s for the 73,358 missing keys on a historically zero-domain subset, graph-first chunks with at most 511 instances and 131,071 expanded fragments. [37038](2026-12-11_v34_slate-physics.md) used the corrected domain on the affected 30,192. [The isolated reader](2026-12-11_v34_raw-reader.md) also groups complete owners in 16,384-key blocks. [Earlier visible release inventory](2026-12-11_discovery_release-features.md) reports a v13 stub, v8 top-500 support and an older 40-owner rehearsal. Determine which real visible structures and scans can be bound without any grades, outcomes, winners or private data. Compare structural counts on [complete 845](2026-12-11_v34_slate-inputs.md), available visible and the internal development component-zero [acquisition cells](2026-12-11_v34_nomination-hold.md). Only the published dimensions and evidence assignment, no truth or score filters. Never infer production availability from matching quantities.

### 2026-12-11 · Inventory and prediction

Read only the schema of the pinned visible release archive and test, and counts of available graph records. A non-comparable release will be called out explicitly. Estimate .5–4 CPU-s / .6 GiB RSS versus imports plus indexed distinct drawing reads ~.35 CPU-s/.2 GiB, two CPUs/2G/23s via cpujob. No CUDA. Do not derive new chemistry on unverified or irrelevant inputs. Retain only aggregate information. Predict higher scan multiplicity in visible than 845. Expect the zero-domain legacy release to be substantially wider than Direct. The 6,408-scan local cells are a separate width regime.

### 2026-12-11 · Registered source and measurement

37245 read only qid/SMILES and schemas. The v8 Stage A output covers 400 owners × 500 retained positions (191,275 distinct drawings, 154,396 currently cached). No authenticated V34 serving slate found for the visible set. Use every visible acquisition through the packed reader and measure peak/pair scaling at full historical width. Separately use a deterministic, score-blind 41-key subset per owner of that archive, ascending SHA-256 of qid and key. This is an equal-width structural stress, not a historical selection replay. Resolve only selected missing graphs through the shared cache. Test qid numbering follows sorted IDs via casmi.data.test_set. Legacy archive contents may be biased even without grades. The corrected 845 projection remains the deployment reference. Use the internally held 6,408 scans from the open paired study only. No private reserve. CPU 1.37s / 1.27 GiB process RSS (.27 GB anon) from sparse maps on 37245.

Compare current graph-first chunks in complete-owner 16,384-key outer calls to an inner planner that preserves each repeated drawing up to mandatory splits, groups similar atom row widths and repetition counts, respects 131,071 fragment-pair and 511 instance caps, supports inverse scatter and uses the pinned instance planner unchanged. Count exact shape capacities and host transfer layouts. Separately balance two workers by scan × structure fragment mass, comparing equal count to descending indivisible owner assignment. Expose wall-time sensitivity to shape effects, no timing claims from occupancy alone. Predict <10% reduction in block count from changing the inner layout, and larger improvements possible on padded atom attention and worker skew. Check against 36947 (unreused keys) and 37038 (changed instruments). Archive reuse never applies to fresh deployment estimates. Include all tails, singleton and empty-ion groups. Compare peak readout projection and every unordered comparison analytically. No GPU.

Visible acquisition and cached graph projection under 3 CPUs / 4G / 62s. From 36862, expect 2–4k missing structures, 6–24 CPU-s / 1.6 GiB process RSS vs one visible archive pass and ~3k mandatory graph cache creations, 4 CPU-s/.7 GiB minimum. Full census 2 CPUs / 4G / 95s expected 12–48 CPU-s and 2.6 GiB RSS, analytic minimum one sparse offsets pass, shape arithmetic, archive checks and imports ~5 CPU-s and .9 GiB. Fixtures 1 CPU / 2G / 25s, .3 GiB minimum Python and pytest, expect 1–6 CPU-s / .7 GiB RSS.

### 2026-12-11 · Archive binding

37279 resolved the ordered 16,400-key subset cbb082a6…, 16,331 distinct drawings all status zero, 3,030 shared cache additions, 3.74 scope CPU-s / 1.31 GiB process RSS and .21 GB anon. 37309 stopped before census, .44 GB anon. The reader now delegates post-Forward scoring to serving.py. Restrict source comparisons to the exact pinned pack, ServeSpectraPacker, physical grid and fragment planning kernels, parser, and layout module. Rerun unchanged budgets and design.

### 2026-12-11 · Initial workload and refinement

37348 produced [report.json](../../data/tmp/v35_layout_cost_20261211/report.json) SHA-256 23d95923a134f7c986b3b6c332e26087e1519d7a0f6da47873fa7377789ea176. Scope 4.84 CPU-s, .68 GiB anonymous and 1.85 GiB process RSS. Both prior GPU jobs reproduced exact counts of instances, expanded and gathered fragments and blocks, with no model scoring. All 1,213 visible scans and all 2,053 development scans were used.

| Full support | Scans | Instances | Expanded fragments | Selected ion rows | Edges | Edge × ion rows | Flat host return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 845 Direct | 2,053 | 84,107 | 91,215,309 | 3,245,385 | 1,681,201 | 64,862,628 | 209.05 MB |
| 400 visible, 41 from v8 | 1,213 | 49,733 | 24,955,108 | 2,230,113 | 994,660 | 44,602,260 | 143.52 MB |
| Local cells | 6,408 | 29,448 | 14,052,034 | 1,333,790 | 111,516 | 5,195,851 | 85.83 MB |
| 400 visible, width 500 | 1,213 | 606,500 | unmeasured | 27,196,500 | 151,321,750 | 6,785,526,750 | 1,750.28 MB |

Each scan compares w(w−1)/2 pairs in V34, each scored key carries 16 float32 features per selected ion plus four globals. The table's last row measures the geometric requirement for all v8 slots if retained without graph deduplication. Only sampled structures were checked against the graph cache. The 500 to 41 ratio is 12.20× flat and 152.13× by edge count, independent of selected peaks. Expanding both columns for every edge simultaneously would consume 873 GB, while the actual V34 reader streams comparisons from the flat arrays. V35 heads need the flat evidence alone. No CUDA, judges, model scoring or private reads.

Median / 99th percentile / max expanded fragment pairs per Direct owner were 61,926 / 782,841 / 1,301,070. The nine largest owners account for 9.7%. Visible 41 had 59,937 / 179,436 / 221,440 with the largest four accounting for 3.1%. Local acquisition cells had 1,356 / 11,310 / 13,096. Local cells have much smaller per-query widths and 2,998 of 6,408 are multiway. The observed 2,068 status-one graphs in Direct use the reader's base graph store, no extra cuts. Different cache construction or a different roster can change all these rates.

Current inner batches 705 / 192 / 108 vs floors 700 / 192 / 108 respectively. Pinned block or expanded fragment rates from 36947 and 37038 imply roughly 51–55 s Direct or 14–15 s visible-41 on the local accelerator, as a proportional sensitivity only. Even the same data may run differently with different graph sharing or CPU work. These extrapolations exclude loading, preparation, candidate generation, pooling and the effects of hardware or contention.

Preserving graph runs, grouping by maximum atom token width and sorting by repetitions cut Direct padded attention cells 1.45× and padded fragment × token cells 1.36×, host-to-device bytes 1.12×. However, block count rose 705→722 and visible observation edge capacity rose 21.5%. Two-worker fragment balance alone only lowered Direct max batches 357→353 and left visible at 97. In local cells it reduced max blocks 62→54 while raising max per-worker gathered fragments 2.15M→3.10M. The reason is that each cell's scans reuse the same drawings, so splitting them duplicates graph work. The experiment's worker comparison is a two-way planning scenario, not an observed two-card release.

Predict better results grouping owners linked by a common graph before worker balancing and before the 16,384-instance outer split, splitting large components at owner boundaries. Test exact owner restoration, no lost rows, and isolate token widths only, allowing normal chunk splits, alongside coalescing. Expect local maximum gathered fragments below 1.8M per worker and Direct token-cell reduction retained with ≤2% extra chunks. Use the same sources and no learned cost weights. New [planner](../../scripts/v35/layout_cost_plan.py) via cpujob, two CPUs / 3G / 45s, expect 4–10 CPU-s and 1.9 GiB process RSS, .8 GiB anonymous vs source checks and sparse shape planning 3 CPU-s, .7 GiB anonymous. Include these fixtures in previously declared tests. No GPU runs.

### 2026-12-11 · Component and width planning

37390 produced [plan.json](../../data/tmp/v35_layout_cost_20261211/plan.json) SHA-256 99e51b0a8844f10e112e603859e65e3a520f1594b3389aa5d37d701466d983b8. 4.71 CPU-s, 1.85 GiB process RSS, .69 GiB scope anonymous. 37406 passed 15 synthetic cases in .23 test seconds with .01 GB sampled anonymous. Coverage includes exact reader outer limits, label-free subsampling, empty selected peaks, maximum and singleton widths, transitive sharing, exceptional oversize components, strict coverage and inverse restoration.

* Stable token-width bins before the existing graph-major sort were more effective than the first inner planner on Direct. 705 blocks unchanged. Padded attention cells 245.83M→147.32M (1.67×), padded fragment × token cells 4.90B→3.62B (1.36×), padded matching edges 244.20M→241.64M. Host bytes rose .83%. All visible-41 geometry stayed identical. Width grouping alone shows little benefit on local cells.
* Grouping connected owner–graph components before two-worker balancing, then sorting by width, cut the local maximum assigned fragments 8.00M→7.03M (1.14×), gathered 2.15M→1.57M (1.37×), padded fragment × token cells 175.11M→126.88M (1.38×) and host transfer 145.75→112.25 MB (1.30×). Max blocks 62→54. Against that same two-worker reference, changing only the outer assignment achieved 54 blocks, 1.57M gathered and 113.97 MB max transfer per worker. Connected graph sharing is the principal opportunity here.
* The connected split plus width bins on Direct two-way gave 353 vs 357 max blocks, 1.64× fewer padded attention cells and 1.35× fewer fragment × token cells. Visible-41 changed from 97 to 96 max batches, with other dimensions within one percent. Component dispatch itself took 2.5–5.4 ms for the two-worker plans.

These are counts of work, not elapsed gains. Stable sorting uses max(6, bit_length(natoms+1)) then original graph ID then scan. Integration needs inverse scatter to the original graph-major order before restore, and numerical parity on the targeted precision. The serving implementation remains unchanged. No projected V34 leaderboard gain from any layout.

### 2026-12-11 · Confirm the actual visible 500-wide roster

The score-blind 41 subset made a full-width check inexpensive. 37279 resolved 3,030 entries in 3.74 CPU-s including startup and sparse cache maps, with 500 fragments per drawing typical. Resolve remaining visible graph cache gaps once from [the same frozen v8 archive](2026-12-11_discovery_release-features.md) and check all exact rows at the original width, including any unsupported statuses. This removes the no-dedup and assumed-scoreability qualifiers from the last row if every drawing passes. [Full roster workload](../../scripts/v35/layout_cost_visible.py) uses no rank columns, no winner data and the same packed observations. Compare the true width to the 41 subset, predict 280–345M fragment pairs, under 1% status-one, ≤3% packing gain by block count on a two-worker split. No model scoring or GPU.

Cache fill 3 CPUs / 5G / 89s, estimate 23–50 CPU-s (.014 CPU-h), 2.7 GiB process RSS and 1.3 GiB anonymous, vs ~16 CPU-s/.7 GiB for sparse reads, graph record creation and offsets alone. Estimate under 1 GiB shared graph cache extension. Shape analysis 2 CPUs / 5G / 58s, floor ~4 CPU-s and .8 GiB anonymous for reading geometry and one pass of planning, forecast 6–20 CPU-s and 3 GiB RSS. Rerun fixtures with new validation checks on the earlier 1 CPU / 2G / 25s budget.

### 2026-12-11 · Unsupported drawing

37431 filled 33,849 remaining records through the shared store, 16.74 CPU-s and 2.26 GiB process RSS, .59 GiB anonymous, 4.75 GiB including mapped cache. 37432 passed 17 fixtures. Of 200,000 slots, 199,999 have status zero and one status two. This invalidates the assumption that the unchanged 500-slot roster can be fed through the reader unconditionally. Inspect only the failed drawing's source spelling, key, graph status and any matching spelling with the same key in the historical roster. Use one CPU / 4G / 29s, expected 1–4 CPU-s and 1.8 GiB RSS vs index and imports ~1 CPU-s/.2 GiB anonymous. Continue with exact full support only if a trustworthy exact alternative is proven. Otherwise report separate geometry on all scoreable slots including the affected owner, disclose every omission and keep the complete archive denominator.

### 2026-12-11 · Exact occupied position

37436 identified qid 127, key MNRVSHWKBBPHRD with a Br=C substructure, cache graph 99755527 status NONE with zero atoms, MolStore 14264521 status two and no other spelling with that key among the visible releases inspected. 1.15 process CPU-s / 1.23 GiB RSS, .22 GiB scope anonymous. Do not infer a unique parse failure mechanism from that cache flag. Keep this position in the ordered slot axis, mark its physical feature unavailable on all of its owner's scans, and authenticate its identity explicitly. Reconcile every workload dimension against 500 minus 499 on the affected scans only. This measures a policy for absent physical features. It does not change the strict raw reader. Same registered budget.

### 2026-12-11 · Full visible workload and decision

37444 passed all 18 [fixtures](../../tests/test_v35_layout_cost.py), .23 s pytest body, .01 GB sampled resident. 37445 measured the [actual roster](../../data/tmp/v35_layout_cost_20261211/full.json) SHA-256 bd9a9fcff42dd67126622f2b42dc541d2eece622ec4170de49fca5d7fc5f65bd. 5.25 scope CPU-s, 1.87 GiB peak process RSS, .66 GiB anonymous. Nominal requirements differ only by the unsupported drawing on two accepted acquisitions, comprising 32 selected ions, 998 edges and 15,968 edge-ion positions.

| Available physical work | V8 visible full | Relative to width-41 sample |
| --- | ---: | ---: |
| Owner acquisition × graph keys | 606,498 | 12.20× |
| Expanded fragments | 303,708,411 | 12.17× |
| Selected ion rows | 27,196,468 | 12.20× |
| Complete unordered edges | 151,320,752 | 152.13× |
| Edge × ion positions | 6,785,510,782 | 152.13× |
| Flat return | 1,750.28 MB | 12.20× |
| Padded host input | 5,874.50 MB | 11.46× |

All 400 visible owners and 1,213 acquisitions are represented. 191,274 distinct drawings are eligible out of 191,275. Median, 99th percentile and max per-owner expanded fragments are 730,040, 2,152,576 and 2,716,984. The full historical workloads require 2,344 batches vs 2,340 floor on the frozen planner, ~168–184 local accelerator scoring seconds using the two earlier per-batch references alone. No assertion about T4 throughput or eligible runtime without the abstention policy. The two-way component and width plan gives maximum worker batches 1,173→1,172, H2D 2,947→2,887 MB and gathered fragments 50.83M→49.56M. It increases padded matching edges by 1.37%.

At this width, preserving complete competition with a [linear-in-candidates ion head](2026-12-11_v35_choices.md) avoids the 152× edge growth. Physical evidence still needs the 12× workload. Unit-count reductions within the pinned batch caps have little scope for fresh visible 400. For Direct the most promising low-level intervention is stable width binning. Keep connected-cell scheduling for repacking heavily reused local comparisons. Reassess that recommendation only with actual target-device score parity and measured end-to-end timings. This record establishes no leaderboard prediction, rank improvement or submission gate.

[Inputs](../../scripts/v35/layout_cost_inputs.py) read only historical release structure columns and accepted acquisitions, signed development axes and the local component-zero acquisition design. The only durable additions are shared MolStore and drawing-cache records through the normal append path. The three aggregate JSON files above are experiment scratch. No candidate cache, answer, fitted parameter, score or owner-level export was written.
