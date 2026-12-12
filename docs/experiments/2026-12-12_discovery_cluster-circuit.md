---
date: 2026-12-12
line: discovery
arm: cluster-circuit
status: planned
result: unknown
topics: architecture, forward-model, neural-ranker
code: src/casmi/inverse/cluster_oracle.py
---

## 2026-12-12: cluster-circuit (discovery)

[42047](2026-12-12_discovery_fragment-transfer.md) learns directed hydrogen shifts and improves detector likelihood, but severing an edge in an arbitrary spanning tree is particularly implausible if the original alternate path survives. [42062](2026-12-12_discovery_fragment-posterior.md) raw generator .84986 on supplied 15-way internal menus. Records search treewidth and ring closure percolation found no exact cyclic law. Test [cluster circuit](../ideas/cluster-circuit.md).

Sum over all possible marked connected charged components. Each edge with two unmarked vertices is irrelevant. With one marked vertex multiply the probability of closure by the directed hydrogen transfer characteristic into that marked endpoint. Both marked can either be joined with probability p or unjoined with weight 1−p. In either case there is no net transfer inside one component. Combine these factors in a small separator elimination order retaining the partition of marked vertices by connectivity. Reject a component vanishing from the separator unless it is the sole marked component. In that case collect the closed charge derivative once, with everyone else outside. Empty assignment has weight one. Marked atom weight is its phase times (1+t*q), where t²=0. Product differentiation selects a single charge site.

CPU independent oracle tiny cycles plus tree and gradient tests 3G 2 CPUs 38s .003 CPU-h .9 GiB RSS vs framework .55, GPU none. CPU graph mapping separate [order](2026-12-12_discovery_cluster-order.md). Predict >95% induced width ≤3, cyclic normalizer exact at zero, FP32 transform close to 1e−4 on fixtures, synthetic VJPs within .0005. Benchmark instruction counts and memory before choosing evaluation strategy. Forecast full law on same data will reduce mean detector NLL by .02 and add .003 within natural isomers over 42041. Require controls for changed train and test paths. All panels exposed, no protected roles.

### 2026-12-12 · Circuit compilation

Emit a sequence of dual complex operations. Atom, oriented cut, retained edge, closed edge, multiply, sum. A flag adds a finalized charge term. Eliminate all terms that cannot reach an output. Compare C++ schedule on CPU via differentiable replay versus exhaustive edge configurations, including gradients, internal ring cuts, alternate orders and overlapping cycles. Compile cached library into data/tmp/discovery_cluster_circuit_20261212, cpujob 3G 2 CPUs 43s .004 CPU-h prediction .9 GiB RSS vs ~1 CPU-s C++ build, .55 GiB CPU framework. Profile on ≤4096 actual schedules preserving results for production. Predict <400 instructions per 30 atoms for width two, >90% products and sums have dual operands or directly read a bond probability. Include peak live message count and extreme sizes before choosing GPU layout. CPUjob 3G 2 CPUs 46s .004 CPU-h 1 GiB RSS vs ~2s imports, O(100k atoms × 5² state pairs).

42066 eight exhaustive tests passed. 42068 eight compiled-oracle comparisons passed in 2.09s. Add an explicit register allocator and dense product operand tape. Replay every live operand, slot and first-adjoint flag on two consecutive molecules. Same CPU test budget including C++ build.

42075 nine fixtures pass. 42076 first 4096 FIT graphs .196s, 97,639 vertices, 1,428,259 instructions, 899,935 saved product operands, median 345 instructions, 27 live registers and 217 saved per drawing. Max 73 slots and 702 saved. [42074](2026-12-12_discovery_cluster-order.md) 65960 FIT all width≤3. Four exposed panel drawings exceed 3, including one width 13. Preserve every owner and query. Freeze the entire original ranking for an owner containing a drawing with induced width over three. This changes four of the exposed comparisons at most (one each history, prospective, H1 and NP500). Explicitly mark these exceptions in the receipt and mask at issuance. The GPU path is the same for the other 121875. No exceptions in W1 or FIT.
Build remaining circuits using 1 CPU 3G 39s .003 CPU-h .45 GiB RSS vs 6.2 CPU-s on 42076 throughput. Keep profile bytes. GPU value and VJP test 4G 2 CPUs 5 GiB device 53s .004 CPU-h 13 GPU-s 1.9 GiB RSS vs 42039. Include arbitrary orientations, parallel bonds, opposite exchanges, nonaligned tiles, edge gradient signs, graph mixtures and zeros.

42081 compiled FIT (max 125 live) and history (200), stopped in prospective block 12288. Bit-packed schedule exceeded the 256-register limit. The printed maximum in the exception includes uninitialized rows. Revise the traversal, keep elimination steps contiguous to limit sharing across outputs. Compare first 4096 and all completed blocks before replacing. Supersede temporary candidate schedules in place only once the replacement is verified. Same CPU profile and fit budgets, 3G one CPU 45s each, ~.003 CPU-h .45 GiB RSS vs 42081 .07 GiB.

42085 preserves creation order within each elimination and emits edge constants at first use. First 4096 median registers 27→14 with identical operation counts. All programs now fit 63 registers, ≤1488 saved dual operands. Sole 4 exceptions as declared. Nine fixture tests pass, compiler 5.98 CPU-s .10 GiB RSS .07 anon. [Signed tables](../../data/tmp/discovery_cluster_circuit_20261212/scheduled/release.json) 45df6ea1ffa421aabe99dc5f02e241870345a19683b7628e0138d6514a382891. 42090 four CUDA tests 2.36s pass, including parallel, complete, isolated and 2050 frequencies. Profile with 6G host 2 CPUs 17 GiB device 118s .013 CPU-h 30 GPU-s 3.4 GiB RSS vs setup 6s and 12+ steps of 256 owners with ~220×16×2050×3 bytes tape writes per owner plus product reads, ~75GB total. CUDA interpreter with one warp per 32 frequencies, five training classes sized by vertex, tape and slot bounds. Preserve 42041 parameters at input, optimizer, acquisition sampling and validation, change graph law and corresponding bucket order.

42093 14 updates incl 5 classes and capture 2.27s, 5.63s incl setup, 10.18 process CPU-s 3.07 GiB RSS 2.19 anon 10.47 device reserved. L24/32 11.91/13.97 ms for 151/83 batches. Total 61952×32×3×2050×16×~220 = 43 TB saved and 2×167 such operands read; ~107 TB tape traffic before L2 reuse, ~60s at nominal peak bandwidth. Expect 100s updates from profiled throughput plus validation and setup. 5G host 2 CPUs 14 GiB device 213s .035 CPU-h ~114 GPU-s 3.2 GiB RSS. Deleted 266360762 B superseded blocks after comparing every operation count and graph count with 42085.

### 2026-12-12 · Counterfactuals

For each of 55,919 positions with scans integrate all actual acquisition log scores. Four-way crossing of fitted parameters (42041 or cluster) with integration path (mean of four tree probabilities, or exact cycles). Reuse authenticated 42044 scores when both are original. Order fine, nominal, joint, exact with transfer disabled at inference, exact with tree weights, trees with cluster weights, trees with original weights. Three new exact laws and four trees per acquisition, coefficient .25×8 as 42044. Report all panels, freeze complete affected queries. Predict W1 +.001 and prospective +.004 with new fit. Cost 5G host 6 GiB device 2 CPUs 122s .016 CPU-h 38 GPU-s 2.8 GiB RSS vs 42044 setup ~6s plus ~200k acquisitions × 3× ~15μs + tree views, per-candidate graph reuse. Profile first 128 per shape 5G 6 GiB device 2 CPUs 61s .007 CPU-h ~13 GPU-s 2.8 GiB RSS vs 42043 setup and 42061. Grade as 42047 5G 2 CPUs 54s .004 CPU-h 2.55 GiB RSS.

### 2026-12-12 · 42097, 42109 and isolated validation

42097 selected epoch 32, 5.634747 held NLL vs 42041 5.75979, 170.50s, process 174.52 CPU-s 2.99 GiB RSS 2.14 anon. 42109 profile passed. Hold additive tests while isolating 41400 collapse. Validate raw detector on the identical 4008 held FIT owners of 42050, forced head 15. Predict +.010 RR over tree .84986. Reuse all previously compiled ordered topologies in 42085 and assign every unseen topology a new contiguous slot. CPUjob 3G 1 CPU 38s .003 CPU-h .35 GiB RSS vs ~3 CPU-s actual schedule generation plus 250k signature matches and 80 MB resident indices. Forecast GPU 18s 7 GiB device, 5G host 2 CPUs 62s .007 CPU-h 3 GiB RSS vs ~6s 42109 setup + 240k acquisitions ×3 integrations. No inference about LB.

42187 reused 8100 plus 2776 repeated unsigned entries. 49244 new topologies, 3.62 CPU-s, .15 GiB RSS. 42198 stopped before prediction with wrong int64 range indices. Use checked int32 ranges as required in the CUDA contract. Same cost forecast, 4G cap vs 1.5 anon observed through loading.

42207 archived paired likelihoods. Held validation read only, 4G 2 CPUs 45s .003 CPU-h 2.2 GiB RSS vs imports plus validation arrays and FIT labels, .95 GiB anon expected.

### 2026-12-12 · 42207/42212 direct detector

On 4008 held FIT validation queries paired top-15, canonical ties .866061 vs tree .848872 (+.01719 family SE .00368), natural 3531 .866767 vs .853693 (+.01307 SE .00386), forced 477 .860834 vs .813189 (+.04765 SE .01102). Stable tie read .866196 vs .849858. Control reads stored half precision tree values, treatment FP32. 42207 12.27 CPU-s scoped 2.94 GiB process RSS, 1.74 anon 1.88 device. 42212 7.39 process CPU-s 1.46 GiB RSS .57 anon. No evidence yet for deployment. With the frozen counterfactual issuance above, evaluate standalone ranking conditional on eligible answers in actual prefix, expect W1 +.005 over raw tree conditional and still below v13. Hold .25 tests.
