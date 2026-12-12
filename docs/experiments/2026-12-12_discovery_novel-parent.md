---
date: 2026-12-12
line: discovery
arm: novel-parent
status: running
result: unknown
topics: generation, writer, c3-absent-truth, formula-adduct, analogs, np-chemistry, dev-panels
code: src/casmi/inverse/local_transduction.py, src/casmi/inverse/local_parent.py, scripts/discovery/novel_parent*.py
scratch: data/tmp/discovery_novel_parent_20261212/
---

## 2026-12-12: novel-parent (discovery)

Does a measured precursor plus parent graph resolve absent formulas and missing NP connectivities? Records search for absent formula, cross-formula, template shifts and NP parents found [guarded formula failures](2026-11-25_c3-iterate_formula-failures.md), [cross-formula graph completion](2026-12-04_specworld_graph-completion-v2.md), [39020](2026-12-12_discovery_rel-raw-completion.md), [39087](2026-12-12_discovery_rel-raw-ceiling.md), [39128](2026-12-12_discovery_novel-witness.md). Aggregate support drove this proposal. No reverse witnesses, target compositions, family assignments or responses enter generation. These panels are exposed diagnostics only.

Use raw observed projections and signed Structure queries from 38865. Select each usable measured charge and carrier, invert each transducer mass difference, and gather all eligible curated parent groups (COCONUT, LOTUS or literature, radical-free representatives under the signed masks). Compute evidence using all precursor observations on the **written** composition even if it has no catalogue rows. Rank candidate parent graphs with the same Structure model, beam over grounded local moves and rank unique written graphs with Structure. Add a separate spectral-donor comparison if the evidence API and physical masks are verified. Commit proposals for both raw panels before comparing against the original 39020 control. Keep 845 historical and 1,438 prospective rows including unsupported observed carriers in all-control reads. Report conditional writer support for 238 masked and 89 natural and overlap with earlier actions. No reserve, test or competition answers. No conclusion on cross-family transfer.

Prediction 62/97 masked NP and 9/89 naturally unindexed reached by raw generation, 48 and 7 new over 39020. The attainable subset on actual measured acquisitions will be lower than 39128, especially when recorded adducts or charged structures imply an unknown neutral molecular mass. I expect .12–.23 writer-only RR@25 on masked NP and .015–.040 on natural, with the integrated change driven by displacement of catalogue members. Report inference treatment separately from any later post-grade oracle.

Physical route and work census via cpujob 2 CPUs, 5G, 72s. Forecast .010 CPU-h and 2.8 GiB RSS, 1.6 GiB anonymous vs .003 CPU-h, .75 GiB anonymous for signed observation and mass index reads, interval enumeration, measurement pooling and counts. Tests cpujob 1 CPU 3G 48s, .005 CPU-h, .95 GiB RSS vs .002 CPU-h and .5 GiB imports. No GPU until parent volume is known. Record projection, pricing and export costs before issuance.

### 2026-12-12 · 39171, 39174 route issue

39171 passed sixteen graph and precursor fixtures (10.97s, .57 GiB anonymous). 39174 [issue](../../data/tmp/discovery_novel_parent_20261212/issue.json) 03014ac902e5a2f330d029dee24ae891038a184a42d4b8aaa684d16ae7dc8a65. 24.48 CPU-s, 1.54 GiB RSS and .82 GiB sampled anonymous. Retained up to 128 target compositions by measured precursor evidence over all physical channels. Each compatible parent and edit delta leading to those targets is eligible. 845/845 history and 1,423/1,438 prospective owners have opportunities, including missing-formula hypotheses. The full parents are 3,961,764 and 3,961,865 representatives, respectively. Joint raw inputs require 26,869,407 and 53,898,904 parent offers (median 30,968 and 37,974.5) on 3,081,716 and 3,280,736 unique representatives. Tier count differs from 39020, since the formula exists after writing.

Read compressed observed_bank once by its signed logical addressing, project only distinct selected rows and create a transient stream. [38720](2026-12-12_discovery_observed-issue.md) measured .8 µs per representative decode on large intervals. CPUjob 4 CPUs, 4 GiB, 81s, .027 CPU-h predicted vs .018 CPU-h for ~90M mandatory decodes and checksums. RSS 2.4 GiB and anonymous 1.4 GiB vs .85 GiB minimum for imports and 4 workers on 8,192 × 1,152 bytes. Retire the transient stream after parent prices are committed. Fixture on span addressing via CPUjob 1 CPU 3 GiB 33s, .002 CPU-h and .85 GiB RSS vs imports and single JIT .001 CPU-h, .55 GiB.

### 2026-12-12 · 39190 and 39204

39190 [bits](../../data/tmp/discovery_novel_parent_20261212/bits.json) 60a517ecebe9256abb4fcaeb973eba890796bac1b795ffa2df2704aec944e881. 3,487,778 requested physical representatives shared across roles, through 11,040 signed compressed blocks. 96.53 CPU-s, 1.39 GiB RSS and .93 GiB sampled anonymous. 39204 passed six masked addressing and partial final block fixtures in 4.52s, .51 GiB anonymous.

Parent GPU stage via priority 2 mlq and gpuscope with 2 CPUs, 4 GiB host, 6 GiB VRAM and 42s cap. Price exactly 80,768,311 requested parent incidences, using Structure on the 3,487,778 distinct inputs only. A counting sort groups incidences into shared physical tiles, removes inactive query rows and compiles compact placement maps. Check pointwise score parity against individual representations across tiles. Include authentication in cost. Based on 38941 and 38720, forecast 15–22 GPU-s, .006 CPU-h, 2.9 GiB RSS, 2.0 GiB anonymous, 4.1 GiB reserved vs ~1 s ideal 95 TFLOP graph projection, mandatory checkpoint and 4 GB stream read ~4 s, .002 CPU-h for schema checks and positions, 1.2 GiB anonymous and 1.7 GiB device for model, price address tapes, answer and active tiles.

### 2026-12-12 · 39218 parent scores

39218 [prices](../../data/tmp/discovery_novel_parent_20261212/price.json) c9cf510b31e87ec2e91ad634110919838a1f82bc80c1471a5b928280d5c21745. 80,768,311 finite parent calls, 388 sampled pointwise checks max absolute gap 1.19e−5. 3.35s layout, 4.42s load, 6.32s score, .35s save. Process 16.49 CPU-s, 2.35 GiB RSS, 1.34 GiB sampled anonymous, 3.37 GiB reserved device. Shared memory saw 9,889 memory.high reclaims while streaming the contiguous graph stream. One core used, one needed next time. Use fadvise for the product stream.

Freeze 16 highest native parent score plus measured precursor evidence equations and eight additional natural product equations by the same score. Keep ties by deterministic physical position. Independently include all [spectral donor](../../scripts/discovery/analog_memory_routes.py) 39169 admissible shifts. They have raw carrier evidence and a mapped estimate of which atom sites can change. Require the same global masks. CPUjob 2 CPUs 4G 45s, .005 CPU-h predicted, 2.6 GiB RSS and 1.5 GiB anonymous vs .002 CPU-h and .8 GiB anonymous for signed projection/graph reads and 80M pricing access. No GPU for selection.

### 2026-12-12 · 39250 selected shifts

39250 [choices](../../data/tmp/discovery_novel_parent_20261212/choices.json) fc41b75440b4631b47a0d6ff9dafdf4386a1c3eb4632b87f902a8097cb2b8516. 2,268/2,283 measured owners, 57,938 parent requests including 3,551 spectral, 56,921 distinct equations on 52,248 parent graphs. Independent authenticated readers verified every ordered query, mask and parent price. 7.23 CPU-s, 2.06 GiB RSS, 1.09 GiB sampled anonymous. Retire one-use parent bits after this independent validation.

Apply legal surgeries to all permitted positions. Recover exact native graphs from [observed_sites](../../scripts/discovery/observed_sites.py) compressed deployment blocks for every physical catalogue parent. Spectral donors with no exact catalogue record use the signed native graph address from the separate raw library release. Keep their signatures separate. Retain every distinct derivation via native site handles. Merge drawings globally by digest with complete certificate comparison and verify every written graph against its claimed formula. CPUjob 4 CPUs 5 GiB 107s. Estimate 2M actions from 39250 and [39128](2026-12-12_discovery_novel-witness.md), .026 CPU-h and peak 3.2 GiB RSS, 1.9 GiB anonymous vs .008 CPU-h and .9 GiB anonymous for 2M canonical certificates, streaming index, parent lookup and provenance. Unit fixtures for physical identity, exact graph transport and independent 9,216-bit projection parity via CPUjob 1 CPU 3 GiB 43s, .004 CPU-h and 1.0 GiB RSS vs .001 CPU-h and .55 GiB imports. No GPU for this step.

### 2026-12-12 · 39287 and 39289 drawing issue

39287 passed six more checks in 3.47s, .50 GiB anonymous, including five independent RDKit projections from transport on synthetic graphs. 39289 [drawings](../../data/tmp/discovery_novel_parent_20261212/drawings.json) 0732d490cbbafaeb1b3098648d5d38554f2108b51b5be1f9c8e64ab92e5de45e. 901,702 exact generated drawings across 46,966 nonempty equations, 743,224 distinct physical products, 774,758 distinct product-parent-query associations. 0 certificate refusals. 2,268 active. Every drawing checked against a parent-implied formula. 26.49 CPU-s, 1.86 GiB RSS, 1.10 GiB anonymous. 10.00s native graph read, 4.78s generation, .90s consolidation. Store symmetry-related site handles separately.

Project the raw 9,216-bit representation for fresh products and all skeletons. Check 38911 coverage by exact certificate with digest acceleration. Prior feature values may be read only for equal graphs, never proposal scores, ranks or labels. CPUjob 4 CPUs 4 GiB 84s, expected .022 CPU-h and RSS 2.6 GiB, anonymous 1.2 GiB vs .011 CPU-h, .65 GiB minimum. Measured 38911 whole generation including projections took 270 CPU-s for 2.7M drawings.

### 2026-12-12 · 39305

[Product projection](../../data/tmp/discovery_novel_parent_20261212/product.json) 14122b0de5755bd7e0dea7ff4b27f2bdd6126e0e6a588dc9da20b7958e83b3da. 768,759 private proposals, 743,224 unique graphs and 7,946 exact equal prior drawings reused. All have skeletons. 4.52s load, 22.64s projection, 87.41 CPU-s, 1.96 GiB RSS and .79 GiB sampled anonymous.

Issue Structure score on all private offers with the original checkpoint and measured encodings. Priority 2 mlq and gpuscope, 1 CPU, 3 GiB host, 5 GiB device, 28s cap. Forecast 10 GPU-s, .003 CPU-h, RSS 2.2 GiB, anonymous 1.4 GiB and device 3.0 GiB vs .001 CPU-h and 4s of checkpoint verification and sparse projection reads, ~.2s minimum 20 TFLOP on GPU, .85 GiB anonymous and 1.4 GiB device. Verify 256 individual product scores.

### 2026-12-12 · 39317 and primary ordering

[39317 score](../../data/tmp/discovery_novel_parent_20261212/score.json) 2bb25356222ae6ed0d671f1be21293b27b71d7cfe32e7271d5a1965c51562229. 768,759 complete offers. 256 direct comparisons, largest difference 7.63e−6. 2.35s load and 1.35s score. Process 8.76 CPU-s, RSS 1.82 GiB, anonymous 1.18 GiB, 2.49 GiB device. The transient stream retires after downstream receipt validation.

The primary writer score is Structure on the complete graph plus measured log evidence on that final formula. It cannot use any answer-directed route or signal. Controls are Structure alone, then measured plus log of the sum of reciprocal numbers of distinct graphs under each contributing parent and displacement. This last quantity weights ambiguous edits less than edits with few destinations. It uses beam support only. Suppress exactly equal drawings on the visible representative inventory under each role. Resolve graph-digest collisions before suppressing. Preserve aliases until actual export and recheck surviving prefix conflicts by exact metric identity. No outcome reads before primary and neighborhood arms are issued.

Two role and symmetry fixtures under CPUjob 1 CPU 3 GiB 26s, .002 CPU-h, .75 GiB RSS vs .001 CPU-h, .45 GiB minimum. Primary scoring CPUjob 2 CPUs 4 GiB 67s, .008 CPU-h and 2.8 GiB RSS, 1.5 GiB anonymous vs .003 CPU-h and .75 GiB for authenticated reads, one scan of drawing identities, portable native-block verification and the fixed score transforms.

### 2026-12-12 · 39346 and 39352

39346 passed two role-visibility and support fixtures in .79s, .11 GiB anonymous. [39352 base](../../data/tmp/discovery_novel_parent_20261212/base.json) 106f78d020c567485e03a132bb4c0e7cf12e1df97f06ab46055184a1662de006. Verified 8,957 distinct catalogue contacts by exact certificate, excluding 9,107 placements under visibility masks. Of 759,652 active private offers 3,774 have multiple parent contacts. Original 16 support 449,334, next eight natural-product equations support 282,710, spectral anchors 28,373, overlapping. 14.32 CPU-s, 1.63 GiB RSS, .88 GiB anonymous.

[Additional density assay](2026-12-12_discovery_novel-density.md) will use only signed primary top-25 novel drawings. Also evaluate the independent frozen 39356 counterfactual site support on the same proposals. Compare 8 times the mean centered evidence across permissible parent paths to the reversed-orientation control with exactly the same multiplier. Add coverage and maximum variants as diagnostics. Keep raw Structure and the measured primary fixed and never tune on the grade.
