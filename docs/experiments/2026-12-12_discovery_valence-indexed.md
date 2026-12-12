---
date: 2026-12-12
line: discovery
arm: valence-indexed
status: completed
result: "41129/30. Duplex fitted residual history −.00465 [−.01195,.00266], prospective +.00207 [−.00202,.00617], +3/−9 and +11/−6 firsts. 41131/32 balanced −.00152/+.00184. FIT NLL .61839→.61204."
topics: catalogue-prior, inverse, dev-panels, np-chemistry
code: scripts/discovery/valence_indexed*.py, tests/test_discovery_valence_indexed*.py
scratch: data/tmp/discovery_valence_indexed_20261212/
---

## 2026-12-12 · Fit the neighborhood prior on direct competition

Searches for fit-prior-honest, enrichment, biosynthesis and reader-fit-gap found [39785](2026-12-12_discovery_fit-routes.md), [40783](2026-12-12_discovery_reader-fit-gap.md), [40958/59](2026-12-12_discovery_biosynthesis-positions.md) and [40943](2026-12-12_discovery_analog-geometry-kernel.md). [41069/70](2026-12-12_discovery_valence-global.md) showed that a prior fitted on unnatural recombinations can be grossly wrong on real catalogue entries. Test whether explicitly fitting against hard inventory rivals with fixed physical offsets clears the gap.

Construct opposite-family FIT environment counts on the identical radius-1 to 4 tags as 41067. Project each unique (graph, count reference) once for all 70,902 × 128 real raw 39785 offers and signed [41019](2026-12-12_discovery_duplex-regate.md) and [40890](2026-12-12_discovery_writer-balanced-grade.md) database alternatives. Dev geometry uses full FIT counts divided by two per 41067. Never admit observed query identity or upstream family metadata to development pricing. Fit an incremental conditional logit on exactly the same held-formula competition with 40783 prices as fixed offset for 65,960 retained training targets. Equal owner weight. Terms are log support minimum, next minimum, total, rare, unseen and reciprocal counts per radius. Compare direct residual to applying an independent law, to frequency of entirely unseen motifs only and to projecting on the original generated law as one scalar. Compare standalone environment-only rank too. Assess full, half and radius-specific corrections inside fixed source × formula score slots. Primary is full residual. Preserve all original C and W prices. Test Duplex and balanced, no intervention on support. Use paired 8,192 family comparisons, exposed weighted historical and prospective only, report controls, overlap sensitivity, and firsts. No tuning against either. 40783 scores include an in-sample reader and development panels are repeatedly exposed. Predict +.002 on both with positive smaller than standalone training read. Caution with rare synthetic chemistry shifted toward NP.

Stage with CPUjob four CPUs 6 GiB 146s .04–.08 CPU-h and 4.3 GiB RSS, 3.1 anonymous. Minimum .015 CPU-h 1.8 GiB imports, 128-wide SID+role masks, compressed graph stream, ~7M unique route × graph vectors of 96 bytes each plus per-tile scratch and 831,785 tags. Reuse the 41067 serving dictionary and recover its per-side split counts from signed FIT objects, absent in deployed asset. Profile first 65,536 real positions in the same pass, sharing work. Stop before full projection if scale unexpectedly high. Fixtures two CPUs 3 GiB 43s .003 CPU-h 1.2 GiB RSS vs .001 CPU-h .6 GiB imports. Training and grade costs after profile. No GPU for graph extraction.

### 2026-12-12 · Registered competition and held slates

41095 one training-route fixture passed .61 GiB anonymous. 41098 [projection](../../data/tmp/discovery_valence_indexed_20261212/data/receipt.json) 6608c698. 5,977,154 distinct catalogue addresses, 7,111,212 distinct (address, donor group) settings, first batch 2.03s with compilation, all in 15.02s, 48.44 scope CPU-s and 2.43 GiB RSS 1.96 anonymous. Held signed chemistry projection recovered within 3.25e−6 on all four menus using FP32 feature serialization. Controls held in place. All summaries will be based on transferred frozen prices.

GPU Newton fit in highest FP32 matmul precision with FP64 summation and small linear solves, 20 L2 precision on the summed per-query likelihood, covariates centered on each true alternative then scaled to pooled RMS contrast. Controls all fitted on identical axes. Full residual, unseen-only (count zero at each radius), short (1/2), long (3/4), original chemistry projection as one residual variable. Fit a full standalone conditional and read both as replacement and as additive. Check native and target hashes as well as 40784 target NLL. GPU priority 2 CPU2 4 GiB host 6 GiB device 41s guard, .004 CPU-h 9–16 GPU-s expected, 2.6 GiB RSS 1.7 anonymous 4 GiB device vs .0015 CPU-h, 5s load/transfer and ~1s streaming dense batched Newton passes, 1.2 GiB host and 2.2 device including working arrays. Only the immutable signed prices and support are read. CPU fixture 1 CPU 2 GiB 27s .002 CPU-h 1 GiB RSS vs ~.001 CPU-h .55 import. Price transfer all four 2 CPUs 4 GiB 58s .005 CPU-h 2.5 GiB RSS 1.8 anonymous vs .002 CPU-h and 1.2 GiB for authenticated features, deterministic sorting and saved offers. Grade each of four outcomes 2 CPUs 5 GiB 51s .005 CPU-h and 2.5 GiB RSS .95 anonymous vs .001 CPU-h and .8 GiB per 41069–72.

### 2026-12-12 · Residual transfers weakly in opposite directions

41114 [fitted offsets](../../data/tmp/discovery_valence_indexed_20261212/fit.json) 7ad49133. Conditional FIT NLL .618394→.612036, long .612398, short .616991, unseen .615496, original .617656. Standalone 4.70919→4.51308. Fixture 41111 passed. Training 11 CPU-s and 11s lease with 3.6 GiB VRAM, RSS 2.45 GiB and 1.74 anon. GPU kernels below sampled utilization, most time consumed by startup and signature validation. Reuse these arrays in a joint ranker instead of repeated leases. 41124 [prices](../../data/tmp/discovery_valence_indexed_20261212/prices.json) 675bb75c 7.19 CPU-s 1.91 GiB RSS and 1.43 anon. 41129–32 reads 1.76–2.51 GiB RSS, <1 GiB anon and <.004 CPU-h each. Four signed outcomes in scratch. All controls reproduced.

| Exposed support | External | Residual | Simultaneous 95% change | First gains/losses | Half | Independent | Standalone |
|---|---:|---:|---|---:|---:|---:|---:|
| Duplex historical | .608591 | .603944 | [−.01195,.00266] | 3/9 | .607052 | .600620 | .108097 |
| Duplex prospective | .778364 | .780438 | [−.00202,.00617] | 11/6 | .779890 | .769363 | .060173 |
| Balanced historical | .608448 | .606931 | [−.00774,.00471] | 5/7 | .606347 | .600705 | .103692 |
| Balanced prospective | .770441 | .772280 | [−.00275,.00643] | 14/8 | .770477 | .762813 | .058546 |

Standalone changes only the ordering of indexed alternatives within each formula, retaining generated scores and formula competition. Large loss from the independent additive prior despite improvement on the same training likelihood. Explicit conditional offsets avoid most of that loss. No consistent panel gain. The in-sample reader state in 40783 and the donor population shifts both limit inference here. Keep the 792,289,176-byte signed feature and grade directory for independent S2 learning, with no recommendation for converting to serving.
