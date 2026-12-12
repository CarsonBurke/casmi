---
date: 2026-12-12
line: discovery
arm: trajectory-site-context
status: planned
result: unknown
topics: inverse, architecture, dev-panels, training-recipe
code: src/casmi/inverse/trajectory_site*.py, scripts/discovery/trajectory_site*.py
scratch: data/tmp/discovery_trajectory_site_20261212/
---

## 2026-12-12 · Learn which remote attachment chemistry licenses an ion

Search for nonbacktracking, path-device, message passing and geodesic K2 found [39070](2026-12-12_discovery_cleavage-environment.md), [39297](2026-12-12_discovery_path-throughput.md), [39313](2026-12-12_discovery_yield-reader.md), [39451](2026-12-12_discovery_withheld-ion.md) and [39784](2026-12-12_discovery_trajectory-site-alias.md). Adding the cut's ring and conjugation flags split zero existing collisions among the leading assignments. Two native steps split 5–18% in close heavy historical comparisons, six steps split 35–56%, and central endpoint distance split 29%. At fixed weights exact roots did little. The information occurs away from the cut and repeats through a chain of actual bonded interactions.

For [broken-graph context](../ideas/ion-site-geodesic.md), compute a directed chemical state for each native bond and its reverse, including fused-ring bonds unavailable as individually separating boundaries. Pass a tied learned state from each bond to all continuing bonds, excluding its own reverse. Use the same directed states for primary cuts and the ring arc representation and carry them to the actual measured assignments. Apply both orientations to every boundary, observed or absent, preserving the all-opportunity integral. For measured central products also encode the shortest surviving connection between retained sites and which chemical groups are on a shortest route. Two distinct bridge cuts lead into the central segment by the unique closest pair of endpoints, so store one symmetric record per unordered bridge pair. Ring separation itself had negligible diagnostic support in 39784. The ring state uses the full graph. Distinguish the physical opportunity of a bond from the response to a measured mark. The model receives neither drawing identity nor slot, candidate coverage or provenance.

Train on the original signed, complete 70,902 × 128 FIT for four passes, 96-ion axes, same objective, schedule, optimizer, starting physical likelihood and neighbors as 39313 repeat. Fixed refit comparator repeat and frozen-parameter controls for shorter depth and erased geometry. Judge 18,038 supplied questions and 845 exposed conditional questions with unchanged outside odds, plus real upstream products at 1,438 prospective and 845 historical. Seal complete arms before grades. Primary supplied contrast full vs repeat with simultaneous family intervals. Check raw absolute and within-composition RR at the two fixed product menus, especially heavy precursors. No reserve, raw visibility test or submission.

Prediction .753 vs .74194 on supplied, .729 vs .71921 on prospective and .498 vs .48724 on historical mixed raw. Predict >.004 from deep vs two steps on supplied and >.002 from central path, .025 gain on historical heavy within composition but uncertain net due to competing formulas. A high-degree molecule has many opportunities and can confound context with protein-like repeat count. Measure the erased contribution. An equality separation in the census is a capacity diagnostic and does not predict the magnitude of the learned effect.

Build and profile the reusable native layout before GPU. Under cpujob fixtures .004 CPU-h vs .001 imports and JIT, .7 GiB anonymous / 1.1 mapped vs .4 import floor, 3 GiB cap 47s. Profile an actual raw menu projection from frozen native rows and physical orientations, retaining usable production-formatted outputs. Estimate .011–.022 CPU-h including ~.005 for mandatory authenticated reads and projection from [39136](2026-12-12_discovery_observed-two-channel.md). Forecast 1.7 GiB anonymous, 2.6 GiB mapped RSS vs 1.1 and raw words, 3 CPUs 4 GiB cap 89s. Full layout estimate .07–.15 CPU-h and 3.5–4.5 GB, 4–6 CPU workers, 2–3 GiB anonymous and streaming source mmaps, refine after profile. One per-drawing computation, no stored expansion per measured assignment. GPU real captures 24–39s vs ~8s input floor plus 96 actual updates, 55–105s one full fit and ~20–40s issuance. Device 23–27 GiB vs ~17 input, host 2.8 GiB anonymous / 5 mapped vs 1.5 inputs. Use the signed path_device and vector adjoints. Final launch bounds follow measurements.

### 2026-12-12 · 39869 packing fixture

Native permutation, ring path degeneracies and repeated-edge rejection pass (2/2, .10 GB anonymous). The side layout stores eight bytes per directed edge and two per unordered bridge pair. True shortest path distance plus union of nine Boolean chemical labels over all minimal paths. No first-neighbor ordering enters the neural update. Proceed with the approved two-role physical profile retaining dictionary bytes for the raw experiment.

### 2026-12-12 · 39881 raw profile and release

[History](../../data/tmp/discovery_trajectory_site_20261212/history/receipt.json) 49bb7a73 and [prospective](../../data/tmp/discovery_trajectory_site_20261212/prospective/receipt.json) be8029a1. 330,574 distinct drawings, both menus include 7,463 shared IDs with exact K1/K2 orientation checks. 10,162,076 records across the two stored layouts, 40,079,547 central pairs. Both maximum degrees six. 21.47 process CPU-s, 2.07 GiB mapped peak and 1.33 anonymous. Projection itself 6.86 and 6.51s, dominated by verification of the mounted 2.50 GB physical archive. Native directed chemistry is read once per distinct physical ID, no peak interaction yet. Preserve the original graph tables to reuse incidences for future owner menus.

Proceed with the complete FIT, receiver and signed historical layouts via cpujob. Reuse earlier apparatus, copying only prevalidated overlap rows with all orientation checks. Forecast 80–146 CPU-s (.041 CPU-h), 1.9 GiB anonymous with at most ~5 GiB mapped under 6 GiB, 5 CPUs 147s cap. Minimum ~.010 CPU-h for hashes, streamed dictionary reads and assignment over ~400M directed bonds and ~400M central pairs. Avoid per-event path computation and materialization. Disk forecast 4.3 GB + ~.25 GB raw release.

### 2026-12-12 · Worker admission

The current host admits four workers by default. No launch or I/O on the first declaration. Use four, same memory and wall guard. Fewer outstanding compressed input tiles.

### 2026-12-12 · 39888 complete schedule

[Fit](../../data/tmp/discovery_trajectory_site_20261212/fit/receipt.json) 135552b9, [receiver](../../data/tmp/discovery_trajectory_site_20261212/receiver/receipt.json) b0996f75, [historical literals](../../data/tmp/discovery_trajectory_site_20261212/historical/receipt.json) 4d19f265. 156,620,476 and 50,596,567 native bonds on FIT/receiver, of which 2,477,572 and 784,384 could not be reached via the signed cut lists alone. Reused 81,215 raw drawings in FIT and 846,594 in receiver after exact orientation checks. 79.33 CPU-s process, 76.20 after imports. 1.54 GiB peak anonymous, 6.02 GiB process RSS including mapped signed inputs. File-backed page recycling while opening ordered prior axes explains the RSS gap. Peak charge with page cache 5.70 GiB under 6. Total native context archives 4,443,130,225 bytes before the census.

Fixture GPU under priority 2 mlq, 2 CPUs, 2 GiB host, 2 GiB device, 21s cap. Forecast 5–10s GPU lease for physical packing, operator and adjoint fixture capture, .003 CPU-h and .8 GiB anonymous / 1.2 RSS, minimum ~3s imports and CUDA runtime. 3 GiB cpujob and 34s for CPU fixture checks, .003 CPU-h, 1 GiB mapped and .6 anonymous vs .45 imports.

### 2026-12-12 · 39921 and 39922

Correcting the preceding aggregate size from du -sb gives 4,443,152,225 bytes over five directories. 39921 reached exactly six upstream edges, verified nonzero parameter gradients and exact initial and erased scores against the unmodified repeat reader. 39922 confirmed forward and reverse graph propagation against dense matrix multiplication, endpoints and shortest geometry, changed live padding under a captured graph. CUDA initialization took the fixture over the per-test 300 MB check (866 MB), inside its 2 GiB lease. Plan CPU .002 CPU-h vs framework floor .001, .6 GiB anonymous / .9 RSS, 3 GiB two CPUs cap 27s. Profile 96 real updates across two schedule passes, 4 CPUs, 4 GiB host, 25 GiB device and 39s guard. Expected 19–27 GPU-s vs 8–10s signed input, >1s active forward/backward and capture. Expect 1.9 GiB anonymous, 3.2 mapped, 20–23 GiB device vs ~18 resident. Stop full fit pending warm read.

### 2026-12-12 · 39935 plan and 39937 profile

Plan d3da71f8, source bcb71922. 96 complete training steps. Warm 48 in .29637s (6.17 ms per 128 × 128 batch), 9.13s validated load, 11.00s worker, 1.49 GiB anonymous / 2.19 RSS and 19.19 GiB reserved / 18.59 allocated. 11,837 parameters. 99.946/99.923% useful work on the two budgeted ragged dimensions. Profile blocks had 5,535 and 5,579 reachable outcomes. GPU arithmetic cost lower than initially expected. The transpose uses the same sparse operator on direction-reversed adjoints without atomics. The native context loads hash exactly the bytes uploaded, sharing CPU workers with the controller.

Full fit under priority 2 mlq. 2,216 updates ×6.17ms (~13.68s useful device), ~9s validated upload and capture. Expect 28–34 GPU-s including controller and memory guard, minimum ~24s, 49s cap for shared load, 3 GiB host for 1.49 GiB worker + parent, 21 GiB device, four CPUs. Predicted .014 CPU-h vs .008 and ~2.8 GiB process peak RSS. No score issuance before successful freeze.

### 2026-12-12 · 39950 complete FIT

[Fit](../../data/tmp/discovery_trajectory_site_20261212/reader/fit/fit.json) 2e6af9ede669b2a94ffc6892d96e2a1525c1256a37de34c1784bd66a4b7b1b50. 11.34s load, 14.60s across all four passes. Final owner-order NLL .99734 versus 39313 repeat 1.0441, first .66868. 39.30 CPU-s, 2.03 GiB anonymous. Warm-pass variation 3.423–3.425s. This measures training only.

Issue supplied/conditional historical development together with identical aligned transfer and joint comparator, then 39213/14 raw full and products on both roles. Retain untreated 39313 repeat reference and the fitted model with graph and segment, depth two or zero, no segment, isolated segment or neither. For each batch reuse common graph states and factual increments under both prior settings. Keep all seven variants frozen before either grade. CPU grade scripts will additionally check same-formula movement against the repeated raw control and compare early and product candidate policies. No access to blind labels or unexposed tests.

Signed upstream has 128 × 128 full scoring, nominal ~142 receiver and seven conditional batches. Expect 12–19 GPU-s, minimum ~7 after the 1 GB added directed layout plus one propagation and seven vectorized likelihoods per batch. 3 GiB host, predicted 1.8 anonymous and 2.8 mapped, 8 GiB device vs 6 peak of previous with no added geometry, four CPUs, 31s cap. Raw two-policy issue 4 GiB host, 5 GiB device, three CPUs 36s cap. Estimate 16–24 GPU-s vs ~11s signed reads, 2.4 GiB anonymous / 3.5 mapped vs previous ~2.2 / 3.1, 3.5 GiB device vs 2.6 previous. Each <.01 CPU-h. Use deterministic raw workspace and exact repeat control. No live external sends.
