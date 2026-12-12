---
date: 2026-12-11
line: discovery
arm: writer-lineage
status: completed
result: On 845 development owners, 16 of 32 Writer additions to v32 were below .65 Tanimoto to all eligible roles, all e180. Strict global donor deletion kept identical conditioning for 14, including ten of those 16.
topics: writer, generation, c3-absent-truth, metric-key, retrieval-recall, eval-protocol
scratch: data/tmp/discovery_lineage_20261211
---

## 2026-12-11 · Writer training and reference lineage

### Before reading outcomes

[Series-disjoint discovery](../ideas/series-disjoint-discovery.md). [Clean writer](2026-11-28_ranker-union_clean-writer-reach-and-order.md) and [SpecSearch](2026-11-29_specsearch_v1.md) cover different candidate pools. [Our raw replay](2026-12-11_discovery_writer-complement.md) gained 32 keys on 45 masked misses against the v32 archive. It excluded identities and query copies from runtime retrieval but has eight former training acquisition matches on three members. It leaves open which relatives were eligible to teach the writer or feed it analogs.

Freeze the full development 845, V5 receipt bc7e722b, original analog payload 54727b31, all primary model and cohort receipts, v32 post-prune and the 238 masked view. Count exact key intersections including recorded aliases and maximum Morgan radius 2 / 2048 Tanimoto to each owner's chemistry across supervised, synthetic teacher, simulated, synthetic analog and prior roles. Check nonempty stereo-free Murcko membership where cached. Report incomplete scaffold and key coverage as unknown. Treat a fit role as an exposure opportunity unless a visit is demonstrated. Distinguish the 32 recovered keys from remaining misses, v13 writer exclusives, e180 from NP, and member controls. Predict zero exact training identity intersections and at least half the recoveries have a measured or simulated target at T ≥ .65. Expect at least eight of 32 with a close (T ≥ .65) live context slot.

Rebuild original analog retrieval on CPU and globally delete all donor owners at T ≥ .65 to any query. Separately delete even distant nonempty scaffold matches. Exclude all previously guarded and all unknown rows in the strict view. Recompute nominations after physical posting deletion. Compare ordered donor IDs and float bytes consumed by formula and generative paths, preserving empty slots. Predict at most 12 of 32 keep identical context after the strict intervention. With changed context, a fresh decode is needed. A retrained model under excluded teacher, prior, supervision and donor roles is a separate counterfactual for every owner. Emit signed exclusion masks indexed as upstream training arrays, with explicit unsupported domains. No fresh proposal, scoring fit, holdout, or GPU.

Cost floor reads ~3.5 GiB signed inputs, one pass over ~2.8M cached fingerprint rows × 845 queries × 32 words, and three CSR retrievals. At 5 GHz and four 512-bit instructions per dot product plus reduction and data traffic, ~7–15 CPU-s for chemistry and ~12 CPU-s for nominations. Fingerprints streamed in slabs, no pair matrix or new chemistry. Expected 50–125 CPU-s total including partition full scans, verification and import/JIT, ~1.4 GiB peak anon versus ~0.5 GiB projected arrays, cap 4G 2 CPUs via cpujob. Metadata checks and synthetic fixtures ~10 extra CPU-s. Keep only signed masks, donor context tables and aggregate diagnostics.

### 2026-12-11 · Exposure and context

Jobs 36157–58 inspected metadata. A duplicate Polars suffix stopped 36157 before any outcomes and a narrower projection fixed it. Job 36164 passed four synthetic fixtures including exact integer overlap at .65 and bitwise slot comparison. The [measured audit](../../data/tmp/discovery_lineage_20261211/measured.json) (36178) linked 236,189 supervised owners and the full 240,400-owner simulator cohort to their fit receipts. None has a panel key. The additional 61,495 simulator scans include six more hits on the shared acquisition predicate across three source owners. The [context audit](../../data/tmp/discovery_lineage_20261211/context.json) (36190) localized all six to one already exposed member. The original eight writer-fit hits affected three members and zero masked queries. This predicate overmatches some very similar spectra, so these are exposure flags.

Of 32 added masked truths, 16 had a measured relative at Morgan T ≥ .65, 11 at ≥ .70 and zero at ≥ .85. Nineteen shared a nonempty stereo-free Murcko scaffold, 22 matched either test. For both measured and simulated, the .65 count remains 16. The [prior audit](../../data/tmp/discovery_lineage_20261211/prior.json) (36204) confirmed all 2,563,670 formula-only eligible prior rows and 638,619 simulated owners against the issued guard, no direct key hit and no uncovered matchable heavy composition. Native key and normalized key or guarded alias probes are separate checks. All 2,453 appended catalogue rows were blocked. 1,923 overlapping cached fingerprints agreed bitwise. Six gains have prior T ≥ .65, including four simulated and two ≥ .85. Both high-similarity examples also had a close measured relative. Individual prior samples at checkpoint 23,000 are unobserved.

[36184](../../data/tmp/discovery_lineage_20261211/donors.json) reproduced 13,488 nominations, then rebuilt both CSR indexes under each global exclusion. Exactly eight gains consumed a donor at T ≥ .65, thirteen at ≥ .65 or same nonempty scaffold. Max slot median T was .512 among gains versus .303 among the 13 unrecovered. After global T exclusion 23/32 gains kept identical ordered occupied IDs and float bytes, falling to 14/32 after adding scaffold exclusion (above forecast). This includes 8/17 historical v13 exclusives, 14/28 e180 gains and 0/4 NP gains. Across the full roster the corresponding counts are 556 and 332 of 845. These slot values, unchanged physical input and fixed weights establish identical conditioning. Changing another query's formula routes could change random-number allocation in a fresh batched decode. No counterfactual score follows.

[36219](../../data/tmp/discovery_lineage_20261211/summary.json) found 16 gains farther than .65 from every eligible role and eight lacking any observed match by either test, seven of those with identical strict input. Unknown scaffolds over 575,679 prior structures (263,868 simulated) prevent certifying those eight at the scaffold level. The initial strict masks quarantine every such owner.

### 2026-12-11 · Before expanding eligibility

The [ranker graph helper](../../scripts/bench/refit_rank_graph.py) computes a necessary Murcko signature on shared graph arrays by iteratively trimming leaves and hashing the remaining element-labelled 2-core without bond order. Unequal signatures rule out sharing a nonempty Murcko scaffold. Equal signatures can be false positives. For the missing scaffolds, test the condition against all 845 and leave every still ambiguous case withheld. Validate the signature against cached exact matches. Recheck T ≥ .65 only for newly admissible rows. Predict at least 300,000 additional certified prior owners. Distinguish provable clearances from unknowns among the eight apparent series misses above. Cache-only, no new chemistry. Floor one prior projection, one projected graph lookup per unknown plus at most 575,679 × 845 fingerprint comparisons. Estimate 20–60 CPU-s, 0 GPU, .8 GiB anon against ~.3 GiB working arrays and several GiB of sparse memory maps under the 4G two-CPU cap.

The [native synthesis source](../../.worktrees/v6-makefast-p2/scripts/specworld/build_clean_writer_synth.py) resolves each simulated row through the original database InChIKey14. The prior spelling can differ from the drawing used to simulate. Also reconstruct all 638,714 graph addresses, require the signed frame digest, compare the input drawings to the prior and include the alternative fingerprints in certification. Predict differences for fewer than 10% of active simulations and no additional .65 match among the gains. This adds a 1.2 GiB streamed hash probe and graph-fingerprint reads where the spelling differs, ~10–25 CPU-s, same 4G cap. A changed graph remains withheld from an expanded simulation split unless both pass.

Job 36242's first pass verified graph addresses, with only 322,589/575,679 missing scaffold rows in the exact-drawing graph store. At 78 s the remaining sparse catalogue reads had produced 307k major faults on the 4G cap. Drawing differences are more frequent than forecast. At ~4–8k faults/s the second graph scan can exceed the initial 112 s limit despite being within the CPU estimate. Bound that same pass to 191 s and keep the memory and CPU cap to avoid re-reading the completed graph scan. Job 36250 passed all seven lineage fixtures.

### 2026-12-11 · Input graphs and role maps

36242 finished before the extension request reached mlq, using 81 s wall under the original limit. The [topology audit](../../data/tmp/discovery_lineage_20261211/topology.json) reproduced all 638,714 selected graph addresses exactly (frame digest 886fe4de). For 629,534/638,619 eligible simulations the exact spelling did not resolve to the same graph row, well above forecast. An absent exact drawing in the shared cache and an alternative spelling both count as unresolved. This is an address comparison. Chemistry may be identical. Use the source catalogue fingerprint and graph too. No additional T ≥ .65 match on any of the 845 queries.

Of the 575,679 prior rows missing a cached exact scaffold, the element-labelled 2-core excludes 270,735 from matching any nonempty target scaffold and 265,342 also pass the distance guard. Validation matched 17,229/17,229 known same-scaffold witnesses. There are still 253,090 missing prior graphs, all denied. Six of eight apparent isolated gains have no possible Murcko match in any inspected graph. The original training exposure to missing graphs remains unknown. No certified count of scaffold-isolated successes from that fit. At 265,342 the additional certified prior count missed the 300k forecast.

| v32 misses | All | Gains | Gains, same inputs after T veto | Gains, same inputs after strict veto | Gains, T < .65 to every role | Both strict unchanged and T < .65 |
|---|---:|---:|---:|---:|---:|---:|
| All masked | 45 | 32 | 23 | 14 | 16 | 10 |
| e180 | 36 | 28 | 20 | 14 | 16 | 10 |
| NP | 9 | 4 | 3 | 0 | 0 | 0 |
| v13 writer exclusive | 17 | 17 | 11 | 8 | 9 | 6 |

All distances use structures as drawn and direct proximity to any of the 845 owners. This operational series guard does not establish transitive chemical families. Among the 45 misses, Writer recovered 16/22 distant and 12/14 nearby e180, 0/2 distant and 4/7 nearby NP. The largest transfer uncertainty is isolated NP, for which this diagnostic has only two examples. There is no estimate of what an embargoed refit would score. The 32-key gain alone is weak evidence about truly missing natural products.

36254 [validated the final roles](../../data/tmp/discovery_lineage_20261211/release.json) (SHA d678702ddc1cd087df803f2fcac4056483876ad2ec5c5c4e285146d7f9e40bd0). Use `scripts.discovery.lineage_release.resolve()` in training custody. The first returned object contains read-only boolean arrays where true means keep, with no training identities split across measured alias rows. It checks parent roles, source positions and the full output hash chain. The prior and simulation masks from the intermediate prior stage predate the graph-input check. Use the final masks.

| Scope | Binding | Retained |
|---|---|---:|
| measured | Writer pack molecules | 213,992 owners, 1,350,268 scans |
| donor | same index, shared V5 analog path | 213,990 |
| teacher | V4 corpus members including empty rows | 217,719 owners, 1,399,417 scans |
| prior | packed prior with original exclusions kept | 2,180,026 |
| simulated | simulation `rows.npy` positions | 503,231 |

Before claiming a clean model, refit the teacher and regenerate synthetic spectra and contexts under the admitted rows. Rebuild measured donor postings and their training neighbors. Bind calibration and checkpoint selection to admitted groups. Decode under the projected donor bank and score all owners against the paired base using the same raw inputs. None of the exposure arrays are inference features. A further isolated-NP evaluation needs an independently constructed source population.

### Reproduction and cost

The [scripts](../../scripts/discovery/) use the main source except for `lineage_donors.py`, which requires the pinned Writer tree bc677c7d. Fresh replays use a new `CASMI_LINEAGE_OUTPUT` directory under scratch. Run each command under cpujob with two CPUs, 4G memory, CUDA disabled. In order use `python -m scripts.discovery.lineage`, `python -m scripts.discovery.lineage_prior`, the direct donor script with `--measured` set to the new measured.json SHA-256, and `python -m scripts.discovery.lineage_context --donors <donors.json SHA-256>`. For the direct script set `CASMI_SRC` to the frozen tree's absolute src and `PYTHONPATH` to that src, the tree and its scripts/aligned. Pass new `--context` and `--prior` JSON hashes to both `scripts.discovery.lineage_report` and `scripts.discovery.lineage_topology`, then `--topology` to `scripts.discovery.lineage_release`. The recorded code digests predate formatting and the explicit replay paths. The pins default to this record's published receipts.

Measured stage CPU-s 10.55, analog 31.77, context 5.38, prior 45.61, summary .56, expanded guard 38.81, role binding .63. Total ~133 CPU-s (.037 CPU-h), 0 GPU. Peak anonymous usage 1.15 GiB on the graph pass vs .8 expected, 3.89 GiB process RSS including sparse file maps. The additional graph and prior row vectors, SMILES lookups and a second input-fingerprint scan account for the excess. Large store reads dominated graph wall cost, so no repeated source pass. Final eight CPU fixtures passed in 36259 including tampered array and receipt rejection. Retained 1,485,938 bytes in `data/tmp/discovery_lineage_20261211/` across the five NPZ/JSON pairs and summary and release receipts.
