---
date: 2026-12-12
line: discovery
arm: valence-assembly
status: completed
result: "40770 sealed 1,698,999 offers. FIT-only outside W, 1,054/1,118 oracle exact recursive tilings. 40800 blind direct 345 plus one new hub, 42 merged union firsts."
topics: generation, writer, c3-absent-truth, np-chemistry, training-recipe
code: scripts/discovery/valence_assembly*.py, tests/test_discovery_valence_assembly*.py
scratch: data/tmp/discovery_valence_assembly_20261212/
---

## 2026-12-12 · Can branches and a new connector replace a missing parent?

Search for blank graph, novel-fit-unlisted, crossover, two ports, rel-branch and open-molecular-support found [40052](2026-12-12_discovery_novel-fit-unlisted.md), [38271](2026-12-11_discovery_inverse-writer-absent.md), [38553](2026-12-12_discovery_rel-completion.md), the [legacy crossover](2026-11-20_writer_absent-truth-system-reach-ceiling-independent.md) and [rel-branch](2026-12-12_discovery_rel-branch.md). 40052 found legal parents in the catalogue for 672 of 1,790 genuinely unindexed FIT answers. The H route adds 156. Separate results for the 1,118 outside W and the 962 outside both. All FIT, supplied composition, no dev, held, external or submission evidence. The 446-owner experiment used a different population. Search for 39600 and 39613 found [donor-only Structure](2026-12-12_discovery_fit-structure-issue.md) and [corrected priors](2026-12-12_discovery_fit-prior-honest.md). Match Structure donor halves exactly. Every FIT owner can borrow only from folds 3,4 if in 1,2 and conversely. Check families disjoint.

First diagnose [the assembly hypothesis](../ideas/valence-assembly.md) by exact reverse witnesses. Split every single bridge. Canonicalize each directed terminal including its unique open atom. Also split all such bonds together. Preserve each residual block including labelled ports, independently cap all exposed valences with H to ask if the core could be reattached elsewhere, then forget atom types and bond orders for a bare shape control. Use exact graph comparisons. Count acyclic and ring gaps separately. A relaxed shape bound allows atom types, bond orders and junctions freely. An exact port bound permits arbitrary recombination of blocks, so it says nothing about the number of graphs searched. Count direct two-terminal witnesses at any split and balanced splits. Inspect residuals with multiple branches and direct physical fragment evidence as distinct from donor support. Keep these answers out of any forward search. Freeze a forward protocol separately before construction and grade against the complete roster with zero credit for misses.

I predict among 1,118 outside W, 170 ring-free, 300 with two balanced donor halves, 390 with some direct split, 735 exact block tilings and 850 with reusable H-closed cores after allowing free placements. I predict at least 120 cases with a compatible core and two or more donor terminals outside any direct split. Fewer than 80 will require a new unlabelled cyclic topology. The last quantity is a lower bound on work needed beyond ring reuse.

Before jobs. Fixtures by cpujob, 2 threads 3 GiB 52s, .004 CPU-h expected and .95 GiB process peak (.65 GiB anonymous) vs .002 CPU-h and .55 GiB imports with one compiler pass. Profile the actual projection on a systematic 1/64 of 70,902 including all columns, keep and reuse the slice. Same cap and estimate. Full projection once profile verifies cost, predicted .014 CPU-h, 2.1 GiB process and 1.5 GiB anonymous vs about .004 CPU-h and .8 GiB for one pass of bridge canonicalization, signed inputs, a compact vocabulary and CSR posting list. CPUjob 2 threads 4 GiB 96s. No GPU.

### 2026-12-12 · Real factorization profile

40626 passed four fixtures, including directed equality with the original terminal emitter, substituted ring placement, fused, spiro, disjoint and exocyclic systems. .56 GiB sampled anonymous. 40629 projected the systematic 1,108 at 7.86 process CPU-s, 1.10 GiB process RSS and .58 GiB anonymous. [Profile](../../data/tmp/discovery_valence_assembly_20261212/sample/receipt.json) 1153dbe5 retained 8,620 oriented pairs and 9,728 blocks for direct reuse. Setup 1.25s, projection 4.85s including cold specializations, 1.98MB output. Scope CPU was 1.4s below elapsed. Allow an additional 95s wall for cold graph page reads extrapolated from the sample. One CPU as there is a single global index. Same CPU and anonymous estimate.

Reverse audit will test actual ion evidence before any model. A directed open piece is supported if one of its neutral masses shifted by −2…+2 H matches a neutral loss or a singly charged product within 10 mDa. Compare at ±.25 Da placebo shifts to estimate chance alignment. Omit single heavy atoms and any side smaller than three. Predict 55% vs 9% owner incidence in 1,118 outside W and twenty percentage points more real than placebo hits among both-terminal witnesses. Report nonspecific evidence separately. Audit cpujob 2 threads 3 GiB 42s, .004 CPU-h and 1.45 GiB RSS (.95 GiB anonymous) vs .0015 CPU-h, .8 GiB to read signed incidence, charge tables and selected peak pages.

### 2026-12-12 · Structural witnesses and direct evidence

40639 [all placements](../../data/tmp/discovery_valence_assembly_20261212/all/receipt.json) e9c82b7b, 92,600,440 bytes including retained systematic slice, 14.65 CPU-s, 1.35 GiB process, .77 GiB sampled anonymous. 552,381 cuts, 623,283 blocks, 187,025 maximal ring systems, 429,089 distinct keys. 40651 [oracle census](../../data/tmp/discovery_valence_assembly_20261212/support.json) 3cd47bab, 4.17 CPU-s, 1.45 GiB process and 1.00 GiB anonymous. Exact OOF donor halves, FIT only, supplied formulas, native drawn graph equality, no stereo. Each piece may be reused, including repeated donors. Bare topology strips exocyclic substitutions, preserves ring-edge connectivity and discards atom and bond types. Capped and exact cells also retain any exocyclic multiple bonds.

| Cohort | All missing | Outside W | Outside W,H | Outside W and direct |
|---|---:|---:|---:|---:|
| n | 1790 | 1118 | 962 | 458 |
| Acyclic | 30 | 5 | 3 | 4 |
| More than one separate cyclic system | 1738 | 1097 | 943 | 440 |
| Missing a bare cyclic topology | 3 | 3 | 2 | 3 |
| Direct bridge balanced | 1090 | 638 | 543 | 0 |
| Any direct split | 1144 | 660 | 559 | 0 |
| One center block, all remaining branches known | 1490 | 899 | 762 | 239 |
| Same, arbitrary placement on the center | 1506 | 910 | 773 | 250 |
| Same, at least two branches with ≥3 atoms | 1437 | 867 | 733 | 210 |
| Recursive exact blocks | 1703 | 1054 | 903 | 394 |
| Recursive with free placement | 1753 | 1090 | 936 | 430 |

The prediction missed the prevalence of disconnected ring systems and underestimated transfer of exact blocks. A single small linker is too restrictive. Of the 458 beyond direct splits only 24 permit two branches ≥3 with a single atom between them. Allowing any three residual atoms raises this to 59. A single multiport cell is the first substantial extension.

Among the 1,118, at least one matching directed donor terminal of ≥3 heavy atoms had potential product or loss evidence for 1,080, vs 14 and 15 shifted. Both directions in the same split showed support for 615 vs 1 each. The same physical peak can testify to both a loss and product. Quarter-dalton shifts also change mass defect and underestimate chance matches among plausible molecules. Use these as alignment checks only. The decisive test is blind ordering under realistic offer limits.

Before the search, inspect distributions of hub arity and exact inventory fanout to choose an implementation, without passing labels into it. Predict about 150 of 239 exact new witnesses at arity two. CPUjob 1 thread 3G 30s, .003 CPU-h and 1.35 GiB process, .9 GiB anonymous vs .001 CPU-h and .75 GiB for signed index, imports and sparse summary. Preserve route-specific terminal and center frequency and inventory tables for generation, with no answer columns or oracle indicators.

### 2026-12-12 · Search space and forward preregistration

40674 [donor lists](../../data/tmp/discovery_valence_assembly_20261212/bank/receipt.json) 21b70ec1, opposite sides have 235,892 and 229,992 unique terminals, about 1,407 two-port and 775 three-port blocks each. 4.89 CPU-s, 1.22 GiB process, .69 GiB sampled anonymous. 40675 [arity counts](../../data/tmp/discovery_valence_assembly_20261212/arity.json) d6b001ef, 3.88 CPU-s, 1.15 GiB RSS, .67 GiB sampled anonymous. Among 239 extra fixed-center witnesses the minimum arity distribution is 145 two-way, 85 three-way, eight four-way, one five-way. 125 have a five or six atom center. All 1,118 missing mass and charge conventions match neutral connectivity exactly.

Freeze a blind contrast with 256 whole-drawing offers per arm and owner, using all 3,329 in [40052](2026-12-12_discovery_novel-fit-unlisted.md) in [40608 order](2026-12-12_discovery_rel-branch.md). The direct arm joins any two individually neutral donor terminals with at least three heavy atoms each, including unbalanced splits. The new arm chooses an individually neutral two-port or three-port center, independent donor termini and their placement. Use exact neutral inventory including H. No target graph, contact label, W or H status, or target-specific fit. Allow arbitrary reuse, condition only on 40608 FIT query vectors, supplied inventory, source route and donor data in the other half. Compute one measured native projection per physical graph and correct OOF half. Ties use canonical keys, never vocabulary positions. A separate grader verifies donor paths and compares exact reaches and paid RR against controls after the issuance is sealed. Predictions for 1,118 outside W, 380 direct and 410 multiport at 256, 80 multiport-only, 55 gains outside the direct grammar, raw de novo RR@25 .07 and .06. The hub menus include competition with many isomers, so gains in reach may coexist with worse ordering. The supplied denominator, artificial indexed omissions and FIT exploratory context invalidate leaderboard extrapolation.

Use the 39573 OOF producer exactly, reusing the [40608](2026-12-12_discovery_rel-branch.md) observations with matching producer and role verification. Reuse the existing methyl-cap descriptor only after checking the terminal identity and regenerating donor authorization from 40674. Cap a hub with a methyl at each incident site. First issue all eligible terminal and hub scores, retaining only formula-compatible rows for the caller. The candidate policy will be fixed after profiling the unlabeled cost and before any label reads. Protected roles stay closed.

Budget. CPU prep including cap aliases, donor legality, and exact eligibility counts, 2 CPUs 4G 65s via cpujob, predict .006 CPU-h, 2 GiB RSS, 1.6 GiB anonymous vs .002 CPU-h and 1.2 GiB for loading the existing padded keys, proving identity and compiling new cap construction. Synthetic graph fixtures 2 CPUs 3G 55s .004 CPU-h and 1 GiB RSS vs .002 CPU-h .6 GiB compiler floor. Approved 2 CPUs, priority 2, 4 GiB host, 9 GiB device for the first GPU issuance. Predict 8–15 GPU-s, .005 CPU-h, 3.2 GiB process, 2.3 GiB anonymous vs 4s startup, 2s signed loads and O(15 TFLOP) cap and query projection, .5 GiB input descriptors and .8 GiB weights on device, about 1.4 GiB anonymous. Warm target below 2s. Time limit 36s to include cold reads and contention. No external jobs.

### 2026-12-12 · Cap projection before model use

40690 passed five fixtures including regioisomer identity and cap replay. .63 GiB anonymous. 40695 [placement plan](../../data/tmp/discovery_valence_assembly_20261212/caps/receipt.json) c8b7ad84 assigned 223,621 and 218,292 caps to the two roles with 99,327,156 and 97,096,716 receptor-specific inventory fits. 395,017 descriptors matched the existing FIT methyl caps by exact rooted certificate. 2,960 new caps, of which 2,933 have multiple ports. 5.09 CPU-s, 1.59 GiB RSS, 1.12 GiB sampled anonymous. Save only the 196,423,872 active FP32 scores in canonical key order and authenticate offsets before use. Read the fixed producer independently of the observations.

### 2026-12-12 · Signed parts and fixed offer policy

40706 [part likelihoods](../../data/tmp/discovery_valence_assembly_20261212/parts/receipt.json) f76837fe retained 196,423,872 prices in 785,695,488 bytes plus offsets. Two routed projections .986s and .313s, save .172s and 7.796s. 17.4s total, 8.05 CPU-s, 2.12 GiB process, 1.12 GiB sampled anonymous, 6.39 GiB device. The write stall and imports held the device idle. Keep descriptor and offer preparation off-device and make final price output a compact vector. 40717 independent donor verification by the separate grader.

Blind proposal policy. Order components by frozen OOF score with canonical key ties. Choose direct pairs by decreasing sum over exact complement groups. For two-port centers retain the strongest 384 triples with a terminal among the first 512 ranked pieces. For three-port centers retain the strongest 192 quadruples with a terminal among the first 160, a second from the first 32 or a tiny one or two atom branch and a center among the first 128 three-port scores. The last terminal is unconstrained in both cases. Every exact composition includes attached hydrogen and every part must be individually neutral. Within each proposal, exhaust permutations on canonical center endpoints and quotient exact drawing symmetries before spending whole-graph scores. Use two two-port scores per three-port score in a deterministic cycle, redistribute exhausted supply, stop at 256 distinct proposals independently per arm. Direct arm retain first 512 decompositions to spend up to 256 distinct graphs, omit any one- or two-atom terminal. No use of target-specific validity in either arm beyond the supplied inventory and donor-half filter.

Before selection jobs. Compare optimized heaps and inventory subtraction with exact exhaustive tiny cases, cpujob 2 CPUs 3G 60s .004 CPU-h, 1.05 GiB process and .8 GiB anonymous vs .002 CPU-h, .55 GiB cold imports and compilation. Profile every 64th exact inventory group in sorted order, reuse all results, same cap. CPU effort per query floor a single price read plus aligned comparisons and sparse complement lookups. Full job forecast 40–95 CPU-s and 2.2 GiB process, 1.15 GiB anonymous vs 10 CPU-s and .7 GiB plus file pages for 196M eligible price reads and 1B sparse lookups. Further admission set after profile.

### 2026-12-12 · Sparse complement profile

40723 two fixtures passed. Optimized search matched exhaustive arithmetic at all three arities under both limited and unrestricted anchors, including repeated branches. .66 GiB sampled anonymous. 40726 [47 inquiries](../../data/tmp/discovery_valence_assembly_20261212/search/sample/receipt.json) dffdef7e, 2,351,670 eligible part scores, 22,624 direct recipes, 17,731 two-port and 8,866 three-port. 5.35 CPU-s including 1.77 wall seconds in selection and warm specialization, 1.13 GiB RSS, .64 GiB sampled anonymous. Full cpujob 4 CPUs 3 GiB 67s cap. Forecast within the 40–95 CPU-s estimate, .9 GiB anonymous, 1.85 GiB process.

Before graph projection. Keep a single exact physical graph per formula, consume scores by distinct route, retain per-arm recipe proofs even when both arms emit one graph. Profile on 40726, cpujob 3 CPUs 3 GiB 63s, .005 CPU-h, 1.3 GiB process, .9 GiB anonymous vs .002 CPU-h and .65 GiB for compiler and signed inputs. Full predicted .027 CPU-h, 2.25 GiB process, 1.3 GiB anonymous vs .011 CPU-h and .85 GiB for about 1.3M unique graph projections using [40401](2026-12-12_discovery_rel-branch.md), maximum 1,704,448. Use fixture tests 2 CPUs 3 GiB 50s, .003 CPU-h vs .001 CPU-h and .6 GiB imports plus any cold Numba compilation. No labels read.

### 2026-12-12 · Recipe release and physical profile

40730 [shortlist](../../data/tmp/discovery_valence_assembly_20261212/search/all/receipt.json) 15e7c8ff reuses 40726 exactly. In total 1,695,457 direct, 1,274,114 two-way and 637,327 three-way proposals before site permutations, symmetry and budgets. 6.194s selection, 28.18 CPU-s, 1.84 GiB process, .67 GiB sampled anonymous. 40747 passed symmetry and allocation fixtures, .60 GiB anonymous. 40752 [47-owner physical shard](../../data/tmp/discovery_valence_assembly_20261212/graphs/sample/receipt.json) 4abaf6d0 collapsed 23,371 nominations onto 22,274 unique physical drawings and 23,020 provenance records. 5.53 CPU-s, 1.16 GiB process, .68 GiB anonymous. Credit all its results directly.

Remaining 3,282 owners, CPUjob six CPUs 4 GiB 73s limit to allow contention writing the drawing tape. 1.12s profile with three threads includes cold specialization, forecast .027 CPU-h as above. Preserve exact certificates and recipe maps. Complete OOF prices after both physical shards are sealed. Approved priority 2 GPU, 1 CPU 3 GiB host 7 GiB device 30s, .004 CPU-h 10–18 GPU-s including startup and descriptor streaming. Forecast 2.5 GiB process RSS, 1.4 GiB anonymous and 4.5 GiB device, minimum ~4s startup and authentication, O(30 TFLOP) for 1.5M distinct 9,216-bit descriptor projections and 1,704,448 sparse prices. Use only compact output and direct reuse across arm and owner pairs. Verify owner-role assignments, inventory axes, coverage and finite price map before publication. Synthetic fixture and lint admission as above.

The host wrapper rejected six workers before admission. Use four and the same 73s wall allowance.

### 2026-12-12 · Complete drawing ledger before scoring

40758 [remaining physical shard](../../data/tmp/discovery_valence_assembly_20261212/graphs/rest/receipt.json) a7af6d8d, 1,623,194 distinct graphs in 12.43s construction, 51.34 CPU-s with hash checks, 1.26 GiB process, .79 GiB sampled anonymous. Across both shards, 1,645,468 physical graphs, 1,686,628 provenance records, 848,142 direct and 850,857 multiport offers. Every owner received at least one proposal per arm. 19 direct and nine multiport lists short of 256. Each descriptor is made by decoding the canonical labelled certificate, making order independent of the placement path.

### 2026-12-12 · Blind issuance closed

[40770 release](../../data/tmp/discovery_valence_assembly_20261212/issue/receipt.json) b33b8f9a over all 3,329 recipients and 1,698,999 proposals. Lease 12.6s, 8.88 CPU-s, 3.43 GiB maximum mapped process RSS, 1.34 GiB sampled anonymous and 4.24 GiB device. [Independent verification and grading](2026-12-12_discovery_valence-assembly-grade.md) found multiport retrieval was the limitation on the new chemistry. Only one additional answer beyond direct offers among 1,118 outside W at fixed budget. Price alone is unsafe against intact catalogue competitors.
