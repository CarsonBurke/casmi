---
date: 2026-11-28
line: specworld
arm: gen-v3-bridge-diagnostics
status: completed
result: Oracle direct truth recovered 768/768 keys. The unmasked truth-donor bridge recovered 52 raw and 65 projected exact keys at K16. The first field deleted 39.7% of known bonds. Real donor proximity gave no full-bridge lift in the feasible 1–4 bin, and legacy C3 lacks a qualified same-panel zero-exposure replay.
topics: generation, eval-protocol, architecture
scratch: data/tmp/specworld_gen_v3_oracle_20261128
---

## 2026-11-28: frozen bridge copy and reach

Repeat the exact 768-owner V4 locked roster, acquisition order, formula and plateau checkpoint from [gen-v3](2026-11-27_specworld_gen-v3.md). The full measured arm reached only 5.05% raw formula validity, with a one-hit net donor graph gain. If the bridge reads the graph as a near-correct seed, giving it the exact donor should reach nearly every owner. Use one unmodified truth drawing as the sole molecular donor and remove 1, 2, 3, or 4 randomly chosen positive bonds in nested cuts. Mask the bonds in both the seed and graph donor. Keep signed measured query spectra, donor peak context, and the posterior fixed. The evaluation-only molecular donor never enters fit, conditioning of another diagnostic, or the Judge ledger. H2 and outer panels remain sealed.

Check that formula-slot alignment preserves all unmasked bonds, charges, and heavy atoms. Certify the full exact drawing directly, then read the first network evaluation and the full three-evaluation K16 sampler at each masking level. These controls distinguish representation and chemistry failures from model drift at the initial step or during resampling. Use the same historical source tree f60c400c as the checkpoint receipt. No new fit.

The dose is 768 direct certificates plus 768 × five mask levels × (one first-step and 16 normal draws), or 66,048 chemistry rows. The forward dose is 188,160 draws through one Pairformer evaluation. At the earlier K16 locked workload rate this is about 37 TFLOP and 0.67 GiB of compact scores. Reuse compiled blocks with four CPUs, 4 GiB host, 3 GiB device, priority 2 and a 130 s GPU cap covering signed open, compile and staging. Chemistry has no timeout search. The prior 49,152-row read used 262 CPU-s and 3.05 GiB anon. Predict at most about 360 CPU-s for 66,048 rows at that per-draw rate, with four workers on shared memory maps and a 4.5 GiB host cap. Allow 170 s for admission-independent startup and chemistry variance.

## 2026-11-28 · real admitted donor distance and exact-hit gradient

The [historical E2S coupling read](2026-11-10_legacy_result-e2s-seed-coupling-deeper-and-cross-formula-seeds.md) found that deeper candidate lists yielded little extra near support, and that the cross-formula heuristic can return different feasible costs in opposite directions. The [gen-v3 locked record](2026-11-27_specworld_gen-v3.md) lists 452 donor-covered owners and only one net projected hit from adding donor graphs. Predict that a minority of these owners have a donor within four graph-variable changes, and that spectral top-1 misses the best feasible coupling for a material share of the 261 owners with four donor graphs. Compare exact-key hits by distance with the actual four-arm K16 ladder. A concentration of full-condition rescues at smaller distances would support a local bridge mechanism. Sparse hits leave this gradient uncertain.

Verify the original decode and development receipts, locked roster, exact draw grid, and copy-clean spectral nominations. Read all 1,363 admitted query–donor slots from signed packed atom and bond arrays. Apply the existing element-preserving `couple_across` objective on the aromatic graph gauge with packed H-count and charge labels. The objective sums unmatched heavy atoms, differing bond states, differing H-count labels, and differing charge labels. Use three fixed restart rounds per direction, solve an unordered physical pair once, and skip the reverse search if the first direction proves optimality. Keep the strongest lower bound and best feasible cost. Include exact identity positive controls on one packed target per observed atom-count and cycle-rank stratum, with the solver's independent atom-order permutations.

Report min-over-prefix distance for top 1 through 4 in admitted spectral order, with a separate no-donor row. Report feasible histograms, each bin's certified membership and optimal-distance counts, and lower/upper cumulative brackets at 0, 4, 8, 12, 16, 24, and 32 changes. Split pair histograms by equality of the packed elemental and hydrogen formula. Key the saved raw and projected K16 exact hits by owner for every condition, and count paired graph rescues and losses relative to spectrum plus posterior in each bin. Distance is computed after generation. Target assignments or identities do not alter any learned draws. The outer panels and H2 remain sealed.

The floor is one signed source/role pass, then one row-bound and feasible element-preserving assignment per distinct physical query–donor pair. At 24 atoms per query the slot tally gives approximately 0.79 million minimum first-direction pair cells before padding to inventory union. The fixed budget allows no more than 2,726 directional donor solves plus stratified identity controls, each with at most 24 anchored and 96 random-swap refinements. The earlier same-formula cost was 20.2 ms per direction on average with a timed restart budget. Forecast 30–145 CPU-s including cold imports and compilation, and 2.2–2.8 GiB peak anon, with no GPU. Admit four CPUs, a 3.5 GiB host cap and a 180 s program limit. Scratch output is `data/tmp/specworld_gen_v3_oracle_20261128/real-donor-distance/`.

### 2026-11-28 · real donor receipt retry

CPU job 28537 saved both distance tables, then failed to encode a NumPy row identifier in the JSON receipt. It ran for 25 s and reached 3.24 GiB anon with memory-high reclamation. Convert packed row identifiers to native integers and stage outputs atomically. Move the seal-check import inside the main process so forkserver coupling workers do not import Torch. Repeat the identical signed dose and solver bounds using the same cap and four CPUs. Keep the unsigned partial tables until replay parity is checked.

### 2026-11-28: oracle copy result

The exact drawing transferred through element-slot mapping on all 768 owners, and direct chemical certification recovered 768/768 exact keys. This controls for identical ordered atom slots, charge labels, formula labels, Kekulé bonds, and the chemistry reader. Different drawings, slot orders, and formulas call for a separate alignment control.

| Positive donor bonds masked | First evaluation raw / projected exact at K1 | Three evaluations raw / projected exact at K16 | Three-evaluation raw valid draws / 12,288 |
|---:|---:|---:|---:|
| 0 | 1 / 11 | 52 / 65 | 888 |
| 1 | 2 / 11 | 42 / 61 | 826 |
| 2 | 2 / 8 | 29 / 45 | 758 |
| 3 | 2 / 7 | 22 / 35 | 713 |
| 4 | 2 / 6 | 16 / 27 | 699 |

With the unmasked truth donor, raw K16 reached 6.77% (95% Wilson CI 5.20–8.77%) and projected K16 reached 8.46% (6.70–10.64%). The first learned evaluation already deleted 8,002 of 20,155 observed positive bonds, changed the order of 1,267 others and inserted 1,810 bonds on absent target pairs. This counts upper-triangle four-class argmax against the signed direct-truth labels before any repair. Mean pair changes rose from 14.43 at the first evaluation to 23.29 per final draw. The first-field result rules out subsequent resampling as the sole failure. The first evaluation and final K16 result differ in both stage count and number of draws.

The oracle masks remove positive bonds from both the bridge and donor features. They retain donor H and charge labels. Under the registered bridge representation all nonpositive seed pairs also start masked. The result is therefore a generous identity-copy test for the trained positive-anchor representation. The copy gate failed. Prior pretraining remains held. The C3-seeded successor needs explicit observations of absent pairs, seed-aligned training targets, missed-fragment and unexplained-peak conditioning, and an unchanged candidate lane. The current classifier can use the truth donor as evidence, while its first field turns a correct graph into a different graph before any projection.

Job `28534` wrote the score tape in 26.12 s after setup, with 35.66 scoped CPU-s and 2.66 GiB peak anon. Job `28535` used 322.88 CPU-s and 3.22 GiB peak anon. The signed oracle report is `data/tmp/specworld_gen_v3_oracle_20261128/read/report.json` (SHA-256 `846f2f7606bf2e930f6d47711620f239c0f967ed9342607d3b4f19ed5050eae5`).

### 2026-11-28 · real donor distance read

CPU job 28539 verified and signed all 1,363 slots across 452 donor-covered owners. The 316 other owners have no admitted graph. The feasible results exactly reproduced the two unsigned tables from 28537. All 22 shuffled identity controls proved zero distance. Bounds met on 150/1,363 pair slots and on 63/452 best-of-four owner distances. Among 1,214 pairs checked in both directions, 127 feasible costs differed, by up to seven changes. There were 43 equal-formula and 1,320 cross-formula slots. The signed cost brackets report graph-variable differences in the packed label gauge.

On the 452 donor-covered owners, median optimal distance was bounded between 16 and 21 changes at spectral top-1, and between 14 and 18 at best of up to four. Top-1 coverage within four changes was 27–50 owners. Best-of-four coverage was 56–78 within four and 99–136 within eight. Of the 261 owners with four admitted donors, the best feasible cost was lower than the spectral first donor's for 138. Bin assignment below uses feasible minima, with certified membership in parentheses.

| Best feasible changes | Owners (bin certified) | Formula raw/projected | Spectrum raw/projected | Spectrum + posterior raw/projected | Full raw/projected | Full projected gained/lost vs posterior |
|---|---:|---:|---:|---:|---:|---:|
| No donor | 316 | 0/0 | 0/1 | 2/2 | 2/2 | 0/0 |
| 1–4 | 56 (50) | 0/0 | 2/2 | 4/5 | 3/5 | 2/2 |
| 5–8 | 43 (23) | 0/0 | 0/1 | 0/1 | 0/2 | 2/1 |
| 9–16 | 107 (37) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 17–24 | 111 (43) | 0/0 | 0/0 | 0/1 | 0/1 | 1/1 |
| Above 24 | 135 (39) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

Seven of eight donor-covered full projected hits had a feasible donor within eight changes. Six of seven posterior-only projected hits also did. In the 56-owner feasible 1–4 bin, the donor graph swapped two hits without lifting projected recall, and lost one raw hit. The shared concentration shows that proximity marks easier cases. It leaves the incremental value of the bridge unresolved at this dose.

The [signed report](../../data/tmp/specworld_gen_v3_oracle_20261128/real-donor-distance/report.json), SHA-256 `23058ba0e376ec8c980a03b00efb78a0b538627702c87a50de2cac70b1f33e2e`, includes the complete per-rank histograms and the per-owner and pair witnesses. The retry used 15 s wall, 28.30 CPU-s and 1.42 GiB peak anon after keeping Torch out of coupling workers. The locked evaluation read changed no learned sample. Outer and H2 panels stayed sealed.

The requested fine bins below use the best feasible cost over the admitted four-donor prefix. There were no feasible costs of zero, one, or two. The lower-bound certificates leave at most 11 owners at true distance zero, at most 11 within one, and at most 15 within two. This is uncertainty in the edit solver, with the leave-self metric-key filter still applied.

| Feasible cost | Owners | Spectrum + posterior raw / projected exact | Full raw / projected exact |
|---|---:|---:|---:|
| 0 | 0 | — | — |
| 1 | 0 | — | — |
| 2 | 0 | — | — |
| 3 | 9 | 1 / 2 | 1 / 1 |
| 4+ | 443 | 3 / 5 | 2 / 7 |
| No donor | 316 | 2 / 2 | 2 / 2 |

### 2026-11-28: existing C3 control qualification

The archived full AR and Gen-v3 K16 controls use the same 768 owners, formula vectors, and 2,136 physical query scans. They retain their respective evidence caps. AR uses three donors and 64 resident query peaks. Gen-v3 uses four donors and 48 peaks. All 768 AR donor lists match the Gen-v3 first-three prefix, and 261 Gen-v3 prompts have a fourth donor.

AR reached 29/768 exact keys and Gen-v3 reached 5/768 raw and 10/768 projected. AR minus projected was +2.47 percentage points (95% stratified paired interval +1.17 to +3.78). On the 507 owners with fully matching donor lists, AR reached four exact keys and the projected bridge reached three (+0.20 points, 95% interval −0.79 to +1.18). Among 191 donor-covered owners in that subset, each reached one. These are the native engine comparisons. Donor richness, preprocessing, conditioning and training also differ.

The frozen V5 generation outputs address W1, NP500 and z_np. The legacy V4 and V5 eligible synthetic target indices overlap 55 and 54 locked target keys respectively. The CoreDecorator-v2 edit-target indices overlap at least 280. Index membership establishes a failed zero-exposure qualification and leaves exact gradient exposure undetermined. The deployed C3 K16 verifier input is a routed mixed-engine cap. A new same-panel replay on these archived weights would lack a zero-exposure witness. Use the signed AR comparison as the available same-panel control. The reported deployed C3 score is a separate end-to-end metric and supplies no locked exact@16 denominator.

CPU job `28540` produced the signed comparison after a historical metadata nesting correction to the first read. The [comparison receipt](../../data/tmp/specworld_gen_v3_20261127/locked-c3-control/comparison.json) has SHA-256 `9ddc48df993e7112089026e5be915efbef8ff020b794f5441dfe0b9f89572692`. The read took about 7 s wall and peaked at 0.70 GiB anon. No outer label or H2 was read. The [C3-seeded bridge design](../ideas/c3-seeded-graph-bridge.md) requires qualified real-engine training outputs as its next input.
